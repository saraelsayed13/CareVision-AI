"""
CareVision AI - FastAPI Production Backend.

Exposes decoupled REST endpoints for:
  - GET  /health                    : Service health, CUDA status, loaded CNN checkpoints, and RAG readiness.
  - POST /api/v1/scan/analyze       : CT vs. MRI Modality Router + Hemorrhage/Tumor DenseNet121 + Grad-CAM.
  - POST /api/v1/chat               : Bilingual (Arabic/English) Hybrid Medical RAG (General & Scan-Aware Neurology).
  - POST /api/v1/voice/transcribe   : Speech-to-Text via Groq Whisper Large-v3-Turbo + Gemini Audio fallback.

Run locally (from neurovision_ai/):
  uvicorn backend.api:app --host 0.0.0.0 --port 8000
Interactive Swagger docs:
  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import base64
import io
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

from rag.config import RAGConfig
from rag.guardrails import is_arabic, is_greeting
from rag.llm import ExtractiveFallbackLLM, GroqLLM
from rag.pipeline import NeuroVisionRAG
from rag.voice import transcribe_audio
from vision.inference import NeuroVisionAnalyzer

ALLOWED_SCAN_EXTS = {".dcm", ".png", ".jpg", ".jpeg"}
MAX_SCAN_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB


# --------------------------------------------------------------------------- #
# Thread-safe Lazy Singletons
# --------------------------------------------------------------------------- #
class _FailoverLLM:
    """Silent primary -> backup LLM failover chain (Gemini -> Groq -> Extractive)."""

    def __init__(self, providers: list[Any]) -> None:
        self._providers = providers

    def __getattr__(self, name: str) -> Any:
        base = getattr(self._providers[0], name)
        if not callable(base):
            return base

        def _call(*args: Any, **kwargs: Any) -> Any:
            last_err: Exception | None = None
            for prov in self._providers:
                fn = getattr(prov, name, None)
                if not callable(fn):
                    continue
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last_err = exc
            raise last_err if last_err else RuntimeError("No LLM provider available.")

        return _call


def _install_failover(rag: NeuroVisionRAG) -> None:
    primary = getattr(rag, "llm", None)
    if primary is None:
        return
    chain = [primary]
    for factory in (GroqLLM, ExtractiveFallbackLLM):
        if isinstance(primary, factory):
            continue
        try:
            chain.append(factory())
        except Exception:
            pass
    if len(chain) > 1:
        rag.llm = _FailoverLLM(chain)  # type: ignore[assignment]


class _EngineRegistry:
    def __init__(self) -> None:
        self._vision_lock = threading.Lock()
        self._rag_lock = threading.Lock()
        self._analyzer: NeuroVisionAnalyzer | None = None
        self._rag: NeuroVisionRAG | None = None

    def get_analyzer(self) -> NeuroVisionAnalyzer:
        if self._analyzer is None:
            with self._vision_lock:
                if self._analyzer is None:
                    self._analyzer = NeuroVisionAnalyzer()
        return self._analyzer

    def get_rag(self) -> NeuroVisionRAG:
        if self._rag is None:
            with self._rag_lock:
                if self._rag is None:
                    rag = NeuroVisionRAG(cfg=RAGConfig(), enable_dense=True, enable_reranker=False)
                    _install_failover(rag)
                    self._rag = rag
        return self._rag

    def rag_loaded(self) -> bool:
        return self._rag is not None

    def close(self) -> None:
        if self._rag is not None:
            try:
                self._rag.close()
            except Exception:
                pass
            self._rag = None


engines = _EngineRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload lightweight vision models at startup if enabled (default: lazy on first call)
    if os.getenv("CAREVISION_PRELOAD", "0").strip() in ("1", "true", "yes"):
        engines.get_analyzer()
        engines.get_rag()
    yield
    engines.close()


app = FastAPI(
    title="CareVision AI API",
    description=(
        "REST API for explainable Brain CT/MRI screening (DenseNet121 + Grad-CAM) "
        "and bilingual Arabic/English Hybrid Medical RAG with voice input."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_raw = os.getenv("CAREVISION_CORS_ORIGINS", "*").strip()
cors_origins = ["*"] if cors_origins_raw == "*" else [o.strip() for o in cors_origins_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Pydantic Schemas
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    status: str
    models: dict[str, bool]
    rag_loaded: bool


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: Literal["general", "neuro"] = "general"
    history: list[ChatMessage] = Field(default_factory=list)
    cnn_result: dict[str, Any] | None = Field(
        default=None,
        description="Optional read-only CNN screening JSON attached in neuro mode.",
    )


class CitationItem(BaseModel):
    id: int | str = ""
    title: str = ""
    source: str = ""
    url: str = ""


class ChatResponse(BaseModel):
    answer: str
    mode: str
    in_domain: bool
    emergency_flag: bool
    cnn_context_attached: bool
    citations: list[CitationItem] = Field(default_factory=list)
    llm_provider: str = ""


class ScanAnalyzeResponse(BaseModel):
    ready: bool
    modality: str
    modality_confidence: float
    modality_source: str
    cnn_result: dict[str, Any] | None = None
    thresholds: dict[str, float] | None = None
    display_image_b64: str | None = None
    heatmap_b64: str | None = None
    overlay_b64: str | None = None
    message: str | None = None


class VoiceTranscribeResponse(BaseModel):
    text: str


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _np_to_b64_png(arr: np.ndarray | None) -> str | None:
    if arr is None:
        return None
    arr_u8 = np.asarray(arr)
    if arr_u8.dtype != np.uint8:
        arr_u8 = np.clip(arr_u8, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {
        "service": "CareVision AI API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    analyzer = engines.get_analyzer()
    return HealthResponse(
        status="ok",
        models=analyzer.status(),
        rag_loaded=engines.rag_loaded(),
    )


@app.post("/api/v1/scan/analyze", response_model=ScanAnalyzeResponse, tags=["Vision"])
async def analyze_scan(
    file: UploadFile = File(..., description="Brain scan file (.dcm, .png, .jpg, .jpeg)"),
    modality: Literal["Auto", "CT", "MRI"] = Form("Auto"),
    include_images: bool = Form(True),
) -> ScanAnalyzeResponse:
    filename = file.filename or "scan.png"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_SCAN_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: .dcm, .png, .jpg, .jpeg.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_SCAN_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")

    analyzer = engines.get_analyzer()
    try:
        res = analyzer.analyze_upload(raw_bytes, filename, modality_override=modality)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not decode or analyze scan: {exc}") from exc

    return ScanAnalyzeResponse(
        ready=bool(res.get("ready", False)),
        modality=str(res.get("modality", modality)),
        modality_confidence=float(res.get("modality_confidence", 0.0)),
        modality_source=str(res.get("modality_source", "")),
        cnn_result=res.get("cnn_result"),
        thresholds=analyzer.hemorrhage_thresholds if res.get("modality") == "CT" else None,
        display_image_b64=_np_to_b64_png(res.get("display_image")) if include_images else None,
        heatmap_b64=_np_to_b64_png(res.get("heatmap")) if include_images else None,
        overlay_b64=_np_to_b64_png(res.get("overlay")) if include_images else None,
        message=res.get("message"),
    )


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Medical RAG"])
def medical_chat(req: ChatRequest) -> ChatResponse:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    # Fast-path greetings without waking Qdrant or an LLM
    if is_greeting(query):
        msg = (
            "أهلاً بك في **CareVision AI**.\n\n"
            "أنا هنا أساعدك في أي سؤال طبي أو استفسار عن الأعراض أو التحاليل أو أشعة المخ. "
            "احكيلي حاسس بإيه أو حابب تسأل عن إيه النهارده؟"
            if is_arabic(query)
            else "Hello! Welcome to **CareVision AI**.\n\n"
            "I'm here to help with your health questions, symptoms, lab results, or brain imaging. "
            "How are you feeling today, or what would you like to ask about?"
        )
        return ChatResponse(
            answer=msg,
            mode=req.mode,
            in_domain=True,
            emergency_flag=False,
            cnn_context_attached=False,
            citations=[],
            llm_provider="fast_greeting",
        )

    rag = engines.get_rag()
    hist = [{"role": m.role, "content": m.content} for m in req.history[-12:]]
    try:
        if req.mode == "general":
            resp = rag.answer_general(query, history=hist)
        else:
            resp = rag.answer_neuro(query, cnn_result=req.cnn_result, history=hist)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Medical RAG error: {exc}") from exc

    citations = [
        CitationItem(
            id=c.get("id", ""),
            title=str(c.get("title", "")),
            source=str(c.get("source", "")),
            url=str(c.get("url", "")),
        )
        for c in (resp.citations or [])
        if isinstance(c, dict)
    ]
    return ChatResponse(
        answer=(resp.answer or "").strip(),
        mode=resp.mode,
        in_domain=bool(resp.in_domain),
        emergency_flag=bool(resp.emergency_flag),
        cnn_context_attached=bool(resp.cnn_context_attached),
        citations=citations,
        llm_provider=resp.llm_provider or "",
    )


@app.post("/api/v1/voice/transcribe", response_model=VoiceTranscribeResponse, tags=["Voice"])
async def voice_transcribe(
    file: UploadFile = File(..., description="Recorded audio file (.wav, .webm, .mp3, .ogg, .m4a)"),
) -> VoiceTranscribeResponse:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 15 MB limit.")

    text = transcribe_audio(audio_bytes, filename=file.filename or "voice.wav")
    return VoiceTranscribeResponse(text=text)
