"""
CareVision AI - FastAPI Production Backend.

Exposes decoupled REST endpoints for:
  - GET  /health                    : Service health, CUDA status, loaded CNN checkpoints, and RAG readiness.
  - POST /api/v1/scan/analyze       : Head CT Hemorrhage / Brain MRI Tumor DenseNet121 + Grad-CAM.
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
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

from rag.config import RAGConfig
from rag.dialogue_manager import FRAME_SCHEMAS, MedicalGUSAgent
from rag.guardrails import greeting_reply, is_greeting
from rag.pipeline import NeuroVisionRAG
from rag.voice import transcribe_audio
from vision.inference import NeuroVisionAnalyzer

ALLOWED_SCAN_EXTS = {".dcm", ".png", ".jpg", ".jpeg"}
MAX_SCAN_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB
SAMPLE_SCANS_DIR = BASE_DIR / "sample_scans"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

CURATED_SAMPLES = [
    {
        "id": "ct_epidural",
        "label_en": "Head CT · Case A (Acute Bleed)",
        "label_ar": "أشعة مقطعية · حالة أ (نزيف حاد)",
        "modality": "CT",
        "rel_path": "ct_hemorrhage/epidural_ID_000edbf38.dcm",
    },
    {
        "id": "ct_subdural",
        "label_en": "Head CT · Case B (Extra-Axial)",
        "label_ar": "أشعة مقطعية · حالة ب (تجمع دموي)",
        "modality": "CT",
        "rel_path": "ct_hemorrhage/subdural_ID_0007b8af4.dcm",
    },
    {
        "id": "ct_normal",
        "label_en": "Head CT · Case C (Routine Normal)",
        "label_ar": "أشعة مقطعية · حالة ج (طبيعية)",
        "modality": "CT",
        "rel_path": "ct_hemorrhage/normal_1_ID_0001dcc25.dcm",
    },
    {
        "id": "mri_glioma",
        "label_en": "Brain MRI · Case D (Focal Lesion)",
        "label_ar": "رنين مغناطيسي · حالة د (آفة بؤرية)",
        "modality": "MRI",
        "rel_path": "mri_tumor/glioma_1.jpg",
    },
    {
        "id": "mri_meningioma",
        "label_en": "Brain MRI · Case E (Dural Mass)",
        "label_ar": "رنين مغناطيسي · حالة هـ (كتلة سحائية)",
        "modality": "MRI",
        "rel_path": "mri_tumor/meningioma_1.jpg",
    },
    {
        "id": "mri_pituitary",
        "label_en": "Brain MRI · Case F (Sellar Region)",
        "label_ar": "رنين مغناطيسي · حالة و (الغدة النخامية)",
        "modality": "MRI",
        "rel_path": "mri_tumor/pituitary_1.jpg",
    },
    {
        "id": "mri_normal",
        "label_en": "Brain MRI · Case G (Routine Normal)",
        "label_ar": "رنين مغناطيسي · حالة ز (طبيعية)",
        "modality": "MRI",
        "rel_path": "mri_tumor/notumor_1.jpg",
    },
]


# --------------------------------------------------------------------------- #
# Thread-safe Lazy Singletons
# --------------------------------------------------------------------------- #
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
                    lite_rag = os.getenv("CAREVISION_LITE_RAG", "0").strip().lower() in ("1", "true", "yes")
                    self._rag = NeuroVisionRAG(
                        cfg=RAGConfig(),
                        enable_dense=not lite_rag,
                        enable_reranker=False,
                    )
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


class DialogueStepRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    dialogue_state: dict[str, Any] | None = None


class DialogueStepResponse(BaseModel):
    handled: bool
    answer: str
    active_frame: str | None = None
    completed_frames: list[str] = Field(default_factory=list)
    emergency_flag: bool = False
    dialogue_state: dict[str, Any]
    slot_order: list[str] = Field(default_factory=list)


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
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "CareVision AI API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/api/v1/samples", tags=["Vision"])
def list_samples() -> list[dict[str, str]]:
    items = []
    for s in CURATED_SAMPLES:
        if (SAMPLE_SCANS_DIR / s["rel_path"]).exists():
            items.append({
                "id": s["id"],
                "label_en": s["label_en"],
                "label_ar": s["label_ar"],
                "modality": s["modality"],
                "filename": Path(s["rel_path"]).name,
            })
    return items


@app.post("/api/v1/samples/{sample_id}/analyze", response_model=ScanAnalyzeResponse, tags=["Vision"])
def analyze_sample(
    sample_id: str,
    modality: Literal["Auto", "CT", "MRI"] = Form("Auto"),
) -> ScanAnalyzeResponse:
    item = next((s for s in CURATED_SAMPLES if s["id"] == sample_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Sample scan not found.")
    fpath = SAMPLE_SCANS_DIR / item["rel_path"]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Sample scan file missing.")

    analyzer = engines.get_analyzer()
    resolved_modality = item["modality"] if modality == "Auto" else modality
    res = analyzer.analyze_upload(fpath.read_bytes(), fpath.name, modality_override=resolved_modality)
    return ScanAnalyzeResponse(
        ready=bool(res.get("ready", False)),
        modality=str(res.get("modality", modality)),
        modality_confidence=float(res.get("modality_confidence", 0.0)),
        modality_source=str(res.get("modality_source", "")),
        cnn_result=res.get("cnn_result"),
        thresholds=analyzer.hemorrhage_thresholds if res.get("modality") == "CT" else None,
        display_image_b64=_np_to_b64_png(res.get("display_image")),
        heatmap_b64=_np_to_b64_png(res.get("heatmap")),
        overlay_b64=_np_to_b64_png(res.get("overlay")),
        message=res.get("message"),
    )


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
        return ChatResponse(
            answer=greeting_reply(query),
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


@app.post("/api/v1/dialogue/step", response_model=DialogueStepResponse, tags=["Appointment & Triage"])
def dialogue_step(req: DialogueStepRequest) -> DialogueStepResponse:
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message must not be empty.")
    agent = MedicalGUSAgent(req.dialogue_state)
    out = agent.step(msg)
    if not out.get("handled"):
        # Default gracefully to appointment booking frame inside the dedicated booking drawer
        state = out.get("dialogue_state") or MedicalGUSAgent.empty_state()
        state["active_frame"] = "appointment_booking"
        agent = MedicalGUSAgent(state)
        out = agent.step(msg)

    active = out.get("active_frame")
    slot_order = FRAME_SCHEMAS[active]["slot_order"] if active in FRAME_SCHEMAS else []
    return DialogueStepResponse(
        handled=True,
        answer=out.get("answer", ""),
        active_frame=active,
        completed_frames=out.get("completed_frames", []),
        emergency_flag=bool(out.get("emergency_flag", False)),
        dialogue_state=out.get("dialogue_state") or MedicalGUSAgent.empty_state(),
        slot_order=slot_order,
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


@app.get("/styles.css", include_in_schema=False)
def frontend_css():
    path = FRONTEND_DIR / "styles.css"
    if not path.exists():
        raise HTTPException(status_code=404, detail="styles.css not found")
    return FileResponse(path, media_type="text/css")


@app.get("/config.js", include_in_schema=False)
def frontend_config_js():
    path = FRONTEND_DIR / "config.js"
    if not path.exists():
        raise HTTPException(status_code=404, detail="config.js not found")
    return FileResponse(path, media_type="application/javascript")


@app.get("/app.js", include_in_schema=False)
def frontend_js():
    path = FRONTEND_DIR / "app.js"
    if not path.exists():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(path, media_type="application/javascript")
