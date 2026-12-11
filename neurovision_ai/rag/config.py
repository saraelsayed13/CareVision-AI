"""Centralized configuration for NeuroVision AI Advanced Hybrid Medical RAG."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


@dataclass
class RAGConfig:
    # --- Paths ---
    kb_dir: Path = BASE_DIR / "knowledge_base"
    neuro_md: Path = BASE_DIR / "knowledge_base" / "data" / "neuro_knowledge_base.md"
    general_md: Path = BASE_DIR / "knowledge_base" / "data" / "general_knowledge_base.md"
    manifest_path: Path = BASE_DIR / "knowledge_base" / "sources_manifest.json"
    store_dir: Path = BASE_DIR / "rag_store"
    qdrant_dir: Path = BASE_DIR / "rag_store" / "qdrant_db"

    # --- Parent-Child Chunking ---
    # Parent: complete ## Section (~400-500 tokens) for rich clinical context
    # Child : focused ~120-token sub-chunks prefixed with [Topic > Section] for sharp retrieval
    max_parent_chars: int = 1800
    parent_overlap_chars: int = 150
    child_chunk_chars: int = 480
    child_overlap_chars: int = 80

    # --- Embedding & Vector DB (Qdrant Local Persistent) ---
    # Default: intfloat/multilingual-e5-small (fast on CPU, strong Arabic + English)
    # Alternative: BAAI/bge-m3 (switchable in 1 line; best when indexing on Colab L4 GPU)
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "intfloat/multilingual-e5-small")
    qdrant_collection: str = "neurovision_medical_kb"
    embed_batch_size: int = 128

    # --- Hybrid Retrieval + Cross-Encoder Reranking ---
    reranker_model: str = os.getenv("RAG_RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    dense_top_k: int = 25
    bm25_top_k: int = 25
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_parent_top_k: int = 4

    # Boost curated live official pages (WHO/NHS/NIH/RSNA with direct URLs) slightly over MedQuAD on ties
    source_tier_weights: dict[str, float] = field(
        default_factory=lambda: {
            "official_medical_doc": 1.25,
            "system_guide": 1.20,
            "medquad_qa": 1.00,
        }
    )

    # --- Relevance & Out-of-Domain Guard Thresholds (calibratable via eval_rag.py) ---
    min_reranker_score: float = -2.5      # Cross-encoder logit floor for insufficient evidence
    min_bm25_score: float = 1.2           # BM25-only fallback floor when dense/reranker disabled

    # --- LLM Providers (Gemini Primary, Groq Backup; env vars only) ---
    llm_provider: str = os.getenv("RAG_LLM_PROVIDER", "auto")  # "gemini", "groq", "auto", or "extractive"
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    temperature: float = 0.2
    max_output_tokens: int = 900

    # --- Conversation Memory ---
    max_history_turns: int = 4
