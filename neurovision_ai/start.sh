#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 1. Ensure checkpoints & verified KB exist (pre-baked during Docker build)
python download_models.py

# 2. Ensure local Qdrant + BM25 hybrid index exists (pre-baked during Docker build)
if [ ! -d "rag_store/qdrant_db" ]; then
    echo "[start] Building verified medical knowledge base and hybrid index..."
    python knowledge_base/fetch_medical_kb.py
    python build_rag_index.py
fi

# 3. Launch CareVision AI Flagship Frontend + FastAPI Backend on PORT (default 8000)
echo "[start] Launching CareVision AI on 0.0.0.0:${PORT:-8000}..."
exec uvicorn backend.api:app --host 0.0.0.0 --port "${PORT:-8000}"
