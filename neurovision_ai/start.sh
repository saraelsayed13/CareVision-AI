#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 1. Download missing .pt checkpoints from Hugging Face Hub if HF_MODEL_REPO is set
python download_models.py

# 2. Ensure verified KB and Qdrant + BM25 index exist (already pre-built in Docker image)
if [ ! -d "rag_store/qdrant_db" ]; then
    echo "[start] Building verified medical knowledge base and hybrid index..."
    python knowledge_base/fetch_medical_kb.py
    python build_rag_index.py
fi

# 3. Start FastAPI backend internally on port 8000
echo "[start] Launching CareVision AI FastAPI backend on 127.0.0.1:8000..."
uvicorn backend.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

trap 'kill "$API_PID" 2>/dev/null || true' EXIT INT TERM

# Wait until FastAPI reports healthy (up to 45s)
for _ in $(seq 1 45); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "[start] FastAPI backend is healthy."
        break
    fi
    sleep 1
done

# 4. Launch Streamlit UI wired to FastAPI backend (HF Spaces default port: 7860)
export CAREVISION_API_URL="http://127.0.0.1:8000"
echo "[start] Launching CareVision AI Streamlit UI on 0.0.0.0:${PORT:-7860}..."
exec streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "${PORT:-7860}" \
    --server.headless true
