FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    CAREVISION_VISION_BACKEND=onnx \
    CAREVISION_LOW_MEM=1 \
    CAREVISION_LITE_RAG=1 \
    CAREVISION_CORS_ORIGINS=* \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/neurovision_ai

COPY neurovision_ai/requirements-render.txt ./requirements-render.txt
RUN pip install --no-cache-dir -r requirements-render.txt

COPY frontend/ /app/frontend/
COPY neurovision_ai/ ./

# Download ONNX models + verified medical KB and build lightweight BM25 Parent/Child stores
ARG HF_MODEL_REPO=sarsoraa/carevision-ai-models
ENV HF_MODEL_REPO=${HF_MODEL_REPO}
RUN python download_models.py && \
    (test -f knowledge_base/data/general_knowledge_base.md || python knowledge_base/fetch_medical_kb.py) && \
    python build_rag_index.py --chunks-only && \
    rm -rf /root/.cache/huggingface

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
