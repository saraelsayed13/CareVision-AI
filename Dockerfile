FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app/neurovision_ai

# Install lightweight CPU PyTorch first (keeps image fast and small on CPU Spaces)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY --chown=user:user neurovision_ai/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user frontend/ /app/frontend/
COPY --chown=user:user neurovision_ai/ ./
RUN chmod +x ./start.sh && chown -R user:user /app

USER user

# Pre-download checkpoints + verified KB from HF Hub (or fetch live) and build Qdrant + BM25 index
ARG HF_MODEL_REPO=sarsoraa/carevision-ai-models
ENV HF_MODEL_REPO=${HF_MODEL_REPO}
RUN python download_models.py && \
    (test -f knowledge_base/data/general_knowledge_base.md || python knowledge_base/fetch_medical_kb.py) && \
    python build_rag_index.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/health || exit 1

CMD ["./start.sh"]
