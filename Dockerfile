FROM python:3.10-slim-bookworm

LABEL org.opencontainers.image.title="PathoGuard AI"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.description="Research prototype for histopathology AI assurance"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade package installer
RUN python -m pip install --upgrade pip setuptools wheel

# CPU-only model runtime
RUN python -m pip install \
    --no-deps --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0+cpu \
    torchvision==0.23.0+cpu

# Verified serving environment
COPY requirements-serving.txt .

RUN python -m pip install \
    -r requirements-serving.txt \
    && python -m pip check

# Application code
COPY src/ src/
COPY service/ service/
COPY dashboard/ dashboard/
COPY .streamlit/config.toml .streamlit/config.toml
COPY configs/ configs/
COPY data/knowledge_base/ data/knowledge_base/
COPY tests/ tests/
COPY scripts/ scripts/

# Frozen legacy evaluation artifacts
COPY reports/retrieval_metrics.json reports/
COPY reports/retrieval_metrics_expanded.json reports/

RUN mkdir -p \
    supplied_model \
    data/pcam \
    artifacts/audit \
    reports/verification

RUN useradd --create-home --uid 10001 pathoguard \
    && chown -R pathoguard:pathoguard /app

USER pathoguard

EXPOSE 8000 8501

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

CMD ["python", "-m", "uvicorn", "service.app:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
