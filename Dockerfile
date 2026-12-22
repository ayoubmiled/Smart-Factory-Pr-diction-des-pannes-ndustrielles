# ---- Image de base ----
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# ---- API (production) ----
FROM base AS api
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt
COPY api/ ./api/
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# ---- Entraînement + serveur MLflow ----
FROM base AS training
# git : évite les avertissements de MLflow
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY data/ ./data/
COPY training/ ./training/
COPY registry/ ./registry/
CMD ["python", "training/train_mlflow.py"]
