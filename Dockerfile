FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    KB_PATH=/data/knowledge-base.zip \
    STORAGE_DIR=/storage

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# ядро RAG — общее с сабмитом автопроверки
COPY submission/energy_rag.py ./energy_rag.py
COPY app/ ./
COPY tools/mock_api.py ./tools/mock_api.py

RUN useradd --create-home appuser && mkdir -p /storage && chown appuser /storage
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
