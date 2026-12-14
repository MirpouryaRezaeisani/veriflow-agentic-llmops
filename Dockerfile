FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VERIFLOW_CONFIG_PATH=configs/llmops_router.yaml \
    VERIFLOW_ADAPTER_DIR=checkpoints/veriflow_lora_adapter \
    VERIFLOW_DB_PATH=/data/veriflow_telemetry.db

COPY requirements-prod.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-prod.txt

COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY checkpoints/ ./checkpoints/

RUN mkdir -p /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
