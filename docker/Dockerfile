
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

# Python runtime settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# LightGBM needs the OpenMP runtime, which python:3.12-slim does not include.
# The upgrade applies Debian security fixes newer than the base image.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install only the serving dependencies
COPY docker/requirements-serving.lock /app/requirements-serving.lock

RUN pip install --no-cache-dir --require-hashes \
    -r /app/requirements-serving.lock

# Copy application code and configuration
COPY src/ /app/src/
COPY configs/ /app/configs/
# Training statistics for the drift job (python -m src.monitoring.drift)
COPY data/reference/ /app/data/reference/
COPY scripts/ingest_bts.py scripts/sync_nodrift_bundle.py /app/scripts/

# Create a non-root user, who owns the /classify and /labels traffic folder
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/logs/traffic /app/cache/nodrift \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Verify the API health endpoint
HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=10s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
