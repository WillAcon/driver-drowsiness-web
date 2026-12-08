# Imagen de producción para Coolify.
# La captura de cámara y la inferencia facial ocurren en el navegador.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# OpenCV headless y MediaPipe Web no requieren libGL, pero sí glib/gomp.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY web ./web
COPY config ./config
COPY scripts ./scripts

RUN pip install .

# Modelo y assets de MediaPipe se descargan en el build (verificados).
RUN python scripts/download_model.py \
    && python scripts/vendor_mediapipe_web.py

ENV WEB_STATIC_DIR=/app/web/static \
    DROWSINESS_CONFIG=/app/config/settings.yaml \
    DROWSINESS_MODEL_PATH=/app/models/face_landmarker.task \
    DROWSINESS_SESSION_DIR=/data/sessions \
    PORT=8000

RUN mkdir -p /data/sessions \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app /data
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=3)"

CMD ["sh", "-c", "uvicorn web.backend.app:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
