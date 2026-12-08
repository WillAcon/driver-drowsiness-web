"""FastAPI application serving the web client and the analysis WebSocket.

Designed for Coolify/Docker: one container, one port, health endpoint and
static assets. No video is uploaded; the browser sends 24 landmark points per
frame and receives the drowsiness report.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import platform
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from drowsiness import __version__
from drowsiness.config import Settings, load_settings

from .connection import WebSession
from .protocol import ProtocolError, parse_message

logger = logging.getLogger(__name__)

#: ``web/`` directory containing the static client.
WEB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATIC_DIR = WEB_ROOT / "static"

# Starlette relies on the system MIME database; make sure modules and WASM are
# served with the types browsers require.
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")


def _session_dir(settings: Settings) -> Path:
    configured = os.getenv("DROWSINESS_SESSION_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(settings.session.output_dir)


def _allowed_origins() -> list[str]:
    raw = os.getenv("WEB_ALLOWED_ORIGINS", "")
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def _origin_allowed(origin: str | None, host: str | None, allowed: list[str]) -> bool:
    """Same-origin by default; an explicit allowlist overrides the check."""
    if origin is None:
        return True
    normalized = origin.rstrip("/")
    if allowed:
        return normalized in allowed
    return urlparse(normalized).netloc == host


def create_app(
    settings: Settings | None = None,
    *,
    static_dir: Path | str | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    ``settings`` and ``static_dir`` are injectable for tests. Production uses
    ``DROWSINESS_CONFIG`` and ``WEB_STATIC_DIR``.
    """
    settings = settings or load_settings(os.getenv("DROWSINESS_CONFIG"))
    static_path = Path(
        os.getenv("WEB_STATIC_DIR") or static_dir or DEFAULT_STATIC_DIR
    ).resolve()
    model_path = settings.detection.model_path
    model_dir = model_path.parent
    session_dir = _session_dir(settings)
    origins = _allowed_origins()

    application = FastAPI(
        title="Driver Drowsiness Detector Web",
        version=__version__,
        docs_url=None,
        redoc_url=None,
    )
    application.state.settings = settings

    if static_path.is_dir():
        application.mount(
            "/static", StaticFiles(directory=str(static_path)), name="static"
        )
    if model_dir.is_dir():
        application.mount(
            "/models", StaticFiles(directory=str(model_dir)), name="models"
        )

    @application.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model": model_path.is_file(),
            "sessions": str(session_dir),
        }

    @application.get("/", response_model=None)
    async def index() -> Response:
        index_path = static_path / "index.html"
        if not index_path.is_file():
            return JSONResponse(
                {"error": "frontend no encontrado; ejecuta scripts/vendor_mediapipe_web.py"},
                status_code=503,
            )
        return FileResponse(index_path)

    @application.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        if not _origin_allowed(
            origin, websocket.headers.get("host"), origins
        ):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        session = WebSession(
            settings,
            session_dir=session_dir,
            metadata={
                "app": "driver-drowsiness-web",
                "version": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
        )
        logger.info("Sesión web conectada: %s", session.session_id)

        await websocket.send_json(
            {
                "type": "hello",
                "version": __version__,
                "session_id": session.session_id,
                "threshold": round(session.threshold, 4),
                "model_available": model_path.is_file(),
                "calibration": {
                    "open_seconds": settings.detection.calibration.open_seconds,
                    "closed_seconds": settings.detection.calibration.closed_seconds,
                    "neutral_seconds": settings.detection.calibration.neutral_seconds,
                },
                "alert_cooldown_seconds": settings.alerts.cooldown_seconds,
                "server_time": round(time.monotonic(), 3),
            }
        )

        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    message = parse_message(raw)
                    responses = session.handle(message)
                except ProtocolError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue
                except Exception:  # mantiene viva la conexión
                    logger.exception("Error procesando mensaje")
                    await websocket.send_json(
                        {"type": "error", "message": "error interno al procesar el frame"}
                    )
                    continue

                for response in responses:
                    await websocket.send_json(response)
        except WebSocketDisconnect:
            logger.info("Sesión web desconectada: %s", session.session_id)
        except RuntimeError:
            logger.info("WebSocket cerrado: %s", session.session_id)
        finally:
            summary = session.close()
            if summary is not None:
                logger.info(
                    "Resumen %s: %.1fs, %d frames, estado final %s",
                    summary.session_id,
                    summary.duration_seconds,
                    summary.frames,
                    summary.final_state.value,
                )

    return application


app = create_app()


def run() -> None:
    """Console entry point used by ``driver-drowsiness-web``."""
    import uvicorn

    uvicorn.run(
        "web.backend.app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=os.getenv("LOG_LEVEL", "info"),
    )
