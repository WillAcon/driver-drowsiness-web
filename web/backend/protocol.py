"""WebSocket protocol shared by the browser client and the server.

The browser sends only the landmarks needed by the analyzers (24 points), not
video. Coordinates are normalized FaceMesh values. Timestamps are assigned by
the server to avoid trusting the client clock.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from drowsiness.types import DrowsinessReport

#: Unique landmarks required by the eye, mouth and head-pose analyzers.
CLIENT_LANDMARK_IDS: tuple[int, ...] = (
    # Left eye (EAR)
    33, 160, 158, 133, 153, 144,
    # Right eye (EAR)
    263, 387, 385, 362, 380, 373,
    # Mouth corners and vertical pairs
    78, 308, 13, 14, 82, 87, 312, 317,
    # Head pose extras (eye corners 33/263 and mouth corners 61/291)
    1, 152, 61, 291,
)

LANDMARK_COUNT = len(CLIENT_LANDMARK_IDS)
FACE_MESH_SIZE = 478
MAX_FRAME_DIMENSION = 8192

MESSAGE_TYPES = {
    "landmarks",
    "no_face",
    "calibrate_start",
    "calibrate_cancel",
    "reset",
    "ping",
}


class ProtocolError(ValueError):
    """Raised when a client message is malformed."""


def parse_message(raw: str | bytes) -> dict[str, Any]:
    """Parse and validate a JSON client message."""
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProtocolError("mensaje JSON inválido") from exc
    if not isinstance(payload, dict):
        raise ProtocolError("el mensaje debe ser un objeto JSON")
    message_type = payload.get("type")
    if message_type not in MESSAGE_TYPES:
        raise ProtocolError(f"tipo de mensaje desconocido: {message_type!r}")
    return payload


def parse_landmarks(
    payload: dict[str, Any],
) -> tuple[NDArray[np.float64], int, int]:
    """Build a full 478×3 landmark array from the client's 24 points.

    Returns ``(points, width, height)``.
    """
    raw_points = payload.get("points")
    if not isinstance(raw_points, list) or len(raw_points) != LANDMARK_COUNT:
        raise ProtocolError(
            f"se esperaban {LANDMARK_COUNT} landmarks y se recibieron "
            f"{len(raw_points) if isinstance(raw_points, list) else 'ninguno'}"
        )

    width = _frame_dimension(payload.get("width"), "width")
    height = _frame_dimension(payload.get("height"), "height")

    points = np.zeros((FACE_MESH_SIZE, 3), dtype=np.float64)
    for index, raw in enumerate(raw_points):
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            raise ProtocolError(f"landmark {index} inválido")
        try:
            x = float(raw[0])
            y = float(raw[1])
            z = float(raw[2]) if len(raw) > 2 else 0.0
        except (TypeError, ValueError) as exc:
            raise ProtocolError(f"landmark {index} no numérico") from exc
        if not all(math.isfinite(value) for value in (x, y, z)):
            raise ProtocolError(f"landmark {index} no finito")
        if not (-2.0 <= x <= 3.0 and -2.0 <= y <= 3.0):
            raise ProtocolError(f"landmark {index} fuera de rango")
        points[CLIENT_LANDMARK_IDS[index]] = (x, y, z)

    return points, width, height


def _frame_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ProtocolError(f"{name} inválido")
    try:
        dimension = int(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{name} inválido") from exc
    if not 1 <= dimension <= MAX_FRAME_DIMENSION:
        raise ProtocolError(f"{name} fuera de rango")
    return dimension


def report_payload(
    report: DrowsinessReport,
    *,
    threshold: float,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a :class:`DrowsinessReport` for the browser."""
    return {
        "type": "report",
        "state": report.state.value,
        "reasons": list(report.reasons),
        "face": report.face_detected,
        "ear": _round(report.ear),
        "perclos": _round(report.perclos),
        "eye_closed_seconds": _round(report.eye_closed_seconds),
        "blink_count": report.blink_count,
        "blink_rate": _round(report.blink_rate),
        "yawn_count": report.yawn_count,
        "pitch": _round(report.pitch),
        "yaw": _round(report.yaw),
        "state_duration": _round(report.state_duration),
        "threshold": _round(threshold),
        "calibration": calibration,
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)
