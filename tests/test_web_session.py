from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from drowsiness.config import CalibrationConfig, SessionConfig, load_settings
from drowsiness.head_pose import CANONICAL_FACE_POINTS
from drowsiness.landmarks import HEAD_POSE_INDICES
from web.backend.connection import WebSession


def with_head(
    points: np.ndarray,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shape: tuple[int, int] = (720, 1280),
) -> np.ndarray:
    """Add plausible head-pose landmarks to a synthetic face."""
    height, width = shape
    camera = np.array(
        [[width, 0.0, width / 2.0], [0.0, width, height / 2.0], [0.0, 0.0, 1.0]]
    )
    projected, _ = cv2.projectPoints(
        CANONICAL_FACE_POINTS,
        np.radians(np.array(rotation_deg, dtype=np.float64)),
        np.array([0.0, 0.0, 300.0]),
        camera,
        None,
    )
    output = points.copy()
    for index, (x, y) in zip(HEAD_POSE_INDICES, projected[:, 0, :]):
        # Keep the synthetic eye corners consistent with the EAR geometry.
        if index in (33, 263):
            continue
        output[index] = (x / width, y / height, 0.0)
    return output


def make_settings(**overrides: object):  # type: ignore[no-untyped-def]
    base = load_settings(env={})
    detection = replace(
        base.detection,
        eye_closure_seconds=5.0,
        perclos_warning_threshold=0.9,
        perclos_drowsy_threshold=0.99,
        calibration=CalibrationConfig(
            open_seconds=0.6, closed_seconds=0.6, neutral_seconds=0.6
        ),
    )
    return replace(
        base,
        detection=detection,
        session=SessionConfig(log_events=False),
        **overrides,
    )


def test_normal_frame_produces_report(face) -> None:  # type: ignore[no-untyped-def]
    session = WebSession(make_settings())
    points = with_head(face(ear_gap=0.04))

    messages = session.process_landmarks(points, 1280, 720, 0.0)

    report = messages[0]
    assert report["type"] == "report"
    assert report["state"] == "NORMAL"
    assert report["face"] is True
    assert report["ear"] == pytest.approx(0.4, abs=1e-3)
    assert report["calibration"] is None
    session.close()


def test_no_face_is_unknown(face) -> None:  # type: ignore[no-untyped-def]
    settings = make_settings()
    settings = replace(
        settings, detection=replace(settings.detection, unknown_grace_seconds=0.5)
    )
    session = WebSession(settings)
    session.process_landmarks(with_head(face()), 1280, 720, 0.0)

    held = session.process_no_face(0.2)
    lost = session.process_no_face(0.6)

    assert held["face"] is False
    assert held["state"] == "NORMAL"
    assert lost["state"] == "UNKNOWN"
    assert "no_face" in lost["reasons"]
    session.close()


def test_calibration_updates_threshold(face) -> None:  # type: ignore[no-untyped-def]
    session = WebSession(make_settings())
    open_face = with_head(face(ear_gap=0.04))
    closed_face = with_head(face(ear_gap=0.0))
    neutral_face = with_head(face(ear_gap=0.04), rotation_deg=(5.0, 0.0, 0.0))

    assert session.start_calibration(0.0)["type"] == "calibration_started"

    timestamp = 0.05
    while timestamp < 0.6:
        session.process_landmarks(open_face, 1280, 720, round(timestamp, 2))
        timestamp += 0.05
    while timestamp < 1.2:
        session.process_landmarks(closed_face, 1280, 720, round(timestamp, 2))
        timestamp += 0.05
    while timestamp < 1.8:
        session.process_landmarks(neutral_face, 1280, 720, round(timestamp, 2))
        timestamp += 0.05

    messages = session.process_landmarks(open_face, 1280, 720, 1.8)
    done = [message for message in messages if message.get("type") == "calibration_done"]

    assert done, messages
    assert done[0]["threshold"] == pytest.approx(0.2, abs=0.01)
    assert session.threshold == pytest.approx(0.2, abs=0.01)
    assert session.calibrating is False
    session.close()


def test_calibration_can_be_cancelled(face) -> None:  # type: ignore[no-untyped-def]
    session = WebSession(make_settings())
    session.start_calibration(0.0)

    response = session.cancel_calibration()

    assert response["type"] == "calibration_cancelled"
    assert session.calibrating is False
    session.close()


def test_double_calibration_is_rejected(face) -> None:  # type: ignore[no-untyped-def]
    session = WebSession(make_settings())
    session.start_calibration(0.0)

    response = session.start_calibration(0.1)

    assert response["type"] == "error"
    session.close()


def test_reset_restores_defaults(face) -> None:  # type: ignore[no-untyped-def]
    settings = make_settings()
    session = WebSession(settings)
    session._eye.set_threshold(0.33)  # white-box: verify reset path

    response = session.reset()

    assert response["type"] == "reset"
    assert session.threshold == pytest.approx(settings.detection.ear_threshold)
    session.close()


def test_ping(face) -> None:  # type: ignore[no-untyped-def]
    session = WebSession(make_settings())

    response = session.handle({"type": "ping"}, now=0.0)

    assert response[0]["type"] == "pong"
    session.close()
