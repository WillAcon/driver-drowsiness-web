from __future__ import annotations

import numpy as np
import pytest

from drowsiness.types import DrowsinessReport, DrowsinessState
from web.backend.protocol import (
    CLIENT_LANDMARK_IDS,
    LANDMARK_COUNT,
    ProtocolError,
    parse_landmarks,
    parse_message,
    report_payload,
)


def _client_points(face) -> list[list[float]]:  # type: ignore[no-untyped-def]
    full = face()
    return [[float(value) for value in full[index]] for index in CLIENT_LANDMARK_IDS]


def test_landmark_count_is_the_expected_subset() -> None:
    assert LANDMARK_COUNT == 24
    assert len(set(CLIENT_LANDMARK_IDS)) == LANDMARK_COUNT


def test_valid_landmarks_are_rebuilt(face) -> None:  # type: ignore[no-untyped-def]
    points = _client_points(face)

    rebuilt, width, height = parse_landmarks(
        {"points": points, "width": 1280, "height": 720}
    )

    assert rebuilt.shape == (478, 3)
    assert (width, height) == (1280, 720)
    for source, index in zip(points, CLIENT_LANDMARK_IDS):
        np.testing.assert_allclose(rebuilt[index], source)


def test_wrong_landmark_count_is_rejected(face) -> None:  # type: ignore[no-untyped-def]
    points = _client_points(face)[:-1]

    with pytest.raises(ProtocolError, match="24"):
        parse_landmarks({"points": points, "width": 640, "height": 480})


def test_invalid_coordinates_are_rejected(face) -> None:  # type: ignore[no-untyped-def]
    points = _client_points(face)
    points[0] = [float("nan"), 0.5, 0.0]

    with pytest.raises(ProtocolError, match="no finito"):
        parse_landmarks({"points": points, "width": 640, "height": 480})


def test_frame_dimensions_are_validated(face) -> None:  # type: ignore[no-untyped-def]
    points = _client_points(face)

    with pytest.raises(ProtocolError, match="width"):
        parse_landmarks({"points": points, "width": 0, "height": 480})
    with pytest.raises(ProtocolError, match="height"):
        parse_landmarks({"points": points, "width": 640, "height": "x"})


def test_message_validation() -> None:
    assert parse_message('{"type": "ping"}')["type"] == "ping"

    with pytest.raises(ProtocolError):
        parse_message("no-json")
    with pytest.raises(ProtocolError):
        parse_message("[]")
    with pytest.raises(ProtocolError):
        parse_message('{"type": "unknown"}')


def test_report_payload_is_serializable() -> None:
    report = DrowsinessReport(
        timestamp=1.0,
        state=DrowsinessState.WARNING,
        reasons=("yawn",),
        state_duration=0.5,
        face_detected=True,
        ear=0.3,
        perclos=0.1,
        eye_closed_seconds=0.0,
        blink_count=2,
        blink_rate=10.0,
        mar=0.7,
        yawn_count=1,
        yaw=1.23456,
        pitch=-2.0,
    )

    payload = report_payload(
        report,
        threshold=0.21,
        calibration={"phase": "open", "remaining": 2.5},
    )

    assert payload["type"] == "report"
    assert payload["state"] == "WARNING"
    assert payload["reasons"] == ["yawn"]
    assert payload["threshold"] == 0.21
    assert payload["calibration"]["phase"] == "open"
