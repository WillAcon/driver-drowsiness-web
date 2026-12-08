from __future__ import annotations

from dataclasses import replace

import pytest

from drowsiness.config import DetectionConfig
from drowsiness.drowsiness_detector import DrowsinessDetector
from drowsiness.types import (
    DrowsinessState,
    EyeMetrics,
    HeadPose,
    MouthMetrics,
)


def make_config(**overrides: object) -> DetectionConfig:
    base = DetectionConfig(
        eye_closure_seconds=1.0,
        perclos_window_seconds=10.0,
        perclos_min_history_seconds=0.0,
        perclos_warning_threshold=0.20,
        perclos_drowsy_threshold=0.35,
        head_down_seconds=0.5,
        unknown_grace_seconds=1.0,
        recovery_seconds=2.0,
    )
    return replace(base, **overrides)


def eyes(closed: bool) -> EyeMetrics:
    ear = 0.10 if closed else 0.30
    return EyeMetrics(ear_left=ear, ear_right=ear, ear=ear, is_closed=closed)


def mouth(*, yawning: bool = False, count: int = 0) -> MouthMetrics:
    return MouthMetrics(
        mar=0.7 if yawning else 0.1,
        is_yawning=yawning,
        yawn_duration=0.6 if yawning else 0.0,
        yawn_count=count,
    )


def feed(
    detector: DrowsinessDetector,
    start: float,
    end: float,
    step: float,
    closed: bool,
) -> None:
    timestamp = start
    while timestamp <= end + 1e-9:
        detector.update(eyes(closed), None, None, timestamp)
        timestamp += step


def test_open_eyes_are_normal() -> None:
    detector = DrowsinessDetector(make_config())

    feed(detector, 0.0, 2.0, 0.1, closed=False)

    report = detector.update(eyes(False), None, None, 2.1)
    assert report.state is DrowsinessState.NORMAL
    assert report.face_detected is True
    assert report.reasons == ()


def test_sustained_closure_becomes_drowsy() -> None:
    detector = DrowsinessDetector(make_config(eye_closure_seconds=1.0))

    detector.update(eyes(False), None, None, 0.0)
    feed(detector, 0.5, 1.5, 0.1, closed=True)

    report = detector.update(eyes(True), None, None, 1.6)
    assert report.state is DrowsinessState.DROWSY
    assert "eye_closure" in report.reasons
    assert report.eye_closed_seconds >= 1.0


def test_short_closure_is_a_blink_not_a_yawn() -> None:
    detector = DrowsinessDetector(
        make_config(perclos_warning_threshold=0.9, perclos_drowsy_threshold=0.99)
    )

    detector.update(eyes(False), None, None, 0.0)
    detector.update(eyes(True), None, None, 0.1)
    report = detector.update(eyes(False), None, None, 0.2)

    assert report.blink_count == 1
    assert report.state is DrowsinessState.NORMAL


def test_long_closure_is_not_counted_as_blink() -> None:
    detector = DrowsinessDetector(
        make_config(
            eye_closure_seconds=5.0,
            perclos_warning_threshold=0.9,
            perclos_drowsy_threshold=0.99,
        )
    )

    detector.update(eyes(True), None, None, 1.0)
    detector.update(eyes(False), None, None, 1.6)

    assert detector.update(eyes(False), None, None, 1.7).blink_count == 0


def test_repetitive_closures_trigger_perclos() -> None:
    detector = DrowsinessDetector(
        make_config(
            eye_closure_seconds=5.0,
            perclos_window_seconds=4.0,
            perclos_warning_threshold=0.30,
            perclos_drowsy_threshold=0.45,
        )
    )

    timestamp = 0.0
    while timestamp <= 6.0:
        closed = (timestamp % 1.0) >= 0.5
        detector.update(eyes(closed), None, None, timestamp)
        timestamp += 0.25

    report = detector.update(eyes(False), None, None, 6.1)
    assert 0.40 <= report.perclos <= 0.60
    assert report.state is DrowsinessState.DROWSY
    assert "perclos_drowsy" in report.reasons


def test_perclos_ignored_until_minimum_history() -> None:
    detector = DrowsinessDetector(
        make_config(eye_closure_seconds=10.0, perclos_min_history_seconds=5.0)
    )

    feed(detector, 0.0, 1.0, 0.1, closed=True)

    report = detector.update(eyes(True), None, None, 1.1)
    assert report.perclos == 0.0
    assert report.state is DrowsinessState.NORMAL


def test_yawn_raises_warning() -> None:
    detector = DrowsinessDetector(make_config())

    report = detector.update(eyes(False), mouth(yawning=True), None, 0.0)

    assert report.state is DrowsinessState.WARNING
    assert "yawn" in report.reasons
    assert report.mar == pytest.approx(0.7)


def test_sustained_head_down_raises_warning() -> None:
    detector = DrowsinessDetector(make_config(head_down_seconds=0.5))
    down = HeadPose(yaw=0.0, pitch=30.0, roll=0.0)

    detector.update(eyes(False), None, down, 0.0)
    detector.update(eyes(False), None, down, 0.2)
    detector.update(eyes(False), None, down, 0.4)
    report = detector.update(eyes(False), None, down, 0.6)

    assert report.state is DrowsinessState.WARNING
    assert "head_down" in report.reasons


def test_head_up_does_not_warn() -> None:
    detector = DrowsinessDetector(make_config())
    up = HeadPose(yaw=0.0, pitch=-30.0, roll=0.0)

    report = detector.update(eyes(False), None, up, 0.0)
    report = detector.update(eyes(False), None, up, 1.0)

    assert report.state is DrowsinessState.NORMAL


def test_no_face_is_unknown() -> None:
    detector = DrowsinessDetector(make_config())

    report = detector.update(None, None, None, 0.0)

    assert report.state is DrowsinessState.UNKNOWN
    assert report.reasons == ("no_face",)
    assert report.face_detected is False


def test_face_loss_holds_then_becomes_unknown() -> None:
    detector = DrowsinessDetector(make_config(unknown_grace_seconds=1.0))
    detector.update(eyes(False), None, None, 0.0)

    held = detector.update(None, None, None, 0.5)
    lost = detector.update(None, None, None, 1.0)

    assert held.state is DrowsinessState.NORMAL
    assert held.reasons == ("face_lost",)
    assert lost.state is DrowsinessState.UNKNOWN
    assert lost.reasons == ("no_face",)


def test_face_return_restores_normal() -> None:
    detector = DrowsinessDetector(make_config(unknown_grace_seconds=1.0))
    detector.update(eyes(False), None, None, 0.0)
    detector.update(None, None, None, 2.0)

    report = detector.update(eyes(False), None, None, 2.1)

    assert report.state is DrowsinessState.NORMAL


def test_recovery_waits_before_leaving_drowsy() -> None:
    detector = DrowsinessDetector(
        make_config(
            eye_closure_seconds=0.5,
            recovery_seconds=2.0,
            perclos_warning_threshold=0.9,
            perclos_drowsy_threshold=0.99,
        )
    )

    detector.update(eyes(False), None, None, 0.0)
    feed(detector, 0.1, 0.7, 0.1, closed=True)
    assert detector.update(eyes(True), None, None, 0.8).state is DrowsinessState.DROWSY

    timestamp = 0.9
    while timestamp <= 2.6:
        detector.update(eyes(False), None, None, timestamp)
        timestamp += 0.1
    still_drowsy = detector.update(eyes(False), None, None, 2.6)
    recovered = detector.update(eyes(False), None, None, 2.9)

    assert still_drowsy.state is DrowsinessState.DROWSY
    assert recovered.state is DrowsinessState.NORMAL


def test_timestamp_must_be_monotonic() -> None:
    detector = DrowsinessDetector(make_config())
    detector.update(eyes(False), None, None, 1.0)

    with pytest.raises(ValueError, match="monotónicamente"):
        detector.update(eyes(False), None, None, 0.5)


def test_report_contains_all_metrics() -> None:
    detector = DrowsinessDetector(make_config())
    pose = HeadPose(yaw=2.0, pitch=3.0, roll=1.0)

    report = detector.update(eyes(False), mouth(), pose, 0.0)

    assert report.ear == pytest.approx(0.30)
    assert report.mar == pytest.approx(0.1)
    assert report.yaw == pytest.approx(2.0)
    assert report.pitch == pytest.approx(3.0)
    assert report.blink_count == 0
    assert report.blink_rate == 0.0
    assert report.yawn_count == 0
    assert report.state_duration == pytest.approx(0.0)


def test_reset_clears_state() -> None:
    detector = DrowsinessDetector(make_config())
    feed(detector, 0.0, 1.2, 0.1, closed=True)
    assert detector.state is DrowsinessState.DROWSY

    detector.reset()

    assert detector.state is DrowsinessState.UNKNOWN
    report = detector.update(eyes(False), None, None, 0.0)
    assert report.blink_count == 0
    assert report.state is DrowsinessState.NORMAL
