from __future__ import annotations

import pytest

from drowsiness.calibration import CalibrationPhase, CalibrationSession
from drowsiness.types import HeadPose


def test_full_calibration_run() -> None:
    session = CalibrationSession(open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5)
    session.start(0.0)

    timestamp = 0.0
    while timestamp < 0.5:
        assert session.update(timestamp, ear=0.30) is CalibrationPhase.OPEN
        timestamp += 0.01
    while timestamp < 1.0:
        assert session.update(timestamp, ear=0.10) is CalibrationPhase.CLOSED
        timestamp += 0.01
    while timestamp < 1.5:
        assert (
            session.update(timestamp, pose=HeadPose(yaw=1.0, pitch=2.0, roll=3.0))
            is CalibrationPhase.NEUTRAL
        )
        timestamp += 0.01

    assert session.update(1.5) is CalibrationPhase.DONE
    assert session.active is False

    result = session.result()

    assert result.ear_threshold == pytest.approx(0.20)
    assert len(result.open_ear_samples) >= session.MIN_EAR_SAMPLES
    assert len(result.closed_ear_samples) >= session.MIN_EAR_SAMPLES
    neutral = CalibrationSession.neutral_pose(result)
    assert neutral == HeadPose(yaw=1.0, pitch=2.0, roll=3.0)


def test_remaining_time() -> None:
    session = CalibrationSession(open_seconds=2.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(10.0)

    assert session.remaining(10.5) == pytest.approx(1.5)
    assert session.remaining(20.0) == 0.0


def test_cancel_discards_run() -> None:
    session = CalibrationSession(open_seconds=1.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(0.0)
    session.update(0.1, ear=0.3)

    session.cancel()

    assert session.active is False
    with pytest.raises(ValueError, match="no ha terminado"):
        session.result()


def test_incomplete_run_cannot_produce_result() -> None:
    session = CalibrationSession(open_seconds=0.1, closed_seconds=0.1, neutral_seconds=0.1)
    session.start(0.0)

    session.update(0.0, ear=0.3)
    session.update(0.15, ear=0.1)
    session.update(0.25)
    session.update(0.35)

    with pytest.raises(ValueError, match="insuficientes"):
        session.result()


def test_jump_beyond_all_phases_finishes() -> None:
    session = CalibrationSession(open_seconds=0.1, closed_seconds=0.1, neutral_seconds=0.1)
    session.start(0.0)

    assert session.update(5.0) is CalibrationPhase.DONE
    assert session.active is False


def test_invalid_durations_are_rejected() -> None:
    with pytest.raises(ValueError):
        CalibrationSession(open_seconds=0.0)
    with pytest.raises(ValueError):
        CalibrationSession(closed_seconds=-1.0)
    with pytest.raises(ValueError):
        CalibrationSession(neutral_seconds=0.0)
