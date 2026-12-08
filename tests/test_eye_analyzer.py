from __future__ import annotations

import pytest

from drowsiness.eye_analyzer import EyeAnalyzer, estimate_ear_threshold


def test_open_eyes_are_above_default_threshold(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(face(ear_gap=0.04))

    assert metrics.ear == pytest.approx(0.4, abs=1e-6)
    assert metrics.ear_left == pytest.approx(metrics.ear_right)
    assert metrics.is_closed is False


def test_closed_eyes_are_detected(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(face(ear_gap=0.0))

    assert metrics.ear == pytest.approx(0.0)
    assert metrics.is_closed is True


def test_threshold_changes_classification(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.5)

    assert analyzer.analyze(face(ear_gap=0.04)).is_closed is True


def test_threshold_is_validated() -> None:
    with pytest.raises(ValueError):
        EyeAnalyzer(threshold=0.0)
    with pytest.raises(ValueError):
        EyeAnalyzer(threshold=0.95)


def test_estimate_threshold_midpoint() -> None:
    threshold = estimate_ear_threshold([0.30, 0.32], [0.10, 0.12])

    assert threshold == pytest.approx(0.21)


def test_estimate_threshold_alpha() -> None:
    threshold = estimate_ear_threshold([0.30, 0.32], [0.10, 0.12], alpha=0.25)

    assert threshold == pytest.approx(0.16)


def test_estimate_threshold_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        estimate_ear_threshold([], [0.1])
    with pytest.raises(ValueError):
        estimate_ear_threshold([0.3], [0.1], alpha=1.5)
    with pytest.raises(ValueError):
        estimate_ear_threshold([0.1], [0.3])


def test_calibrate_updates_threshold(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    threshold = analyzer.calibrate([0.30, 0.32], [0.10, 0.12])

    assert threshold == pytest.approx(0.21)
    assert analyzer.threshold == pytest.approx(0.21)
