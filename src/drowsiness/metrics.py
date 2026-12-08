"""Pure metric functions: EAR, MAR, PERCLOS and related temporal helpers.

These functions have no state and no I/O, which makes them the most reusable
and testable part of the project (and the natural target for a future C++
backend).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike

Point: TypeAlias = Sequence[float]


def euclidean_distance(p1: Point, p2: Point) -> float:
    """2D Euclidean distance between two points (extra coordinates ignored)."""
    a = np.asarray(p1, dtype=np.float64)[:2]
    b = np.asarray(p2, dtype=np.float64)[:2]
    return float(np.linalg.norm(a - b))


def aspect_ratio(
    vertical_pairs: Sequence[tuple[Point, Point]],
    horizontal_pair: tuple[Point, Point],
) -> float:
    """Generic aspect ratio used by the eye and mouth analyzers.

    ``sum(vertical distances) / (2 * horizontal distance)``. Returns ``0.0``
    when the horizontal distance is degenerate, which avoids divisions by zero
    on failed or collapsed detections.
    """
    numerator = sum(euclidean_distance(a, b) for a, b in vertical_pairs)
    denominator = 2.0 * euclidean_distance(*horizontal_pair)
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def eye_aspect_ratio(points: ArrayLike) -> float:
    """Eye Aspect Ratio from the six EAR landmarks.

    ``EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)``

    Args:
        points: Array-like of shape ``(6, >=2)`` ordered as
            ``(corner, upper-left, upper-right, corner, lower-right, lower-left)``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] != 6 or pts.shape[1] < 2:
        raise ValueError("se esperaban 6 puntos con al menos 2 coordenadas")
    p1, p2, p3, p4, p5, p6 = pts
    return aspect_ratio([(p2, p6), (p3, p5)], (p1, p4))


def mean_eye_aspect_ratio(left_points: ArrayLike, right_points: ArrayLike) -> tuple[float, float, float]:
    """Return ``(left_ear, right_ear, mean_ear)``."""
    left = eye_aspect_ratio(left_points)
    right = eye_aspect_ratio(right_points)
    return left, right, (left + right) / 2.0


def perclos(samples: Sequence[tuple[float, bool]], window_seconds: float) -> float:
    """Time-weighted PERCLOS over a sliding window.

    Each sample ``(timestamp, is_closed)`` applies until the next sample (or
    until the last timestamp, which is treated as "now"). The result is the
    fraction of observed time with closed eyes, in ``[0, 1]``.

    This is a practical proxy for the clinical P80 definition: it measures the
    proportion of time the eyes are closed, weighting by real elapsed time
    instead of frame counts, so it is robust to variable FPS.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds debe ser positivo")
    if not samples:
        return 0.0

    now = samples[-1][0]
    start = now - window_seconds
    closed_time = 0.0
    total_time = 0.0

    for index, (timestamp, is_closed) in enumerate(samples):
        if timestamp < start:
            continue
        segment_start = max(timestamp, start)
        segment_end = samples[index + 1][0] if index + 1 < len(samples) else now
        duration = max(0.0, min(segment_end, now) - segment_start)
        total_time += duration
        if is_closed:
            closed_time += duration

    return closed_time / total_time if total_time > 0.0 else 0.0


def blink_rate_per_minute(
    blink_timestamps: Sequence[float],
    now: float,
    session_start: float,
    window_seconds: float = 60.0,
) -> float:
    """Blinks per minute within the trailing window, using observed time.

    ``session_start`` prevents overestimating the rate during the first minute
    of a session, when less than a full window has elapsed.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds debe ser positivo")
    window_start = max(now - window_seconds, session_start)
    elapsed = now - window_start
    if elapsed <= 0.0:
        return 0.0
    count = sum(1 for timestamp in blink_timestamps if window_start <= timestamp <= now)
    return count * 60.0 / elapsed
