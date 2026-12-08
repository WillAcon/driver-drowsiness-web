"""Eye analysis: EAR computation, closure threshold and calibration.

The analyzer is state-light on purpose: it converts landmarks into eye metrics
and owns the threshold, while the temporal interpretation (blinks, long
closures, PERCLOS) lives in :mod:`drowsiness.drowsiness_detector`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .landmarks import LEFT_EYE, RIGHT_EYE
from .metrics import mean_eye_aspect_ratio
from .types import EyeMetrics

#: Safe range for a calibrated threshold; values outside are almost always a
#: symptom of bad calibration samples rather than a useful setting.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.60


def estimate_ear_threshold(
    open_samples: Sequence[float],
    closed_samples: Sequence[float],
    *,
    alpha: float = 0.5,
) -> float:
    """Estimate a personal EAR threshold from calibration samples.

    ``tau = mean_closed + alpha * (mean_open - mean_closed)``. ``alpha=0.5`` is
    the midpoint; lower values are stricter (more likely to flag closure).

    Raises:
        ValueError: If samples are empty, ``alpha`` is outside ``[0, 1]``, or
            the open-eye mean is not above the closed-eye mean.
    """
    if not open_samples or not closed_samples:
        raise ValueError("se requieren muestras de ojos abiertos y cerrados")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha debe estar en [0, 1]")

    mean_open = float(np.mean(np.asarray(open_samples, dtype=np.float64)))
    mean_closed = float(np.mean(np.asarray(closed_samples, dtype=np.float64)))
    if mean_open <= mean_closed:
        raise ValueError(
            "la media de ojos abiertos debe ser mayor que la de ojos cerrados "
            f"({mean_open:.3f} <= {mean_closed:.3f})"
        )

    threshold = mean_closed + alpha * (mean_open - mean_closed)
    return float(np.clip(threshold, MIN_THRESHOLD, MAX_THRESHOLD))


class EyeAnalyzer:
    """Compute EAR for both eyes and classify them as open or closed."""

    def __init__(self, threshold: float = 0.21) -> None:
        self._threshold = 0.0
        self.set_threshold(threshold)

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_threshold(self, threshold: float) -> None:
        if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
            raise ValueError(
                f"threshold debe estar en [{MIN_THRESHOLD}, {MAX_THRESHOLD}], "
                f"recibido {threshold}"
            )
        self._threshold = float(threshold)

    def calibrate(
        self,
        open_samples: Sequence[float],
        closed_samples: Sequence[float],
        *,
        alpha: float = 0.5,
    ) -> float:
        """Set and return a calibrated threshold from labeled EAR samples."""
        threshold = estimate_ear_threshold(open_samples, closed_samples, alpha=alpha)
        self.set_threshold(threshold)
        return threshold

    def analyze(self, points: NDArray[np.float64]) -> EyeMetrics:
        """Compute EAR and closure status from a full landmark array."""
        left_points = points[list(LEFT_EYE)]
        right_points = points[list(RIGHT_EYE)]
        ear_left, ear_right, ear = mean_eye_aspect_ratio(left_points, right_points)
        return EyeMetrics(
            ear_left=ear_left,
            ear_right=ear_right,
            ear=ear,
            is_closed=ear < self._threshold,
        )
