"""Shared data contracts of the detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

#: (N, 3) array of normalized facial landmarks: x, y in [0, 1], z relative depth.
Landmarks = NDArray[np.float64]


class DrowsinessState(Enum):
    """Estimated driver state."""

    UNKNOWN = "UNKNOWN"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DROWSY = "DROWSY"


@dataclass(frozen=True, slots=True)
class EyeMetrics:
    """Eye Aspect Ratio results for both eyes in a single frame."""

    ear_left: float
    ear_right: float
    ear: float
    is_closed: bool


@dataclass(frozen=True, slots=True)
class MouthMetrics:
    """Mouth Aspect Ratio and yawn state."""

    mar: float
    is_yawning: bool
    yawn_duration: float
    yawn_count: int


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Head orientation in degrees.

    Convention: ``pitch`` is positive when the head tilts *down* (nose moving
    down), negative when looking up; ``yaw`` is positive when the nose moves to
    the image left; ``roll`` follows the same right-hand rule. When a neutral
    reference has been set on the estimator, values are relative to it.
    """

    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True, slots=True)
class DrowsinessReport:
    """Snapshot produced by :class:`DrowsinessDetector` for one frame."""

    timestamp: float
    state: DrowsinessState
    reasons: tuple[str, ...]
    state_duration: float
    face_detected: bool
    ear: float | None
    perclos: float
    eye_closed_seconds: float
    blink_count: int
    blink_rate: float
    mar: float | None
    yawn_count: int
    yaw: float | None
    pitch: float | None


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    """Facial landmarks detected in a single frame.

    Attributes:
        points: Array of shape ``(N, 3)`` with normalized coordinates. ``x`` and
            ``y`` are in the image range ``[0, 1]``; ``z`` is a relative depth
            value (smaller is closer to the camera).
        timestamp: Monotonic timestamp of the frame, in seconds.
    """

    points: Landmarks
    timestamp: float

    def __post_init__(self) -> None:
        if not isinstance(self.points, np.ndarray):
            raise TypeError("points debe ser un numpy.ndarray")
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points debe tener forma (N, 3)")
        if self.points.shape[0] == 0:
            raise ValueError("points no puede estar vacío")
        if not np.isfinite(self.timestamp):
            raise ValueError("timestamp debe ser finito")

    @property
    def count(self) -> int:
        """Number of landmarks."""
        return int(self.points.shape[0])
