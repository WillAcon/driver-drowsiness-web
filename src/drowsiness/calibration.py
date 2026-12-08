"""Guided calibration: open eyes, closed eyes and neutral head pose.

The session is pure domain logic (no camera, no UI): the application feeds it
timestamps and samples, and it advances through phases by elapsed time. This
keeps calibration testable and reusable from a future client.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .eye_analyzer import estimate_ear_threshold
from .head_pose import HeadPoseEstimator
from .types import HeadPose


class CalibrationPhase(Enum):
    OPEN = "open"
    CLOSED = "closed"
    NEUTRAL = "neutral"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Outcome of a complete calibration run."""

    ear_threshold: float
    open_ear_samples: tuple[float, ...]
    closed_ear_samples: tuple[float, ...]
    neutral_poses: tuple[HeadPose, ...]


class CalibrationSession:
    """Time-driven calibration state machine."""

    MIN_EAR_SAMPLES = 10
    MIN_POSE_SAMPLES = 3

    def __init__(
        self,
        open_seconds: float = 4.0,
        closed_seconds: float = 3.0,
        neutral_seconds: float = 3.0,
    ) -> None:
        for name, value in (
            ("open_seconds", open_seconds),
            ("closed_seconds", closed_seconds),
            ("neutral_seconds", neutral_seconds),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} debe ser positivo")
        self._durations = {
            CalibrationPhase.OPEN: float(open_seconds),
            CalibrationPhase.CLOSED: float(closed_seconds),
            CalibrationPhase.NEUTRAL: float(neutral_seconds),
        }
        self._phase = CalibrationPhase.DONE
        self._phase_start = 0.0
        self._active = False
        self._finished = False
        self._open_samples: list[float] = []
        self._closed_samples: list[float] = []
        self._neutral_poses: list[HeadPose] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def phase(self) -> CalibrationPhase:
        return self._phase

    def start(self, now: float) -> None:
        """Begin a new calibration run at ``now``."""
        self._phase = CalibrationPhase.OPEN
        self._phase_start = now
        self._active = True
        self._finished = False
        self._open_samples = []
        self._closed_samples = []
        self._neutral_poses = []

    def cancel(self) -> None:
        self._phase = CalibrationPhase.DONE
        self._active = False
        self._finished = False

    def remaining(self, now: float) -> float:
        """Seconds left in the current phase (0 when inactive)."""
        if not self._active:
            return 0.0
        return max(0.0, self._phase_start + self._durations[self._phase] - now)

    def update(
        self,
        now: float,
        *,
        ear: float | None = None,
        pose: HeadPose | None = None,
    ) -> CalibrationPhase:
        """Advance time and collect a sample for the active phase."""
        if not self._active:
            return self._phase

        self._advance(now)
        if self._active:
            if self._phase is CalibrationPhase.OPEN and ear is not None:
                self._open_samples.append(float(ear))
            elif self._phase is CalibrationPhase.CLOSED and ear is not None:
                self._closed_samples.append(float(ear))
            elif self._phase is CalibrationPhase.NEUTRAL and pose is not None:
                self._neutral_poses.append(pose)
        return self._phase

    def result(self) -> CalibrationResult:
        """Compute calibration outputs, or raise if the run is incomplete."""
        if not self._finished:
            raise ValueError("la calibración no ha terminado")
        if len(self._open_samples) < self.MIN_EAR_SAMPLES:
            raise ValueError(
                f"muestras insuficientes de ojos abiertos ({len(self._open_samples)})"
            )
        if len(self._closed_samples) < self.MIN_EAR_SAMPLES:
            raise ValueError(
                f"muestras insuficientes de ojos cerrados ({len(self._closed_samples)})"
            )
        if len(self._neutral_poses) < self.MIN_POSE_SAMPLES:
            raise ValueError(f"muestras insuficientes de pose neutra ({len(self._neutral_poses)})")

        return CalibrationResult(
            ear_threshold=estimate_ear_threshold(self._open_samples, self._closed_samples),
            open_ear_samples=tuple(self._open_samples),
            closed_ear_samples=tuple(self._closed_samples),
            neutral_poses=tuple(self._neutral_poses),
        )

    @staticmethod
    def neutral_pose(result: CalibrationResult) -> HeadPose:
        """Median neutral pose from a calibration result."""
        return HeadPoseEstimator.neutral_from(result.neutral_poses)

    def _advance(self, now: float) -> None:
        order = (
            CalibrationPhase.OPEN,
            CalibrationPhase.CLOSED,
            CalibrationPhase.NEUTRAL,
        )
        while self._active:
            duration = self._durations[self._phase]
            if now - self._phase_start < duration:
                return
            index = order.index(self._phase)
            self._phase_start += duration
            if index + 1 >= len(order):
                self._phase = CalibrationPhase.DONE
                self._active = False
                self._finished = True
                return
            self._phase = order[index + 1]
