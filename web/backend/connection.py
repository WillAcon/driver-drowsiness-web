"""Per-connection web session: detection state, calibration and logging.

Each browser connection gets its own analyzers so multiple users never share
thresholds, buffers or sessions. The heavy temporal logic is the same code used
by the desktop application.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from numpy.typing import NDArray

from drowsiness.calibration import CalibrationPhase, CalibrationSession
from drowsiness.config import Settings
from drowsiness.drowsiness_detector import DrowsinessDetector
from drowsiness.eye_analyzer import EyeAnalyzer
from drowsiness.head_pose import HeadPoseEstimator
from drowsiness.mouth_analyzer import MouthAnalyzer
from drowsiness.session_manager import SessionManager, SessionSummary
from drowsiness.types import HeadPose

from .protocol import parse_landmarks, report_payload


class WebSession:
    """Detection pipeline for one WebSocket connection."""

    def __init__(
        self,
        settings: Settings,
        *,
        session_dir: Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        detection = settings.detection
        self._eye = EyeAnalyzer(detection.ear_threshold)
        self._mouth = MouthAnalyzer(detection.mar_threshold, detection.yawn_min_seconds)
        self._head = HeadPoseEstimator(smoothing=0.4)
        self._detector = DrowsinessDetector(detection, settings.head_pose)

        session_config = settings.session
        if session_dir is not None:
            session_config = replace(session_config, output_dir=session_dir)
        self._session = SessionManager(session_config, metadata)
        self._session.start()

        self._calibration: CalibrationSession | None = None
        self._previous_reference: HeadPose | None = None

    @property
    def session_id(self) -> str:
        return self._session.session_id

    @property
    def calibrating(self) -> bool:
        return self._calibration is not None

    @property
    def threshold(self) -> float:
        return self._eye.threshold

    def handle(self, payload: dict[str, Any], now: float | None = None) -> list[dict[str, Any]]:
        """Process one validated client message and return messages for the client."""
        timestamp = time.monotonic() if now is None else now
        message_type = payload["type"]

        if message_type == "landmarks":
            points, width, height = parse_landmarks(payload)
            return self.process_landmarks(points, width, height, timestamp)
        if message_type == "no_face":
            return [self.process_no_face(timestamp)]
        if message_type == "calibrate_start":
            return [self.start_calibration(timestamp)]
        if message_type == "calibrate_cancel":
            return [self.cancel_calibration()]
        if message_type == "reset":
            return [self.reset()]
        if message_type == "ping":
            return [{"type": "pong", "server_time": round(timestamp, 3)}]
        return [{"type": "error", "message": f"tipo no soportado: {message_type}"}]

    def process_landmarks(
        self,
        points: NDArray,
        width: int,
        height: int,
        now: float,
    ) -> list[dict[str, Any]]:
        eye = self._eye.analyze(points)
        mouth = self._mouth.update(points, now)
        pose = self._head.estimate(points, (height, width))
        report = self._detector.update(eye, mouth, pose, now)

        events: list[dict[str, Any]] = []
        if self._calibration is not None:
            phase = self._calibration.update(now, ear=eye.ear, pose=pose)
            if phase is CalibrationPhase.DONE:
                events.append(self._finish_calibration())
        else:
            self._session.log(report)

        events.insert(
            0,
            report_payload(
                report,
                threshold=self._eye.threshold,
                calibration=self._calibration_status(now),
            ),
        )
        return events

    def process_no_face(self, now: float) -> dict[str, Any]:
        self._mouth.interrupt()
        self._head.reset()
        report = self._detector.update(None, None, None, now)
        if self._calibration is not None:
            self._calibration.update(now)
        else:
            self._session.log(report)
        return report_payload(
            report,
            threshold=self._eye.threshold,
            calibration=self._calibration_status(now),
        )

    def start_calibration(self, now: float | None = None) -> dict[str, Any]:
        if self._calibration is not None:
            return {"type": "error", "message": "ya hay una calibración en curso"}
        config = self._settings.detection.calibration
        if not config.enabled:
            return {"type": "error", "message": "la calibración está deshabilitada"}

        timestamp = time.monotonic() if now is None else now
        self._previous_reference = self._head.reference
        self._head.set_reference(None)
        self._head.reset()
        self._detector.reset()
        self._calibration = CalibrationSession(
            open_seconds=config.open_seconds,
            closed_seconds=config.closed_seconds,
            neutral_seconds=config.neutral_seconds,
        )
        self._calibration.start(timestamp)
        return {"type": "calibration_started", "phase": CalibrationPhase.OPEN.value}

    def cancel_calibration(self) -> dict[str, Any]:
        if self._calibration is None:
            return {"type": "error", "message": "no hay calibración activa"}
        self._calibration.cancel()
        self._calibration = None
        self._head.set_reference(self._previous_reference)
        self._previous_reference = None
        self._detector.reset()
        return {"type": "calibration_cancelled"}

    def reset(self) -> dict[str, Any]:
        self._calibration = None
        self._previous_reference = None
        self._eye.set_threshold(self._settings.detection.ear_threshold)
        self._head.set_reference(None)
        self._head.reset()
        self._mouth.interrupt()
        self._detector.reset()
        return {"type": "reset", "threshold": round(self._eye.threshold, 4)}

    def close(self) -> SessionSummary | None:
        if self._calibration is not None:
            self._calibration.cancel()
            self._calibration = None
        return self._session.close()

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _finish_calibration(self) -> dict[str, Any]:
        session = self._calibration
        self._calibration = None
        if session is None:
            return {"type": "error", "message": "no hay calibración activa"}

        try:
            result = session.result()
            threshold = self._eye.calibrate(
                result.open_ear_samples, result.closed_ear_samples
            )
            self._head.set_reference(CalibrationSession.neutral_pose(result))
            message = {
                "type": "calibration_done",
                "threshold": round(threshold, 4),
                "message": "Calibración completada",
            }
        except ValueError as exc:
            self._head.set_reference(self._previous_reference)
            message = {"type": "calibration_failed", "message": str(exc)}
        finally:
            self._previous_reference = None
            self._detector.reset()
        return message

    def _calibration_status(self, now: float) -> dict[str, Any] | None:
        if self._calibration is None:
            return None
        return {
            "phase": self._calibration.phase.value,
            "remaining": round(self._calibration.remaining(now), 2),
        }


__all__ = ["WebSession"]
