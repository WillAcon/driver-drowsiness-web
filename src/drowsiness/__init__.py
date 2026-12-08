"""Detection core shared by the web application.

This package contains only the logic reusable outside the browser: metrics,
temporal evaluation, calibration, configuration and session recording. Camera
capture and facial landmark detection happen in the browser.
"""

from .calibration import CalibrationPhase, CalibrationResult, CalibrationSession
from .config import ConfigError, Settings, load_settings
from .drowsiness_detector import DrowsinessDetector
from .eye_analyzer import EyeAnalyzer, estimate_ear_threshold
from .head_pose import HeadPoseEstimator
from .mouth_analyzer import MouthAnalyzer
from .paths import PROJECT_ROOT
from .session_manager import SessionManager, SessionSummary
from .types import (
    DrowsinessReport,
    DrowsinessState,
    EyeMetrics,
    FaceLandmarks,
    HeadPose,
    MouthMetrics,
)

__all__ = [
    "PROJECT_ROOT",
    "CalibrationPhase",
    "CalibrationResult",
    "CalibrationSession",
    "ConfigError",
    "DrowsinessDetector",
    "DrowsinessReport",
    "DrowsinessState",
    "EyeAnalyzer",
    "EyeMetrics",
    "FaceLandmarks",
    "HeadPose",
    "HeadPoseEstimator",
    "MouthAnalyzer",
    "MouthMetrics",
    "SessionManager",
    "SessionSummary",
    "Settings",
    "estimate_ear_threshold",
    "load_settings",
]
__version__ = "0.1.0"
