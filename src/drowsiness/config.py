"""Centralized, validated configuration.

Settings are loaded from YAML, then overridden by a small set of environment
variables, and finally validated before use. Invalid values raise
:class:`ConfigError` with a message pointing at the offending key, so that a
typo never silently changes detection behaviour.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .paths import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when the configuration file or an override is invalid."""


@dataclass(frozen=True, slots=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    enabled: bool = True
    open_seconds: float = 4.0
    closed_seconds: float = 3.0
    neutral_seconds: float = 3.0


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    model_path: Path = field(default_factory=lambda: DEFAULT_MODEL_PATH)
    ear_threshold: float = 0.21
    eye_closure_seconds: float = 2.0
    perclos_window_seconds: float = 60.0
    perclos_min_history_seconds: float = 5.0
    perclos_warning_threshold: float = 0.20
    perclos_drowsy_threshold: float = 0.35
    mar_threshold: float = 0.60
    yawn_min_seconds: float = 0.5
    head_down_seconds: float = 1.5
    unknown_grace_seconds: float = 3.0
    recovery_seconds: float = 4.0
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


@dataclass(frozen=True, slots=True)
class HeadPoseConfig:
    enabled: bool = True
    pitch_warning_deg: float = 25.0
    yaw_warning_deg: float = 35.0


@dataclass(frozen=True, slots=True)
class AlertConfig:
    enabled: bool = True
    sound_enabled: bool = True
    cooldown_seconds: float = 3.0


@dataclass(frozen=True, slots=True)
class SessionConfig:
    log_events: bool = True
    output_dir: Path = Path("sessions")


@dataclass(frozen=True, slots=True)
class Settings:
    """Fully validated application settings."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    head_pose: HeadPoseConfig = field(default_factory=HeadPoseConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    source_path: Path | None = None


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("se esperaba un entero, no un booleano")
    return int(value)


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("se esperaba un número, no un booleano")
    return float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "si", "sí"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise TypeError(f"valor booleano inválido: {value!r}")


def _as_str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("se esperaba una cadena")
    return value


def _as_path(value: Any) -> Path:
    if isinstance(value, Path):
        return value.expanduser()
    return Path(_as_str(value)).expanduser()


def _as_model_path(value: Any) -> Path:
    path = _as_path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _typed(
    section: Mapping[str, Any],
    key: str,
    default: T,
    caster: Callable[[Any], T],
    where: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> T:
    raw = section.get(key, default)
    try:
        value = caster(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}.{key} inválido: {raw!r}") from None
    if minimum is not None or maximum is not None:
        numeric = float(value)  # type: ignore[arg-type]
        if minimum is not None and numeric < minimum:
            raise ConfigError(f"{where}.{key} debe ser >= {minimum} (recibido {numeric})")
        if maximum is not None and numeric > maximum:
            raise ConfigError(f"{where}.{key} debe ser <= {maximum} (recibido {numeric})")
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    raw = data.get(name, {})
    if not isinstance(raw, Mapping):
        raise ConfigError(f"la sección '{name}' debe ser un mapa de claves y valores")
    return raw


def _warn_unknown(section: Mapping[str, Any], known: set[str], where: str) -> None:
    unknown = sorted(set(section) - known)
    if unknown:
        logger.warning("Claves desconocidas en %s ignoradas: %s", where, ", ".join(unknown))


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def _camera_config(section: Mapping[str, Any], env: Mapping[str, str]) -> CameraConfig:
    _warn_unknown(section, {"index", "width", "height", "fps", "mirror"}, "camera")
    values: dict[str, Any] = {}
    values["index"] = _typed(section, "index", 0, _as_int, "camera", minimum=0)
    values["width"] = _typed(section, "width", 1280, _as_int, "camera", minimum=1)
    values["height"] = _typed(section, "height", 720, _as_int, "camera", minimum=1)
    values["fps"] = _typed(section, "fps", 30, _as_int, "camera", minimum=1, maximum=240)
    values["mirror"] = _typed(section, "mirror", True, _as_bool, "camera")

    env_index = env.get("DROWSINESS_CAMERA_INDEX")
    if env_index:
        values["index"] = _typed({"index": env_index}, "index", 0, _as_int, "env", minimum=0)
    return CameraConfig(**values)


def _calibration_config(section: Mapping[str, Any]) -> CalibrationConfig:
    _warn_unknown(
        section,
        {"enabled", "open_seconds", "closed_seconds", "neutral_seconds"},
        "detection.calibration",
    )
    return CalibrationConfig(
        enabled=_typed(section, "enabled", True, _as_bool, "detection.calibration"),
        open_seconds=_typed(
            section, "open_seconds", 4.0, _as_float, "detection.calibration", minimum=0.5
        ),
        closed_seconds=_typed(
            section, "closed_seconds", 3.0, _as_float, "detection.calibration", minimum=0.5
        ),
        neutral_seconds=_typed(
            section, "neutral_seconds", 3.0, _as_float, "detection.calibration", minimum=0.5
        ),
    )


def _detection_config(
    section: Mapping[str, Any], env: Mapping[str, str]
) -> DetectionConfig:
    keys = {
        "model_path",
        "ear_threshold",
        "eye_closure_seconds",
        "perclos_window_seconds",
        "perclos_min_history_seconds",
        "perclos_warning_threshold",
        "perclos_drowsy_threshold",
        "mar_threshold",
        "yawn_min_seconds",
        "head_down_seconds",
        "unknown_grace_seconds",
        "recovery_seconds",
        "calibration",
    }
    _warn_unknown(section, keys, "detection")
    values: dict[str, Any] = {
        "model_path": _typed(
            section, "model_path", DEFAULT_MODEL_PATH, _as_model_path, "detection"
        ),
        "ear_threshold": _typed(
            section, "ear_threshold", 0.21, _as_float, "detection", minimum=0.01, maximum=0.9
        ),
        "eye_closure_seconds": _typed(
            section, "eye_closure_seconds", 2.0, _as_float, "detection", minimum=0.1
        ),
        "perclos_window_seconds": _typed(
            section, "perclos_window_seconds", 60.0, _as_float, "detection", minimum=1.0
        ),
        "perclos_min_history_seconds": _typed(
            section,
            "perclos_min_history_seconds",
            5.0,
            _as_float,
            "detection",
            minimum=0.0,
        ),
        "perclos_warning_threshold": _typed(
            section,
            "perclos_warning_threshold",
            0.20,
            _as_float,
            "detection",
            minimum=0.0,
            maximum=1.0,
        ),
        "perclos_drowsy_threshold": _typed(
            section,
            "perclos_drowsy_threshold",
            0.35,
            _as_float,
            "detection",
            minimum=0.0,
            maximum=1.0,
        ),
        "mar_threshold": _typed(
            section, "mar_threshold", 0.60, _as_float, "detection", minimum=0.01, maximum=1.5
        ),
        "yawn_min_seconds": _typed(
            section, "yawn_min_seconds", 0.5, _as_float, "detection", minimum=0.1
        ),
        "head_down_seconds": _typed(
            section, "head_down_seconds", 1.5, _as_float, "detection", minimum=0.0
        ),
        "unknown_grace_seconds": _typed(
            section, "unknown_grace_seconds", 3.0, _as_float, "detection", minimum=0.0
        ),
        "recovery_seconds": _typed(
            section, "recovery_seconds", 4.0, _as_float, "detection", minimum=0.0
        ),
        "calibration": _calibration_config(_section(section, "calibration")),
    }

    if values["perclos_warning_threshold"] >= values["perclos_drowsy_threshold"]:
        raise ConfigError(
            "detection.perclos_warning_threshold debe ser menor que "
            "detection.perclos_drowsy_threshold"
        )

    env_model = env.get("DROWSINESS_MODEL_PATH")
    if env_model:
        values["model_path"] = _typed(
            {"model_path": env_model}, "model_path", DEFAULT_MODEL_PATH, _as_model_path, "env"
        )
    return DetectionConfig(**values)


def _head_pose_config(section: Mapping[str, Any]) -> HeadPoseConfig:
    _warn_unknown(section, {"enabled", "pitch_warning_deg", "yaw_warning_deg"}, "head_pose")
    return HeadPoseConfig(
        enabled=_typed(section, "enabled", True, _as_bool, "head_pose"),
        pitch_warning_deg=_typed(
            section, "pitch_warning_deg", 25.0, _as_float, "head_pose", minimum=1.0, maximum=90.0
        ),
        yaw_warning_deg=_typed(
            section, "yaw_warning_deg", 35.0, _as_float, "head_pose", minimum=1.0, maximum=90.0
        ),
    )


def _alert_config(section: Mapping[str, Any], env: Mapping[str, str]) -> AlertConfig:
    _warn_unknown(section, {"enabled", "sound_enabled", "cooldown_seconds"}, "alerts")
    values: dict[str, Any] = {
        "enabled": _typed(section, "enabled", True, _as_bool, "alerts"),
        "sound_enabled": _typed(section, "sound_enabled", True, _as_bool, "alerts"),
        "cooldown_seconds": _typed(
            section, "cooldown_seconds", 3.0, _as_float, "alerts", minimum=0.0
        ),
    }

    env_sound = env.get("DROWSINESS_SOUND_ENABLED")
    if env_sound is not None:
        try:
            values["sound_enabled"] = _as_bool(env_sound)
        except TypeError:
            raise ConfigError(f"DROWSINESS_SOUND_ENABLED inválido: {env_sound!r}") from None
    return AlertConfig(**values)


def _session_config(section: Mapping[str, Any], env: Mapping[str, str]) -> SessionConfig:
    _warn_unknown(section, {"log_events", "output_dir"}, "session")
    values: dict[str, Any] = {
        "log_events": _typed(section, "log_events", True, _as_bool, "session"),
        "output_dir": _typed(section, "output_dir", Path("sessions"), _as_path, "session"),
    }

    env_log = env.get("DROWSINESS_LOG_EVENTS")
    if env_log is not None:
        try:
            values["log_events"] = _as_bool(env_log)
        except TypeError:
            raise ConfigError(f"DROWSINESS_LOG_EVENTS inválido: {env_log!r}") from None
    return SessionConfig(**values)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _resolve_config_path(path: str | Path | None, env: Mapping[str, str]) -> Path | None:
    if path is not None:
        return Path(path).expanduser()
    if env_config := env.get("DROWSINESS_CONFIG"):
        return Path(env_config).expanduser()
    cwd_config = Path("config/settings.yaml")
    if cwd_config.exists():
        return cwd_config
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    return None


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as exc:
        raise ConfigError(f"no se pudo leer la configuración {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido en {path}: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} debe contener un mapa en la raíz")
    return data


def load_settings(
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load, merge and validate settings.

    Args:
        path: Explicit configuration file. When omitted, ``DROWSINESS_CONFIG``
            is used if set, then ``./config/settings.yaml``, then the bundled
            default file.
        env: Environment mapping, defaults to ``os.environ``. Useful in tests.

    Raises:
        ConfigError: If the file is missing, malformed, or contains invalid values.
    """
    environment = dict(os.environ if env is None else env)
    config_path = _resolve_config_path(path, environment)

    data: Mapping[str, Any] = {}
    if config_path is not None:
        if not config_path.is_file():
            raise ConfigError(f"no existe el archivo de configuración: {config_path}")
        data = _read_yaml(config_path)

    known_sections = {"camera", "detection", "head_pose", "alerts", "session"}
    _warn_unknown(data, known_sections, "raíz")

    settings = Settings(
        camera=_camera_config(_section(data, "camera"), environment),
        detection=_detection_config(_section(data, "detection"), environment),
        head_pose=_head_pose_config(_section(data, "head_pose")),
        alerts=_alert_config(_section(data, "alerts"), environment),
        session=_session_config(_section(data, "session"), environment),
        source_path=config_path,
    )
    return settings
