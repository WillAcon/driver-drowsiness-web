"""Locations of files shipped with the project."""

from __future__ import annotations

from pathlib import Path


def _find_project_root() -> Path:
    """Find the repository root for editable installs or a checkout.

    Installed wheels live under ``site-packages`` and have no marker file, so we
    fall back to the current working directory when it looks like the project
    (this is how the Docker image runs tests), and finally to the package's
    grandparent.
    """
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "config").is_dir():
            return parent

    cwd = Path.cwd()
    if (cwd / "config").is_dir() and (cwd / "pyproject.toml").is_file():
        return cwd

    return current.parents[2]


#: Repository / project root.
PROJECT_ROOT = _find_project_root()

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
