"""Filesystem layout for caches and artifacts.

Two directories, both overridable by environment variable so CI and containers can
pin them:

* **cache** (``MDV6_CACHE_DIR``) — re-downloadable inputs: checkpoints, calibration
  images. Defaults to ``$XDG_CACHE_HOME/mdv6`` or ``~/.cache/mdv6``.
* **artifacts** (``MDV6_ARTIFACTS_DIR``) — generated outputs: ONNX graphs, engines,
  sidecars, scales. Defaults to ``./artifacts`` in the current working directory.

Nothing here reads or writes project-level configuration on purpose: resolution is a
pure function of the environment plus the working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR_ENV = "MDV6_CACHE_DIR"
ARTIFACTS_DIR_ENV = "MDV6_ARTIFACTS_DIR"
APP_NAME = "mdv6"


def cache_root() -> Path:
    """Return the root cache directory, honouring ``MDV6_CACHE_DIR``.

    The directory is *not* created here; callers create the subdirectory they need.
    """
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / APP_NAME


def checkpoints_dir(cache_dir: Path | None = None) -> Path:
    """Directory holding downloaded model checkpoints."""
    return (cache_dir or cache_root()) / "checkpoints"


def calib_dir(cache_dir: Path | None = None) -> Path:
    """Directory holding the calibration image cache."""
    return (cache_dir or cache_root()) / "calib"


def artifacts_root() -> Path:
    """Return the artifact root, honouring ``MDV6_ARTIFACTS_DIR``."""
    override = os.environ.get(ARTIFACTS_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.cwd() / "artifacts"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
