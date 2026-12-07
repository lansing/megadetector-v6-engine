"""RT-DETR model definition (MegaDetector v6 Apache weights).

Public entry points are :func:`mdv6.models.rtdetr.build.build_deployed_model` and the
:func:`mdv6.models.rtdetr.build.load_config` / :func:`build_model` pair used by tests.
"""

from __future__ import annotations

from mdv6.models.rtdetr.build import (
    RTDETR,
    build_deployed_model,
    build_model,
    config_path,
    load_checkpoint,
    load_config,
)

__all__ = [
    "RTDETR",
    "build_deployed_model",
    "build_model",
    "config_path",
    "load_checkpoint",
    "load_config",
]
