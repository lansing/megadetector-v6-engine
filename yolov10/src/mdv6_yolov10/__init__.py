"""YOLOv10 export support for MegaDetector v6.

This package is licensed under the GNU Affero General Public License v3.0
(see ``LICENSE`` in this directory). It is deliberately separate from the
Apache-2.0 ``mdv6`` package: it depends on the shared ``mdv6`` registry and
error types, and the shared package never imports it except through the lazy
dispatch in ``mdv6.models.yolov10``.

Scope: FP32 static export of the AGPL-3.0 ``MDV6-yolov10-c`` checkpoint at
320, 448 and 640. No FP16, INT8, TensorRT or YOLOv9-compatible head support.
"""

from __future__ import annotations

from mdv6_yolov10.exporter import (
    DEFAULT_MAX_DET,
    DEFAULT_OPSET,
    SUPPORTED_SIDES,
    export_yolov10_c,
    yolov10_artifact_name,
)
from mdv6_yolov10.preprocess import InputPreprocessingWrapper
from mdv6_yolov10.validate import validate_yolov10_graph

__all__ = [
    "DEFAULT_MAX_DET",
    "DEFAULT_OPSET",
    "SUPPORTED_SIDES",
    "InputPreprocessingWrapper",
    "export_yolov10_c",
    "validate_yolov10_graph",
    "yolov10_artifact_name",
]
