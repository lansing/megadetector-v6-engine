"""YOLOv10 export dispatch for the ``mdv6`` CLI.

The implementation lives in the separately licensed ``mdv6_yolov10``
distribution (AGPL-3.0, in ``yolov10/``); this module only forwards, so
importing ``mdv6`` never pulls in Ultralytics or Torch. See
``docs/yolov10.md`` for the preset and licensing.
"""

from __future__ import annotations

from pathlib import Path

from mdv6.errors import UsageError

FAMILY = "yolov10"


def export_yolov10_c(
    checkpoint: Path,
    output: Path,
    *,
    side: int,
    expected_sha256: str,
    expected_size: int,
    opset: int = 18,
    simplify: bool = True,
    max_det: int = 300,
    input_mode: str = "uint8-nhwc",
) -> Path:
    """Export ``MDV6-yolov10-c`` at ``side`` to a FP32 ONNX file.

    Delegates to :func:`mdv6_yolov10.exporter.export_yolov10_c`. The
    checkpoint existence check runs before the lazy import so a missing
    checkpoint reports the same error whether or not the AGPL distribution
    is installed; a missing distribution surfaces as ``ModuleNotFoundError``
    for the CLI to turn into a usage error.
    """
    if not checkpoint.is_file():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model yolov10-c' first"
        )
    from mdv6_yolov10.exporter import export_yolov10_c as _export

    result: Path = _export(
        checkpoint,
        output,
        side=side,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
        opset=opset,
        simplify=simplify,
        max_det=max_det,
        input_mode=input_mode,
    )
    return result
