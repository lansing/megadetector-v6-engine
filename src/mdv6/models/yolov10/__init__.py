"""YOLOv10 export dispatch for the ``mdv6`` CLI.

The implementation lives in the separately licensed ``mdv6_yolov10`` package
(AGPL-3.0); this module only forwards, so importing ``mdv6`` never pulls in
Ultralytics or Torch. See ``docs/yolov10.md`` for the preset and licensing.
"""

from __future__ import annotations

from pathlib import Path

FAMILY = "yolov10"


def export_yolov10_c(
    checkpoint: Path,
    output: Path,
    *,
    side: int,
    opset: int = 18,
    simplify: bool = True,
    max_det: int = 300,
) -> Path:
    """Export ``MDV6-yolov10-c`` at ``side`` to a FP32 ONNX file.

    Delegates to :func:`mdv6_yolov10.exporter.export_yolov10_c`; the import
    is lazy so the Apache-2.0 package stays usable without the AGPL extra.
    """
    from mdv6_yolov10.exporter import export_yolov10_c as _export

    return _export(
        checkpoint,
        output,
        side=side,
        opset=opset,
        simplify=simplify,
        max_det=max_det,
    )
