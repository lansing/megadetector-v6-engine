"""Placeholder for MegaDetector v6 YOLOv10 exports.

Not implemented in v1. The blockers are specific, not a scheduling note:

* **ONNX-only inputs.** MegaDetector v6 YOLOv10 is distributed as an exported
  artifact/checkpoint; this repository has no PyTorch source graph for it.
* **No SHA256 pin.** The registry records the published MD5 only, so fetch is blocked
  rather than shipping an unverified download.
* **Different output contract.** The legacy export code describes YOLOv10 detector
  output as ``[B, N, 6]`` and a YOLOv9-compatible variant as ``[B, 7, N]``; N is
  model/head dependent. RT-DETR's raw outputs and H_c tensor selection do not apply.
* **Different quantization design.** No YOLOv10 scheme, scale set or calibration
  validation exists here.

See ``docs/models.md`` for the intended contract per family.
"""

from __future__ import annotations

from typing import NoReturn

FAMILY = "yolov10"
BLOCKED_BY = (
    "YOLOv10 is not supported in v1: no PyTorch source graph, MD5-only pin, and "
    "YOLOv10/v9-compatible output contracts that are not characterised here"
)


def build(*args: object, **kwargs: object) -> NoReturn:
    """Refuse to build a YOLOv10 model.

    Raises:
        NotImplementedError: Always; names the missing inputs and output contract.
    """
    raise NotImplementedError(BLOCKED_BY)
