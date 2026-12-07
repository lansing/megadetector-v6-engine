"""Placeholder for MegaDetector v6 YOLOv9 exports.

Not implemented in v1. The blockers are specific, not a scheduling note:

* **ONNX-only inputs.** MegaDetector v6 YOLOv9 is distributed as an exported
  artifact/checkpoint; this repository has no PyTorch source graph for it, so there is
  nothing to rewrite and no reference contract to assert.
* **No SHA256 pin.** The registry records the published MD5 only. Downloading under a
  weak pin would violate the fetch contract, so fetch is deliberately blocked.
* **Different output contract.** YOLOv9-style output is a ``[B, 7, N]`` layout
  (``xc, yc, w, h, c0, c1, c2``), not RT-DETR's raw ``pred_logits``/``pred_boxes``.
  N is model/head dependent. The H_c selection rules and the det/v9 converters are
  anchored to RT-DETR tensor names and cannot be applied blind.
* **Different quantization design.** H_c targets RT-DETR Conv/Add/MaxPool paths; no
  equivalent scheme or calibration story has been validated for this family.

See ``docs/models.md`` for the intended contract per family.
"""

from __future__ import annotations

from typing import NoReturn

FAMILY = "yolov9"
BLOCKED_BY = (
    "YOLOv9 is not supported in v1: no PyTorch source graph, MD5-only pin, and a "
    "YOLOv9 [B, 7, N] output contract that is not characterised here"
)


def build(*args: object, **kwargs: object) -> NoReturn:
    """Refuse to build a YOLOv9 model.

    Raises:
        NotImplementedError: Always; names the missing inputs and output contract.
    """
    raise NotImplementedError(BLOCKED_BY)
