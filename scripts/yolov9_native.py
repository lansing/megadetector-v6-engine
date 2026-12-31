#!/usr/bin/env python3
"""Native YOLOv9-C ``[1, 7, N]`` decoding for the INT8 qualification experiment.

Plan: docs/private/yolov9-int8.md. Unlike the RT-DETR path (stretch resize in
``mdv6.parity``), native YOLOv9 uses the legacy YOLO letterbox route: aspect
preserved, integer pad offsets recorded, pad colour 114. Coordinates in the
raw output are pixel cxcywh in letterboxed input space plus three class
scores (animal, person, vehicle) with no objectness factor.

Decoding contract (frozen before INT8 comparison): best-of-three class score,
filter at ``conf`` (default 0.001), deterministic class-aware NMS at IoU 0.45,
cap 300 *after* NMS, then invert the letterbox and clip to the original frame.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PAD_VALUE = 114
CLASS_NAMES = {0: "animal", 1: "person", 2: "vehicle"}


def letterbox(path: Path, size: int) -> tuple[np.ndarray, float, int, int]:
    """Return (NCHW float32 0-1, gain, pad_left, pad_top) for ``path``.

    gain = min(size / w, size / h). The resized frame is centred with integer
    offsets (remainder goes to the right/bottom). Pad colour is 114/255.
    """
    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
    gain = min(size / width, size / height)
    new_w, new_h = max(1, round(width * gain)), max(1, round(height * gain))
    resized = np.asarray(rgb.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.float32)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.float32)
    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    pixels = np.ascontiguousarray((canvas / 255.0).transpose(2, 0, 1)[None, ...])
    return pixels, gain, pad_left, pad_top


def unletterbox(
    boxes: np.ndarray, width: int, height: int, gain: float, pad_left: int, pad_top: int
) -> np.ndarray:
    """Map xyxy boxes from letterboxed space back to original pixels, clipped."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4).copy()
    out = boxes.astype(np.float64).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_left) / gain
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_top) / gain
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
    return out.astype(np.float32)


def _iou_one(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box against many xyxy boxes."""
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_area = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union = area + other_area - inter
    return np.where(union > 0, inter / union, 0.0)


def class_aware_nms(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Greedy NMS, suppression only within the same class.

    Deterministic: candidates are visited in descending score order, ties
    broken by original index. Returns kept indices in visit order.
    """
    if len(scores) == 0:
        return np.zeros(0, dtype=int)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    kept: list[int] = []
    remaining = list(order)
    while remaining:
        head, remaining = remaining[0], remaining[1:]
        kept.append(head)
        remaining = [
            i
            for i in remaining
            if not (
                classes[i] == classes[head] and _iou_one(boxes[head], boxes[[i]])[0] > iou_threshold
            )
        ]
    return np.array(kept, dtype=int)


def decode_native(
    raw: np.ndarray, conf: float = 0.001, iou: float = 0.45, max_det: int = 300
) -> dict[str, np.ndarray]:
    """Decode one ``[1, 7, N]`` raw output into letterboxed-space detections.

    Returns dict with ``boxes`` (xyxy), ``scores``, ``cls``. Filtering and
    NMS follow the frozen contract in the module docstring.
    """
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 7:
        raise SystemExit(f"expected native output [1, 7, N], got {raw.shape}")
    preds = raw[0].T  # [N, 7]: cx, cy, w, h, c0, c1, c2
    if len(preds) == 0:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros(0, dtype=np.float32),
            "cls": np.zeros(0, dtype=np.int32),
        }
    scores = preds[:, 4:].max(axis=1)
    classes = preds[:, 4:].argmax(axis=1).astype(np.int32)
    keep = scores >= conf
    preds, scores, classes = preds[keep], scores[keep], classes[keep]
    if len(preds) == 0:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros(0, dtype=np.float32),
            "cls": np.zeros(0, dtype=np.int32),
        }
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    kept = class_aware_nms(boxes, scores, classes, iou)
    # Cap after NMS, highest scores first (kept is already in score order).
    kept = kept[:max_det]
    return {"boxes": boxes[kept], "scores": scores[kept], "cls": classes[kept]}


def require_native_output(session: object) -> None:
    """Require exactly one float32 ``[1, 7, N]`` native output."""
    outputs = session.get_outputs()  # type: ignore[attr-defined]
    if len(outputs) != 1:
        raise SystemExit(
            f"expected exactly one native output, got {len(outputs)}: "
            f"{[(o.name, o.shape) for o in outputs]}"
        )
    output = outputs[0]
    shape = list(output.shape)
    if len(shape) != 3 or shape[0] != 1 or shape[1] != 7 or output.type != "tensor(float)":
        raise SystemExit(f"expected native output float32 [1, 7, N], got {output.type} {shape}")


def predict_native(
    session: object, path: Path, size: int = 640, conf: float = 0.001, iou: float = 0.45
) -> dict[str, np.ndarray]:
    """Run a native-v9 graph on one image; detections in original pixels."""
    from PIL import Image

    require_native_output(session)
    with Image.open(path) as image:
        width, height = image.size
    pixels, gain, pad_left, pad_top = letterbox(path, size)
    graph_input = session.get_inputs()[0]  # type: ignore[attr-defined]
    shape = list(graph_input.shape)
    if shape[1] == 3 and shape[3] != 3:
        feed = pixels
    elif shape[3] == 3 and shape[1] != 3:  # NHWC preset: transpose
        feed = np.ascontiguousarray(pixels.transpose(0, 2, 3, 1))
        if "uint8" in str(graph_input.type):
            feed = np.rint(feed * 255.0).astype(np.uint8)
    else:
        raise SystemExit(f"unsupported native input shape {shape}")
    raw = session.run(None, {graph_input.name: feed})[0]  # type: ignore[attr-defined]
    decoded = decode_native(raw, conf=conf, iou=iou)
    decoded["boxes"] = unletterbox(decoded["boxes"], width, height, gain, pad_left, pad_top)
    return decoded
