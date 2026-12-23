#!/usr/bin/env python3
"""Evaluate a merged detection ONNX graph (fp32/int8/fp16) on labelled images.

Diagnostic for the accuracy gate: the production plan requires the open-scale int8 engine
to score within 0.01 AP50 of the reference 0.8149 and to hit at least 51 of 57 animal
ground-truth boxes on the 65-image CCT subset. ONNX Runtime int8 kernels are not
bit-identical to TensorRT int8 kernels, so this measures "the graph's accuracy", which is
the right signal to validate a *calibration set*; the engine comparison happens after the
TensorRT build.

Metric is the same COCO-style 101-point AP50 / max-recall the prototype used, ported so
numbers are directly comparable. Predictions are boxes in the merged graph's 640-pixel
input space scaled to original pixels (RT-DETR stretches, no letterbox).

    uv run python scripts/eval_accuracy.py \
        --onnx artifacts/rtdetr-c_h_c_int8_det.onnx \
        --images-list /tmp/val65.txt \
        --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw/cct/labels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CLASS_NAMES = {0: "animal", 1: "person", 2: "vehicle"}
INPUT_SIZE = 640


def load_gt(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a YOLO label file into pixel xyxy boxes and classes."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    rows = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
        rows.append(
            (
                cls,
                (xc - w / 2) * width,
                (yc - h / 2) * height,
                (xc + w / 2) * width,
                (yc + h / 2) * height,
            )
        )
    if not rows:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    array = np.array(rows, dtype=np.float32)
    return array[:, 1:], array[:, 0].astype(np.int32)


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU."""
    ax1, ay1, ax2, ay2 = boxes_a.T
    bx1, by1, bx2, by2 = boxes_b.T
    inter_w = np.maximum(
        0.0, np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(ax1[:, None], bx1[None, :])
    )
    inter_h = np.maximum(
        0.0, np.minimum(ay2[:, None], by2[None, :]) - np.maximum(ay1[:, None], by1[None, :])
    )
    inter = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_detections(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy confidence-ordered matching, same-class only."""
    n = len(pred_scores)
    tp = np.zeros(n, dtype=bool)
    fp = np.zeros(n, dtype=bool)
    if n == 0:
        return tp, fp
    order = np.argsort(-pred_scores)
    boxes, classes = pred_boxes[order], pred_cls[order]
    matched: set[int] = set()
    if len(gt_boxes) == 0:
        fp[:] = True
        return tp[np.argsort(order)], fp
    ious = box_iou(boxes, gt_boxes)
    for i in range(n):
        same = (gt_cls == classes[i]).nonzero()[0]
        if len(same) == 0:
            fp[i] = True
            continue
        row = ious[i, same]
        best = same[np.argmax(row)]
        if row.max() >= iou_threshold and best not in matched:
            tp[i] = True
            matched.add(best)
        else:
            fp[i] = True
    return tp[np.argsort(order)], fp


def average_precision_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style 101-point interpolated AP."""
    total = 0.0
    for threshold in np.linspace(0, 1, 101):
        candidates = precision[recall >= threshold]
        total += candidates.max() if len(candidates) else 0.0
    return total / 101.0


def per_class_ap_ar(
    predictions: list[dict[str, np.ndarray]],
    ground_truth: list[dict[str, np.ndarray]],
    class_id: int,
    iou_threshold: float,
) -> tuple[float, float, int]:
    """AP, max recall and GT count for one class at one IoU threshold."""
    tp_all, fp_all, score_all = [], [], []
    n_gt = 0
    for preds, gts in zip(predictions, ground_truth, strict=True):
        p_mask = preds["cls"] == class_id
        g_mask = gts["cls"] == class_id
        n_gt += int(g_mask.sum())
        if not p_mask.any():
            continue
        tp, fp = match_detections(
            preds["boxes"][p_mask],
            preds["scores"][p_mask],
            preds["cls"][p_mask],
            gts["boxes"][g_mask],
            gts["cls"][g_mask],
            iou_threshold,
        )
        tp_all.append(tp)
        fp_all.append(fp)
        score_all.append(preds["scores"][p_mask])
    if n_gt == 0 or not score_all:
        return 0.0, 0.0, n_gt
    scores = np.concatenate(score_all)
    tps = np.concatenate(tp_all)
    fps = np.concatenate(fp_all)
    order = np.argsort(-scores)
    cum_tp = np.cumsum(tps[order]).astype(np.float64)
    cum_fp = np.cumsum(fps[order]).astype(np.float64)
    recall = cum_tp / max(n_gt, 1)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    return average_precision_101(recall, precision), float(recall[-1]), n_gt


def animal_hits(
    prediction: dict[str, np.ndarray], gt: dict[str, np.ndarray], threshold: float
) -> int:
    """Number of animal predictions at or above ``threshold`` matching a GT animal at IoU 0.5."""
    mask = (prediction["cls"] == 0) & (prediction["scores"] >= threshold)
    g_mask = gt["cls"] == 0
    boxes, gts = prediction["boxes"][mask], gt["boxes"][g_mask]
    if len(boxes) == 0 or len(gts) == 0:
        return 0
    ious = box_iou(boxes, gts)
    matched: set[int] = set()
    for row in ious:
        best = int(np.argmax(row))
        if row[best] >= 0.5 and best not in matched:
            matched.add(best)
    return len(matched)


def require_det_output(session: object) -> None:
    """Require exactly one float32 ``[1, 300, 6]`` det output.

    The scoring code below assumes det rows (x1, y1, x2, y2, score, class).
    v9 graphs emit ``[1, 7, 300]`` and raw graphs emit two outputs; scoring
    either as det rows silently produces meaningless AP. Fail before inference.
    """
    outputs = session.get_outputs()  # type: ignore[attr-defined]
    if len(outputs) != 1:
        raise SystemExit(
            f"expected exactly one det output, got {len(outputs)}: "
            f"{[(o.name, o.shape) for o in outputs]}; format the graph with "
            "'mdv6 format --format det' first"
        )
    output = outputs[0]
    if list(output.shape) != [1, 300, 6] or output.type != "tensor(float)":
        raise SystemExit(
            f"expected det output float32 [1, 300, 6], got {output.type} {output.shape}; "
            "format the graph with 'mdv6 format --format det' first"
        )


def predict(session: object, path: Path, conf: float) -> dict[str, np.ndarray]:
    """Run the graph on one image and return detections in original pixels."""
    from PIL import Image

    from mdv6.parity import adapt_input, preprocess_image

    require_det_output(session)
    with Image.open(path) as image:
        width, height = image.size
    pixels = preprocess_image(path, INPUT_SIZE)
    graph_input = session.get_inputs()[0]  # type: ignore[attr-defined]
    det = session.run(None, {graph_input.name: adapt_input(pixels, graph_input)})[0][0]  # type: ignore[attr-defined]
    keep = det[:, 4] >= conf
    det = det[keep]
    boxes = det[:, :4].copy()
    boxes[:, [0, 2]] *= width / INPUT_SIZE
    boxes[:, [1, 3]] *= height / INPUT_SIZE
    return {"boxes": boxes, "scores": det[:, 4], "cls": det[:, 5].astype(np.int32)}


def main() -> int:
    """Run the evaluation and print the accuracy table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--images-list", required=True, type=Path, help="one image path per line")
    parser.add_argument("--labels-dir", required=True, type=Path, help="YOLO .txt labels")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--hits-conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    import onnxruntime as ort

    images = [
        Path(line.strip()) for line in args.images_list.read_text().splitlines() if line.strip()
    ]
    if not images:
        raise SystemExit(f"no images listed in {args.images_list}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )

    predictions, ground_truth = [], []
    hits = 0
    gt_animals = 0
    for path in images:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
        label = args.labels_dir / (path.stem + ".txt")
        gt_boxes, gt_cls = load_gt(label, width, height)
        gt = {"boxes": gt_boxes, "cls": gt_cls}
        pred = predict(session, path, args.conf)
        predictions.append(pred)
        ground_truth.append(gt)
        hits += animal_hits(pred, gt, args.hits_conf)
        gt_animals += int((gt_cls == 0).sum())

    rows = {}
    for class_id, name in CLASS_NAMES.items():
        ap50, ar50, n_gt = per_class_ap_ar(predictions, ground_truth, class_id, 0.50)
        rows[name] = (ap50, ar50, n_gt)
    map50 = float(np.mean([row[0] for row in rows.values()]))

    print(f"graph: {args.onnx}")
    print(f"images: {len(images)}  conf: {args.conf}  threads: {args.threads}")
    print(f"{'class':<8}{'AP50':>9}{'AR50':>9}{'GT':>7}")
    for name, (ap50, ar50, n_gt) in rows.items():
        print(f"{name:<8}{ap50:>9.4f}{ar50:>9.4f}{n_gt:>7d}")
    print(f"{'mAP50':<8}{map50:>9.4f}")
    print(f"animal hits @{args.hits_conf}: {hits}/{gt_animals}")
    print(f"animal AP50: {rows['animal'][0]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
