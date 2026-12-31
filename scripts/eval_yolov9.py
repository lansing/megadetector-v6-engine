#!/usr/bin/env python3
"""Evaluate a native YOLOv9-C ONNX graph (``[1, 7, N]``) on labelled images.

FP32 baseline for the selective-INT8 qualification (docs/private/yolov9-int8.md):
the same FP32 graph, letterbox preprocessing, decode and scoring that every
INT8 candidate is compared against. Scoring reuses ``scripts/eval_accuracy.py``
(GT loading, confidence-ordered matching, 101-point AP, animal hits); only the
decode path is native (see ``scripts/yolov9_native.py``). Unlike
``eval_accuracy.py`` this reports AP50:95 as well as AP50, plus empty-frame
false positives at 0.25, per the plan's decision gates.

    uv run python scripts/eval_yolov9.py \
        --onnx ~/Code/pytorch-wildlife-onnx/checkpoints/MDV6-yolov9-c.onnx \
        --images-list artifacts/yolov9-int8/splits/val.txt \
        --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_accuracy import CLASS_NAMES, animal_hits, load_gt, per_class_ap_ar
from yolov9_native import CLASS_NAMES as _NATIVE_CLASS_NAMES
from yolov9_native import predict_native

assert CLASS_NAMES == _NATIVE_CLASS_NAMES

IOT_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def main() -> int:
    """Score an ONNX graph against the frozen validation split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--images-list", required=True, type=Path)
    parser.add_argument(
        "--labels-dir",
        required=True,
        type=Path,
        help="root containing <source>/labels/<stem>.txt, or a labels dir",
    )
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--hits-conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    import onnxruntime as ort
    from PIL import Image

    images = [
        Path(line.strip()) for line in args.images_list.read_text().splitlines() if line.strip()
    ]
    if not images:
        raise SystemExit(f"no images listed in {args.images_list}")

    def label_for(path: Path) -> Path:
        # Manifest lists point into _raw/<source>/images/; labels sit beside them.
        if (path.parent.parent / "labels" / (path.stem + ".txt")).exists():
            return path.parent.parent / "labels" / (path.stem + ".txt")
        return args.labels_dir / (path.stem + ".txt")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )

    predictions, ground_truth = [], []
    hits = gt_animals = empty_fp = n_empty = 0
    for path in images:
        with Image.open(path) as image:
            width, height = image.size
        gt_boxes, gt_cls = load_gt(label_for(path), width, height)
        gt = {"boxes": gt_boxes, "cls": gt_cls}
        pred = predict_native(session, path, size=args.size, conf=args.conf, iou=args.iou)
        predictions.append(pred)
        ground_truth.append(gt)
        hits += animal_hits(pred, gt, args.hits_conf)
        gt_animals += int((gt_cls == 0).sum())
        if len(gt_boxes) == 0:
            n_empty += 1
            if (pred["scores"] >= args.hits_conf).any():
                empty_fp += 1

    report: dict = {
        "graph": str(args.onnx),
        "images": len(images),
        "size": args.size,
        "conf": args.conf,
        "iou": args.iou,
        "hits_conf": args.hits_conf,
        "classes": {},
        "animal_hits": hits,
        "gt_animals": gt_animals,
        "empty_images": n_empty,
        "empty_frame_false_positives": empty_fp,
    }
    per_class_50, per_class_5095 = {}, {}
    for class_id, name in CLASS_NAMES.items():
        ap50, ar50, n_gt = per_class_ap_ar(predictions, ground_truth, class_id, 0.50)
        aps = [per_class_ap_ar(predictions, ground_truth, class_id, t)[0] for t in IOT_THRESHOLDS]
        per_class_50[name] = ap50
        per_class_5095[name] = float(np.mean(aps))
        report["classes"][name] = {
            "AP50": ap50,
            "AR50": ar50,
            "AP50:95": per_class_5095[name],
            "GT": n_gt,
        }
    report["macro_AP50"] = float(np.mean(list(per_class_50.values())))
    report["macro_AP50:95"] = float(np.mean(list(per_class_5095.values())))
    report["animal_AP50"] = per_class_50["animal"]

    print(f"graph: {args.onnx}")
    print(f"images: {len(images)}  size: {args.size}  conf: {args.conf}  iou: {args.iou}")
    print(f"{'class':<8}{'AP50':>9}{'AP50:95':>10}{'AR50':>9}{'GT':>7}")
    for name, row in report["classes"].items():
        print(
            f"{name:<8}{row['AP50']:>9.4f}{row['AP50:95']:>10.4f}{row['AR50']:>9.4f}{row['GT']:>7d}"
        )
    print(f"{'macro':<8}{report['macro_AP50']:>9.4f}{report['macro_AP50:95']:>10.4f}")
    print(f"animal hits @{args.hits_conf}: {hits}/{gt_animals}")
    print(f"empty frames with a detection @{args.hits_conf}: {empty_fp}/{n_empty}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"report: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
