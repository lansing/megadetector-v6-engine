#!/usr/bin/env python3
"""Score a native YOLOv9-C TensorRT engine on validation via the container.

Runs scripts/trt_yolov9.py --mode infer in the pinned TensorRT image, then
decodes the raw ``[1, 7, 8400]`` outputs on the host with the same
yolov9_native decode + eval_accuracy scorer as the ORT baseline, so engine
and ONNX numbers are directly comparable.

    uv run python scripts/eval_engine_yolov9.py \
        --engine artifacts/yolov9-int8/trt/yolov9-c_int8-m3-8.trt \
        --images-list artifacts/yolov9-int8/splits/val.txt \
        --out-json artifacts/yolov9-int8/trt/val640_int8-m3-8_engine.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_accuracy import CLASS_NAMES, animal_hits, load_gt, per_class_ap_ar
from yolov9_native import decode_native, unletterbox

IMAGE = "nvcr.io/nvidia/tensorrt:26.01-py3"
DATA_ROOT = Path.home() / "Code" / "pytorch-wildlife-onnx" / "data" / "md_ft" / "_raw"


def run_engine(engine: Path, images: list[Path], out: Path) -> np.ndarray:
    """Dump raw engine outputs for ``images`` to an npz inside the container."""
    script = Path(__file__).resolve().parent / "trt_yolov9.py"
    container_list = out.parent / "container_list.txt"
    container_list.write_text(
        "".join("/data/" + str(p.relative_to(DATA_ROOT)) + "\n" for p in images)
    )
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "-v",
        f"{DATA_ROOT}:/data:ro",
        "-v",
        f"{engine.parent.resolve()}:/engine:ro",
        "-v",
        f"{out.parent.resolve()}:/out",
        "-v",
        f"{script}:/trt_yolov9.py:ro",
        "--entrypoint",
        "python3",
        IMAGE,
        "/trt_yolov9.py",
        "--engine",
        f"/engine/{engine.name}",
        "--mode",
        "infer",
        "--list",
        f"/out/{container_list.name}",
        "--out",
        f"/out/{out.name}",
    ]
    completed = subprocess.run(command, text=True, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"engine inference failed (exit {completed.returncode})")
    with np.load(out) as data:
        return np.asarray(data["raw"], dtype=np.float32)


def main() -> int:
    """Score a TensorRT engine against the frozen validation split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--images-list", required=True, type=Path)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--hits-conf", type=float, default=0.25)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    from PIL import Image

    images = [
        Path(line.strip()) for line in args.images_list.read_text().splitlines() if line.strip()
    ]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = run_engine(args.engine, images, args.out_json.with_suffix(".npz"))

    predictions, ground_truth = [], []
    hits = gt_animals = empty_fp = n_empty = 0
    for path, row in zip(images, raw, strict=True):
        with Image.open(path) as image:
            width, height = image.size
        label = path.parent.parent / "labels" / (path.stem + ".txt")
        gt_boxes, gt_cls = load_gt(label, width, height)
        gain = min(args.size / width, args.size / height)
        new_w, new_h = max(1, round(width * gain)), max(1, round(height * gain))
        decoded = decode_native(row[None, ...], conf=args.conf, iou=args.iou)
        decoded["boxes"] = unletterbox(
            decoded["boxes"],
            width,
            height,
            gain,
            (args.size - new_w) // 2,
            (args.size - new_h) // 2,
        )
        predictions.append(decoded)
        ground_truth.append({"boxes": gt_boxes, "cls": gt_cls})
        hits += animal_hits(decoded, {"boxes": gt_boxes, "cls": gt_cls}, args.hits_conf)
        gt_animals += int((gt_cls == 0).sum())
        if len(gt_boxes) == 0:
            n_empty += 1
            if (decoded["scores"] >= args.hits_conf).any():
                empty_fp += 1

    report: dict = {
        "engine": str(args.engine),
        "images": len(images),
        "size": args.size,
        "conf": args.conf,
        "iou": args.iou,
        "classes": {},
        "animal_hits": hits,
        "gt_animals": gt_animals,
        "empty_images": n_empty,
        "empty_frame_false_positives": empty_fp,
    }
    per50, per5095 = {}, {}
    for class_id, name in CLASS_NAMES.items():
        ap50, ar50, n_gt = per_class_ap_ar(predictions, ground_truth, class_id, 0.50)
        ap5095 = float(
            np.mean(
                [
                    per_class_ap_ar(predictions, ground_truth, class_id, t)[0]
                    for t in [round(0.50 + 0.05 * i, 2) for i in range(10)]
                ]
            )
        )
        per50[name], per5095[name] = ap50, ap5095
        report["classes"][name] = {"AP50": ap50, "AP50:95": ap5095, "AR50": ar50, "GT": n_gt}
    report["macro_AP50"] = float(np.mean(list(per50.values())))
    report["macro_AP50:95"] = float(np.mean(list(per5095.values())))
    report["animal_AP50"] = per50["animal"]
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"engine: {args.engine}")
    for name, row in report["classes"].items():
        print(
            f"{name:<8} AP50 {row['AP50']:.4f}  AP50:95 {row['AP50:95']:.4f} "
            f"AR50 {row['AR50']:.4f}  GT {row['GT']}"
        )
    print(f"macro AP50 {report['macro_AP50']:.4f}  AP50:95 {report['macro_AP50:95']:.4f}")
    print(f"animal hits @{args.hits_conf}: {hits}/{gt_animals}; empty FP: {empty_fp}/{n_empty}")
    print(f"report: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
