#!/usr/bin/env python3
"""Evaluate a TensorRT engine on labelled images, with optional ONNX parity.

The engine is run inside the pinned TensorRT container (``scripts/trt_infer.py``); the
metric is computed on the host with the same code as ``scripts/eval_accuracy.py`` so
engine and ONNX numbers are directly comparable. This closes the accuracy gate that
stage 3 measured on ORT: same 65-image CCT subset, same AP50, same unique-hit rule.

    uv run python scripts/eval_engine_accuracy.py \
        --engine artifacts/rtdetr-c_h_c_int8.trt \
        --images-list /tmp/val65.txt \
        --labels-dir ~/Code/pytorch-wildlife-onnx/data/md_ft/_raw/cct/labels

Pass ``--onnx`` to also run the ONNX graph with ONNX Runtime and report output parity
(max absolute difference, detections agreeing within tolerance).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_accuracy import (
    CLASS_NAMES,
    animal_hits,
    load_gt,
    per_class_ap_ar,
)

IMAGE = "nvcr.io/nvidia/tensorrt:26.01-py3"
INPUT_SIZE = 640


def _mounts(read_only: list[Path], read_write: list[Path]) -> list[str]:
    """Mount inputs read-only and outputs read-write, at their absolute paths."""
    mounts: list[str] = []
    writers = {path.parent for path in read_write}
    for parent in sorted({path.parent for path in read_only} - writers):
        mounts += ["-v", f"{parent}:{parent}:ro"]
    for parent in sorted(writers):
        mounts += ["-v", f"{parent}:{parent}"]
    return mounts


def run_engine(
    engine: Path, images: list[Path], out: Path, *, device: int | None = None
) -> np.ndarray:
    """Run the engine in the pinned container and return ``[N,300,6]`` detections."""
    engine = engine.resolve()
    out = out.resolve()
    list_file = out.with_suffix(".list.txt")
    list_file.write_text("\n".join(str(path) for path in images) + "\n", encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "trt_infer.py"
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all" if device is None else f"device={device}",
        *_mounts([*images, engine], [out, list_file]),
        "-v",
        f"{script}:/trt_infer.py:ro",
        "--entrypoint",
        "python3",
        IMAGE,
        "/trt_infer.py",
        "--engine",
        str(engine),
        "--list",
        str(list_file),
        "--out",
        str(out),
    ]
    completed = subprocess.run(command, text=True, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"engine inference failed (exit {completed.returncode})")
    with np.load(out) as data:
        return np.asarray(data["det"], dtype=np.float32)


def require_det_output(session: object) -> None:
    """Require exactly one float32 ``[1, 300, 6]`` det output (see eval_accuracy)."""
    outputs = session.get_outputs()  # type: ignore[attr-defined]
    if len(outputs) != 1:
        raise SystemExit(
            f"expected exactly one det output, got {len(outputs)}: "
            f"{[(o.name, o.shape) for o in outputs]}; use a det-formatted graph"
        )
    output = outputs[0]
    if list(output.shape) != [1, 300, 6] or output.type != "tensor(float)":
        raise SystemExit(
            f"expected det output float32 [1, 300, 6], got {output.type} {output.shape}; "
            "use a det-formatted graph"
        )


def run_onnx(onnx_path: Path, images: list[Path], threads: int = 16) -> np.ndarray:
    """Run the comparison ONNX graph with ONNX Runtime on the host."""
    import onnxruntime as ort

    from mdv6.parity import adapt_input, preprocess_image

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    require_det_output(session)
    graph_input = session.get_inputs()[0]
    rows = []
    for path in images:
        pixels = preprocess_image(path)
        det = session.run(None, {graph_input.name: adapt_input(pixels, graph_input)})[0][0]
        rows.append(det)
    return np.stack(rows)


def predictions_from_det(det: np.ndarray, path: Path, conf: float) -> dict[str, np.ndarray]:
    """Convert one ``[300,6]`` det row set to original-pixel boxes."""
    if det.ndim != 2 or det.shape[1] != 6:
        raise SystemExit(
            f"expected det rows of shape [N, 6], got {det.shape}; "
            "use a det-formatted graph (v9 [1,7,300] is not decoded here)"
        )
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
    keep = det[:, 4] >= conf
    det = det[keep]
    boxes = det[:, :4].copy()
    boxes[:, [0, 2]] *= width / INPUT_SIZE
    boxes[:, [1, 3]] *= height / INPUT_SIZE
    return {"boxes": boxes, "scores": det[:, 4], "cls": det[:, 5].astype(np.int32)}


def main() -> int:
    """Run the engine evaluation and print the accuracy table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--onnx", type=Path, default=None, help="optional parity graph")
    parser.add_argument("--images-list", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--hits-conf", type=float, default=0.25)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--keep", type=Path, default=None, help="keep the detections npz")
    args = parser.parse_args()

    images = [
        Path(line.strip()).resolve()
        for line in args.images_list.read_text().splitlines()
        if line.strip()
    ]
    if not images:
        raise SystemExit(f"no images listed in {args.images_list}")

    out = args.keep or Path("/tmp/mdv6_engine_dets.npz")
    dets = run_engine(args.engine, images, out, device=args.device)
    if len(dets) != len(images):
        raise SystemExit(f"engine returned {len(dets)} results for {len(images)} images")

    predictions, ground_truth = [], []
    hits = 0
    gt_animals = 0
    for det, path in zip(dets, images, strict=True):
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
        gt_boxes, gt_cls = load_gt(args.labels_dir / f"{path.stem}.txt", width, height)
        gt = {"boxes": gt_boxes, "cls": gt_cls}
        pred = predictions_from_det(det, path, args.conf)
        predictions.append(pred)
        ground_truth.append(gt)
        hits += animal_hits(pred, gt, args.hits_conf)
        gt_animals += int((gt_cls == 0).sum())

    rows = {}
    for class_id, name in CLASS_NAMES.items():
        ap50, ar50, n_gt = per_class_ap_ar(predictions, ground_truth, class_id, 0.50)
        rows[name] = (ap50, ar50, n_gt)
    map50 = float(np.mean([row[0] for row in rows.values()]))

    print(f"engine: {args.engine}")
    print(f"images: {len(images)}  conf: {args.conf}")
    print(f"{'class':<8}{'AP50':>9}{'AR50':>9}{'GT':>7}")
    for name, (ap50, ar50, n_gt) in rows.items():
        print(f"{name:<8}{ap50:>9.4f}{ar50:>9.4f}{n_gt:>7d}")
    print(f"{'mAP50':<8}{map50:>9.4f}")
    print(f"animal hits @{args.hits_conf}: {hits}/{gt_animals}")
    print(f"animal AP50: {rows['animal'][0]:.4f}")

    if args.onnx is not None:
        print("\nparity vs ONNX Runtime:")
        reference = run_onnx(args.onnx, images)
        difference = np.abs(dets - reference)
        print(f"  det tensor max abs diff: {difference.max():.3e}")
        print(f"  det tensor mean abs diff: {difference.mean():.3e}")
        mismatched = 0
        for engine_det, onnx_det in zip(dets, reference, strict=True):
            keep_e = engine_det[:, 4] >= args.conf
            keep_o = onnx_det[:, 4] >= args.conf
            if not np.array_equal(keep_e, keep_o) or not np.allclose(
                engine_det[keep_e, :4], onnx_det[keep_o, :4], atol=1e-2, rtol=0
            ):
                mismatched += 1
        print(f"  images with a detection mismatch (0.01 px, conf {args.conf}): {mismatched}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
