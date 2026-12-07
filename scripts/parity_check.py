#!/usr/bin/env python3
"""Standalone PyTorch vs ONNX parity check for the RT-DETR rewrite.

Not part of the pipeline. Run it after touching the model definition or the export
wrapper:

    uv run python scripts/parity_check.py --model rtdetr-c \
        --onnx artifacts/rtdetr-c_fp32_base.onnx \
        --image-dir ~/data/cct/images --num-images 10

Exit code 0 means: every raw output matches ``allclose(atol=1e-4, rtol=1e-5)`` and the
detection set is identical (class + IoU >= 0.99) on every image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mdv6 import paths
from mdv6.errors import ExitCode, Mdv6Error
from mdv6.models.rtdetr import build_deployed_model
from mdv6.parity import format_report, run_parity
from mdv6.registry import get_spec, require_implemented

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def collect_images(image_dir: Path, num_images: int) -> list[Path]:
    """Return up to ``num_images`` images from a directory, sorted for determinism."""
    if image_dir.is_file():
        return [image_dir]
    found = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"no images with suffixes {sorted(IMAGE_SUFFIXES)} in {image_dir}")
    return found[:num_images]


def main(argv: list[str] | None = None) -> int:
    """Run the parity check and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=["rtdetr-c", "rtdetr-e"])
    parser.add_argument("--onnx", required=True, type=Path, help="exported fp32 graph")
    parser.add_argument(
        "--image-dir", required=True, type=Path, help="directory of images, or one file"
    )
    parser.add_argument("--num-images", type=int, default=10)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args(argv)

    try:
        spec = get_spec(args.model)
        require_implemented(spec)
        checkpoint = paths.checkpoints_dir() / spec.filename
        if not checkpoint.exists():
            raise SystemExit(
                f"checkpoint not cached: {checkpoint} (run mdv6 fetch --model {spec.key})"
            )

        images = collect_images(args.image_dir, args.num_images)
        print(f"model: {spec.key}  images: {len(images)}  onnx: {args.onnx}")
        model = build_deployed_model(spec.key, checkpoint)
        report = run_parity(
            model,
            args.onnx,
            images,
            confidence=args.confidence,
            atol=args.atol,
            rtol=args.rtol,
        )
        print(format_report(report))
        return int(ExitCode.OK) if report.ok else int(ExitCode.VERIFICATION)
    except Mdv6Error as exc:
        print(f"parity_check: error: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
