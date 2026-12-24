#!/usr/bin/env python3
"""Generate the full yolov10-c matrix: 3 precisions x 2 inputs x 3 sides.

For each (input_mode, side) a FP32 det export is produced, then:

* fp32: det + v9 (format stage)
* fp16: det (ORT float16 conversion) + v9 (format stage from the fp16 det)
* int8: det (QDQ, Conv only) + v9 (format stage from the int8 det)

Output filenames follow the plan's section 6.1 template, under
``artifacts/`` by default. Requires the AGPL ``mdv6-yolov10`` distribution
and the verified checkpoint (``mdv6 fetch --model yolov10-c``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mdv6 import paths
from mdv6.fetch import sha256_file
from mdv6.format.pipeline import format_graph
from mdv6.models.yolov10 import export_yolov10_c
from mdv6.quant.yolov10 import convert_to_fp16, quantize_int8
from mdv6.registry import get_spec

SIDES = (320, 448, 640)
INPUT_MODES = ("uint8-nhwc", "fp32-nchw")


def _name(precision: str, input_mode: str, output: str, side: int) -> str:
    return f"mdv6-yolov10-c_{precision}_{input_mode}_{output}_{side}.onnx"


def main() -> int:
    """Generate the matrix and print a digest listing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--sides", type=int, nargs="+", default=list(SIDES))
    parser.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8"])
    args = parser.parse_args()

    spec = get_spec("yolov10-c")
    checkpoint = paths.checkpoints_dir() / spec.filename
    root = args.out_dir or paths.ensure_dir(paths.artifacts_root())
    root.mkdir(parents=True, exist_ok=True)

    for input_mode in INPUT_MODES:
        for side in args.sides:
            det = root / _name("fp32", input_mode, "det", side)
            if not det.exists():
                print(f"export fp32 {input_mode} {side} -> {det.name}")
                export_yolov10_c(
                    checkpoint,
                    det,
                    side=side,
                    expected_sha256=spec.sha256,
                    expected_size=spec.size_bytes,
                    input_mode=input_mode,
                )
            if "fp32" in args.precisions:
                v9 = root / _name("fp32", input_mode, "v9", side)
                if not v9.exists():
                    print(f"format fp32 {input_mode} {side} -> {v9.name}")
                    format_graph(det, "v9", family="yolov10", output=v9)
            if "fp16" in args.precisions:
                fp16_det = root / _name("fp16", input_mode, "det", side)
                if not fp16_det.exists():
                    print(f"quantize fp16 {input_mode} {side} -> {fp16_det.name}")
                    convert_to_fp16(det, fp16_det)
                fp16_v9 = root / _name("fp16", input_mode, "v9", side)
                if not fp16_v9.exists():
                    print(f"format fp16 {input_mode} {side} -> {fp16_v9.name}")
                    format_graph(fp16_det, "v9", family="yolov10", output=fp16_v9)
            if "int8" in args.precisions:
                int8_det = root / _name("int8", input_mode, "det", side)
                if not int8_det.exists():
                    print(f"quantize int8 {input_mode} {side} -> {int8_det.name}")
                    quantize_int8(det, int8_det, side=side, input_mode=input_mode)
                int8_v9 = root / _name("int8", input_mode, "v9", side)
                if not int8_v9.exists():
                    print(f"format int8 {input_mode} {side} -> {int8_v9.name}")
                    format_graph(int8_det, "v9", family="yolov10", output=int8_v9)

    for path in sorted(root.glob("mdv6-yolov10-c_*.onnx")):
        print(f"{path.name}  {sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
