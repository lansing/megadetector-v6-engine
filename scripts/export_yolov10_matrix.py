#!/usr/bin/env python3
"""Generate the full yolov10-c matrix: 3 precisions x 2 inputs x 3 sides.

For each (input_mode, side) a FP32 det export is produced, then:

* fp32: det + v9 (format stage)
* fp16: det (ORT float16 conversion) + v9 (format stage from the fp16 det)
* int8: det (QDQ, blanket by default) + v9 (format stage from the int8 det)

Output filenames follow the plan's section 6.1 template, under
``artifacts/`` by default. Requires the AGPL ``mdv6-yolov10`` distribution
and the verified checkpoint (``mdv6 fetch --model yolov10-c``).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mdv6 import paths
from mdv6.fetch import sha256_file
from mdv6.format.pipeline import format_graph
from mdv6.quant.yolov10 import convert_to_fp16, quantize_int8
from mdv6.registry import get_spec

SIDES = (320, 448, 640)
INPUT_MODES = ("uint8-nhwc", "fp32-nchw")


def _name(model_key: str, precision: str, input_mode: str, output: str, side: int) -> str:
    return f"mdv6-{model_key}_{precision}_{input_mode}_{output}_{side}.onnx"


def _quant_profile(path: Path) -> str | None:
    """Stamped INT8 profile of an existing artifact, or None if unmarked."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    for prop in model.metadata_props:
        if prop.key == "mdv6.quant.profile":
            return str(prop.value)
    return None


def _v9_matches_source(v9: Path, det: Path) -> bool:
    """True only if the v9 sidecar records this exact det digest."""
    import json

    sidecar = v9.with_name(v9.name + ".json")
    if not v9.exists() or not sidecar.exists():
        return False
    try:
        recorded = json.loads(sidecar.read_text())["input"]["sha256"]
    except (KeyError, ValueError, OSError):
        return False
    return isinstance(recorded, str) and recorded == sha256_file(det)


def _exporter_for(model_key: str) -> Callable[..., Any]:
    """Resolve the (AGPL) exporter for a model key, lazily.

    Imported here, not at module level, so importing this script stays
    core-only; tests patch this function instead of the model module.
    """
    from mdv6.models import yolov10 as yolov10_models

    return {
        "yolov10-c": yolov10_models.export_yolov10_c,
        "yolov10-e": yolov10_models.export_yolov10_e,
    }[model_key]


def main() -> int:
    """Generate the matrix and print a digest listing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolov10-c", choices=["yolov10-c", "yolov10-e"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--sides", type=int, nargs="+", default=list(SIDES))
    parser.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8"])
    parser.add_argument(
        "--quant-profile",
        default="blanket",
        choices=["conv", "blanket"],
        help="int8 profile: blanket (default) or conv",
    )
    args = parser.parse_args()
    export_yolov10 = _exporter_for(args.model)
    spec = get_spec(args.model)
    checkpoint = paths.checkpoints_dir() / spec.filename
    root = args.out_dir or paths.ensure_dir(paths.artifacts_root())
    root.mkdir(parents=True, exist_ok=True)

    for input_mode in INPUT_MODES:
        for side in args.sides:
            det = root / _name(args.model, "fp32", input_mode, "det", side)
            if not det.exists():
                print(f"export fp32 {input_mode} {side} -> {det.name}")
                export_yolov10(
                    checkpoint,
                    det,
                    side=side,
                    expected_sha256=spec.sha256,
                    expected_size=spec.size_bytes,
                    input_mode=input_mode,
                )
            if "fp32" in args.precisions:
                v9 = root / _name(args.model, "fp32", input_mode, "v9", side)
                if not v9.exists():
                    print(f"format fp32 {input_mode} {side} -> {v9.name}")
                    format_graph(det, "v9", family="yolov10", output=v9)
            if "fp16" in args.precisions:
                fp16_det = root / _name(args.model, "fp16", input_mode, "det", side)
                if not fp16_det.exists():
                    print(f"quantize fp16 {input_mode} {side} -> {fp16_det.name}")
                    convert_to_fp16(det, fp16_det)
                fp16_v9 = root / _name(args.model, "fp16", input_mode, "v9", side)
                if not fp16_v9.exists():
                    print(f"format fp16 {input_mode} {side} -> {fp16_v9.name}")
                    format_graph(fp16_det, "v9", family="yolov10", output=fp16_v9)
            if "int8" in args.precisions:
                int8_det = root / _name(args.model, "int8", input_mode, "det", side)
                # Reuse only a det stamped with the requested profile;
                # unmarked (pre-stamping) or other-profile files are
                # regenerated, never silently trusted.
                reusable = int8_det.exists() and _quant_profile(int8_det) == args.quant_profile
                det_regenerated = not reusable
                if not reusable:
                    print(
                        f"quantize int8 {args.quant_profile} {input_mode} {side} -> {int8_det.name}"
                    )
                    if args.quant_profile == "blanket":
                        try:
                            from mdv6_yolov10.quant import quantize_yolov10_int8
                        except ModuleNotFoundError as exc:
                            raise SystemExit(
                                "blanket int8 needs the AGPL mdv6-yolov10 "
                                "distribution (uv pip install -e ./yolov10) "
                                "or --quant-profile conv"
                            ) from exc
                        quantize_yolov10_int8(det, int8_det, side=side, input_mode=input_mode)
                    else:
                        quantize_int8(det, int8_det, side=side, input_mode=input_mode)
                int8_v9 = root / _name(args.model, "int8", input_mode, "v9", side)
                # A v9 is valid only for the det digest its sidecar records,
                # and never survives a det regeneration in this run.
                if det_regenerated or not _v9_matches_source(int8_v9, int8_det):
                    print(f"format int8 {input_mode} {side} -> {int8_v9.name}")
                    format_graph(int8_det, "v9", family="yolov10", output=int8_v9)

    for path in sorted(root.glob(f"mdv6-{args.model}_*.onnx")):
        print(f"{path.name}  {sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
