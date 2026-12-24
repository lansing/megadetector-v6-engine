#!/usr/bin/env python3
"""Generate the APA RT-DETR matrix: 3 precisions x 2 inputs x 3 outputs x 3 sides.

For each (precision, side) a raw graph is produced first:

* fp32/fp16: ``export_onnx`` from the deployed checkpoint at the side
  (encoder position embeddings and decoder anchors rebuilt for the side).
* int8: H_c QDQ from the fp32 base at the side (bundled scales at 640,
  recomputed from the calibration set at 320/448).

Each raw base then yields:

* native: fp32-nchw is the base itself; uint8-nhwc wraps the input only.
* det/v9: ``mdv6 format`` from the raw base, with the uint8-nhwc input
  transform applied for the uint8 variants.

Output filenames follow the plan's section 6.1 template, e.g.
``mdv6-apa-rtdetr-c_fp32_uint8-nhwc_det_320.onnx``. The ``native`` output
token pins RT-DETR's two-output ``pred_logits``/``pred_boxes`` contract.
Requires the verified checkpoints (``mdv6 fetch --model rtdetr-c|rtdetr-e``)
and the calibration cache for non-640 int8 (``mdv6 fetch-calib``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mdv6 import paths
from mdv6.export.torch2onnx import export_onnx, sha256_file
from mdv6.format.input import InputTransform
from mdv6.format.pipeline import format_graph
from mdv6.models.rtdetr import build_deployed_model
from mdv6.quant.pipeline import quantize
from mdv6.quant.scheme import get_scheme
from mdv6.registry import get_spec

SIDES = (320, 448, 640)
PRECISIONS = ("fp32", "fp16", "int8")
OUTPUTS = ("native", "det", "v9")
ARCH = {"rtdetr-c": "mdv6-apa-rtdetr-c", "rtdetr-e": "mdv6-apa-rtdetr-e"}


def _name(model_key: str, precision: str, input_mode: str, output: str, side: int) -> str:
    return f"{ARCH[model_key]}_{precision}_{input_mode}_{output}_{side}.onnx"


def _source_matches(out: Path, source: Path) -> bool:
    """True only if ``out`` was generated from exactly this ``source`` digest.

    Format-stage artifacts carry a sidecar recording the input digest;
    the fp32-nchw ``native`` variant is a byte copy of the raw base, so
    its digest must equal the base digest.
    """
    if not out.exists():
        return False
    sidecar = out.with_name(out.name + ".json")
    if sidecar.exists():
        try:
            recorded = json.loads(sidecar.read_text())["input"]["sha256"]
        except (KeyError, ValueError, OSError):
            return False
        return isinstance(recorded, str) and recorded == sha256_file(source)
    return sha256_file(out) == sha256_file(source)


def _make_raw_base(
    model_key: str, precision: str, side: int, work: Path, *, force: bool = False
) -> Path:
    """Return the raw (pred_logits/pred_boxes) base for one precision/side."""
    if precision == "int8":
        base = _make_raw_base(model_key, "fp32", side, work, force=force)
        out = work / f"{model_key}_int8_raw_{side}.onnx"
        if force or not out.exists():
            quantize(
                model_key=model_key,
                scheme=get_scheme("h_c"),
                base_path=base,
                output=out,
                scales="bundled" if side == 640 else "recompute",
                input_size=side,
            )
        return out
    out = work / f"{model_key}_{precision}_base_{side}.onnx"
    if force or not out.exists():
        spec = get_spec(model_key)
        checkpoint = paths.checkpoints_dir() / spec.filename
        if not checkpoint.exists():
            raise SystemExit(
                f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model {model_key}' first"
            )
        model = build_deployed_model(model_key, checkpoint, input_size=side)
        export_onnx(model, out, precision=precision, input_size=side)
    return out


def _variant(
    raw: Path,
    out: Path,
    output: str,
    input_mode: str,
    *,
    force: bool,
) -> None:
    """Produce one matrix file from its raw base, reusing verified artifacts.

    Reuse requires the artifact to be provably derived from the current
    raw base (sidecar digest, or byte equality for copied natives); a
    changed or stale source regenerates every derived output.
    """
    if not force and _source_matches(out, raw):
        return
    transform = InputTransform(uint8=True, nhwc=True) if input_mode == "uint8-nhwc" else None
    if output == "native" and input_mode == "fp32-nchw":
        shutil.copyfile(raw, out)
        return
    # "native" is the raw contract; only the input transform differs.
    format_graph(
        raw,
        "raw" if output == "native" else output,
        output=out,
        transform=transform,
        family="rtdetr",
    )


def main() -> int:
    """Generate the matrix and print a digest listing."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(ARCH), choices=list(ARCH))
    parser.add_argument("--out", type=Path, default=Path("/tmp/rtdetr-matrix"))
    parser.add_argument("--work", type=Path, default=None, help="raw-base work dir")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    work = args.work or args.out / "_raw"
    work.mkdir(parents=True, exist_ok=True)

    for model_key in args.models:
        for side in SIDES:
            for precision in PRECISIONS:
                raw = _make_raw_base(model_key, precision, side, work, force=args.force)
                for input_mode in ("fp32-nchw", "uint8-nhwc"):
                    _variant(
                        raw,
                        args.out / _name(model_key, precision, input_mode, "native", side),
                        "native",
                        input_mode,
                        force=args.force,
                    )
                    _variant(
                        raw,
                        args.out / _name(model_key, precision, input_mode, "det", side),
                        "det",
                        input_mode,
                        force=args.force,
                    )
                for input_mode in ("fp32-nchw", "uint8-nhwc"):
                    _variant(
                        raw,
                        args.out / _name(model_key, precision, input_mode, "v9", side),
                        "v9",
                        input_mode,
                        force=args.force,
                    )
        print(f"{model_key}: done")
    for path in sorted(args.out.glob("*.onnx")):
        print(sha256_file(path), path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
