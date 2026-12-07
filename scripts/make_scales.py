#!/usr/bin/env python3
"""Derive and write the committed scales artifact for one model (one-time tool).

Runs ``max_abs`` calibration from the committed calibration set and writes
``src/mdv6/scales/<model>_<scheme>_int8.json``. After this file is committed,
``mdv6 quantize --scales recompute`` must reproduce it bit for bit; that equality is the
reproducibility claim, so this script is used once per model, not per build.

    uv run python scripts/make_scales.py --model rtdetr-c
    uv run python scripts/make_scales.py --model rtdetr-e   # needs the 1.2 GB checkpoint
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mdv6 import paths
from mdv6.errors import Mdv6Error
from mdv6.export.torch2onnx import artifact_name
from mdv6.quant.pipeline import build_bundled_scales
from mdv6.quant.scheme import get_scheme
from mdv6.registry import get_spec, require_implemented


def main() -> int:
    """Derive scales and write the artifact."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=["rtdetr-c", "rtdetr-e"])
    parser.add_argument("--scheme", default="h_c")
    parser.add_argument("--base-onnx", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    try:
        spec = get_spec(args.model)
        require_implemented(spec)
        scheme = get_scheme(args.scheme)
        base = args.base_onnx or (paths.artifacts_root() / artifact_name(spec.key, "fp32"))
        if not base.exists():
            raise SystemExit(
                f"base ONNX not found at {base}; run "
                f"'mdv6 export --model {spec.key} --precision fp32' first"
            )
        target = build_bundled_scales(
            model_key=spec.key,
            scheme=scheme,
            base_path=base,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
        )
        print(f"wrote {target}")
        return 0
    except Mdv6Error as exc:
        print(f"make_scales: error: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
