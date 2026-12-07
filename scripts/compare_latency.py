#!/usr/bin/env python3
"""Compare TensorRT engine latency over alternating blocks.

The production protocol is five blocks, reversing engine order each block, with
``--iterations=1000 --warmUp=1000 --useSpinWait``; the reported number is the median of
the per-block **GPU Compute Time** medians, plus CoV. Comparing two engines in one
session is the only valid way to claim a ratio: engine tactics depend on GPU state, and
a number from another day is not a control.

    uv run python scripts/compare_latency.py \
        --engine artifacts/rtdetr-c_h_c_int8.trt \
        --engine ~/Code/pytorch-wildlife-onnx/poc/output/qrtdetr/trt/H_c_rtx5090.engine
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mdv6.trt.profile import time_engines
from mdv6.trt.runtime import DEFAULT_IMAGE


def main() -> int:
    """Time the engines and print a comparison table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True, type=Path, action="append", dest="engines")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup-ms", type=int, default=1000)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--docker", action="store_true", default=None)
    parser.add_argument("--no-docker", dest="docker", action="store_false")
    args = parser.parse_args()

    engines = [path.resolve() for path in args.engines]
    for engine in engines:
        if not engine.exists():
            raise SystemExit(f"engine not found: {engine}")

    timings = time_engines(
        engines,
        blocks=args.blocks,
        iterations=args.iterations,
        warmup_ms=args.warmup_ms,
        docker=args.docker,
        image=args.image,
        device=args.device,
        progress=lambda line: print(line, file=sys.stderr),
    )
    print(f"\n{'engine':<44}{'median ms':>11}{'min':>9}{'max':>9}{'CoV':>8}")
    baseline = timings[engines[0]]
    for engine in engines:
        timing = timings[engine]
        print(
            f"{engine.name:<44}{timing.median_ms:>11.6f}{timing.min_ms:>9.6f}"
            f"{timing.max_ms:>9.6f}{timing.cov:>7.2%}"
        )
    if len(engines) > 1:
        print(f"\nrelative to {engines[0].name}:")
        for engine in engines[1:]:
            ratio = timings[engine].median_ms / baseline.median_ms
            print(f"  {engine.name}: {ratio:.3f}x ({ratio - 1:+.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
