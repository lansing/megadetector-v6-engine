#!/usr/bin/env python3
"""Latency benchmark for native YOLOv9-C TensorRT engines.

Runs scripts/trt_yolov9.py --mode time (per-iteration CUDA events, input
preloaded to the device, sync per iteration) in the pinned TensorRT image
for each engine, in the given order, then writes a combined JSON + Markdown
report. Same transfer policy and settings for every engine: batch 1,
static 640, --warmup 100, --runs 3, --iterations 500 by default.

    uv run python scripts/bench_yolov9_trt.py \
        --engines artifacts/yolov9-int8/trt/yolov9-c_fp32.trt \
                  artifacts/yolov9-int8/trt/yolov9-c_fp16.trt \
                  artifacts/yolov9-int8/trt/yolov9-c_int8-m3-8.trt \
        --frame artifacts/yolov9-int8/trt/bench_frame.jpg \
        --out-dir artifacts/yolov9-int8/trt/bench
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from mdv6.trt.runtime import host_gpu_info, host_id

IMAGE = "nvcr.io/nvidia/tensorrt:26.01-py3"


def time_engine(
    engine: Path, frame: Path, out: Path, *, warmup: int, iterations: int, runs: int
) -> dict:
    """Run trt_yolov9.py --mode time for one engine and return its report."""
    script = Path(__file__).resolve().parent / "trt_yolov9.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "-v",
        f"{engine.parent.resolve()}:/engine:ro",
        "-v",
        f"{frame.parent.resolve()}:/frame:ro",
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
        "time",
        "--frame",
        f"/frame/{frame.name}",
        "--warmup",
        str(warmup),
        "--iterations",
        str(iterations),
        "--runs",
        str(runs),
        "--out",
        f"/out/{out.name}",
    ]
    completed = subprocess.run(command, text=True, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"timing failed for {engine} (exit {completed.returncode})")
    report = json.loads(out.read_text())
    report["engine_path"] = str(engine)
    return report


def main() -> int:
    """Benchmark engines and print a Markdown latency table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engines", required=True, nargs="+", type=Path)
    parser.add_argument("--frame", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for engine in args.engines:
        print(f"timing {engine} ...", flush=True)
        results.append(
            time_engine(
                engine,
                args.frame,
                args.out_dir / f"{engine.stem}.timing.json",
                warmup=args.warmup,
                iterations=args.iterations,
                runs=args.runs,
            )
        )
        agg = results[-1]["aggregate"]
        print(f"  aggregate p50 {agg['p50_ms']:.4f} ms  p95 {agg['p95_ms']:.4f} ms")

    payload = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": "CUDA-event per-iteration timing; input preloaded to device "
        "once and kept resident; stream sync per iteration; batch 1; "
        "static 640x640; no host transfer in timed path",
        "warmup_iterations": args.warmup,
        "iterations_per_run": args.iterations,
        "runs": args.runs,
        "frame": str(args.frame),
        "container": IMAGE,
        "host": {**host_gpu_info(), **host_id()},
        "results": results,
    }
    (args.out_dir / "latency.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# YOLOv9-C TensorRT latency (640, batch 1, static)",
        "",
        f"GPU: {payload['host']['gpu_name']} (driver {payload['host']['driver_version']}), "
        f"container `{IMAGE}`. {args.runs} runs x {args.iterations} iterations after "
        f"{args.warmup} warmup; per-iteration CUDA events, device-resident input.",
        "",
        "| engine | run p50s | run p95s | agg p50 (ms) | agg p95 (ms) | min | max |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        agg = result["aggregate"]
        lines.append(
            f"| {Path(result['engine_path']).name} | "
            + ", ".join(f"{s['p50_ms']:.4f}" for s in result["run_stats"])
            + " | "
            + ", ".join(f"{s['p95_ms']:.4f}" for s in result["run_stats"])
            + " | "
            f"{agg['p50_ms']:.4f} | {agg['p95_ms']:.4f} | "
            f"{agg['min_ms']:.4f} | {agg['max_ms']:.4f} |"
        )
    lines += [
        "",
        "Aggregate p50/p95 are medians of the per-run values. Full per-run "
        "statistics: `latency.json` in this directory.",
    ]
    (args.out_dir / "latency.md").write_text("\n".join(lines) + "\n")
    print(f"report: {args.out_dir / 'latency.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
