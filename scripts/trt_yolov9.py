#!/usr/bin/env python3
"""Native YOLOv9-C engine runner inside the pinned TensorRT container.

Two modes, both using only the TensorRT image's bindings:

* ``--mode infer``: letterbox-preprocess each listed image (legacy YOLO
  route, same as scripts/yolov9_native.py), run the engine, and dump raw
  ``[1, 7, 8400]`` outputs to an npz for host-side decode/scoring.
* ``--mode time``: unprofiled latency. One letterboxed frame is copied to
  the device once and kept resident; each iteration records CUDA events
  around ``execute_async_v3`` and synchronizes the stream. Warmup first,
  then ``--runs`` x ``--iterations`` timed iterations. Reports per-run and
  aggregate min/p50/p95/max/mean. This measures GPU compute + enqueue with
  no host transfer in the timed path — the same policy for every engine.

Host drivers: scripts/eval_engine_yolov9.py (scoring) and
scripts/bench_yolov9_trt.py (timing).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt  # type: ignore[import-not-found]
from cuda.bindings import runtime as cudart  # type: ignore[import-not-found]
from PIL import Image

INPUT_SIZE = 640


def _check(code: Any) -> None:
    result = int(code[0]) if isinstance(code, tuple) else int(code)
    if result != 0:
        raise RuntimeError(f"CUDA runtime error {result}")


def _alloc(nbytes: int) -> int:
    ptr = cudart.cudaMalloc(nbytes)[1]
    if ptr == 0:
        raise RuntimeError("cudaMalloc failed")
    return int(ptr)


def letterbox(path: Path, size: int = INPUT_SIZE) -> np.ndarray:
    """Return ``[1,3,size,size]`` float32 NCHW, letterboxed (pad 114)."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
    gain = min(size / width, size / height)
    new_w, new_h = max(1, round(width * gain)), max(1, round(height * gain))
    resized = np.asarray(rgb.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.float32)
    canvas = np.full((size, size, 3), 114, dtype=np.float32)
    pad_left, pad_top = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return np.ascontiguousarray((canvas / 255.0).transpose(2, 0, 1)[None, ...])


def load_engine(path: Path) -> tuple[Any, Any, str, str, tuple[int, ...], tuple[int, ...]]:
    """Deserialize an engine and return its runtime, context and I/O metadata."""
    logger = trt.Logger(trt.Logger.ERROR)
    engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise SystemExit(f"could not deserialize {path}")
    context = engine.create_execution_context()
    input_name = output_name = None
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_name = name
        else:
            output_name = name
    if input_name is None or output_name is None:
        raise SystemExit("engine has no single input/output pair")
    input_shape = tuple(engine.get_tensor_shape(input_name))
    output_shape = tuple(engine.get_tensor_shape(output_name))
    if input_shape != (1, 3, INPUT_SIZE, INPUT_SIZE) or output_shape != (1, 7, 8400):
        raise SystemExit(
            f"unsupported engine contract: {input_shape} -> {output_shape}; "
            "expected (1,3,640,640) -> (1,7,8400)"
        )
    return engine, context, input_name, output_name, input_shape, output_shape


def mode_infer(args: argparse.Namespace) -> int:
    """Run an engine on listed images and dump raw outputs to npz."""
    _, context, input_name, output_name, input_shape, output_shape = load_engine(args.engine)
    context.set_input_shape(input_name, input_shape)
    device_input, device_output = (
        _alloc(int(np.prod(input_shape)) * 4),
        _alloc(int(np.prod(output_shape)) * 4),
    )
    stream = cudart.cudaStreamCreate()[1]
    host_input = np.zeros(input_shape, dtype=np.float32)
    host_output = np.zeros(output_shape, dtype=np.float32)
    context.set_tensor_address(input_name, device_input)
    context.set_tensor_address(output_name, device_output)
    paths = [Path(line.strip()) for line in args.list_file.read_text().splitlines() if line.strip()]
    results = np.zeros((len(paths), *output_shape[1:]), dtype=np.float32)
    try:
        for index, path in enumerate(paths):
            host_input[...] = letterbox(path)
            _check(
                cudart.cudaMemcpyAsync(
                    device_input,
                    host_input.ctypes.data,
                    int(np.prod(input_shape)) * 4,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream,
                )
            )
            if not context.execute_async_v3(int(stream)):
                raise SystemExit(f"inference failed for {path}")
            _check(
                cudart.cudaMemcpyAsync(
                    host_output.ctypes.data,
                    device_output,
                    int(np.prod(output_shape)) * 4,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream,
                )
            )
            _check(cudart.cudaStreamSynchronize(stream))
            results[index] = host_output[0]
    finally:
        cudart.cudaStreamDestroy(stream)
        cudart.cudaFree(device_input)
        cudart.cudaFree(device_output)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, raw=results, paths=np.array([str(p) for p in paths]))
    print(f"wrote {args.out} ({results.shape})", file=sys.stderr)
    return 0


def mode_time(args: argparse.Namespace) -> int:
    """Time an engine with per-iteration CUDA events."""
    _, context, input_name, output_name, input_shape, output_shape = load_engine(args.engine)
    context.set_input_shape(input_name, input_shape)
    device_input, device_output = (
        _alloc(int(np.prod(input_shape)) * 4),
        _alloc(int(np.prod(output_shape)) * 4),
    )
    stream = cudart.cudaStreamCreate()[1]
    host_input = letterbox(args.frame)
    _check(
        cudart.cudaMemcpyAsync(
            device_input,
            host_input.ctypes.data,
            int(np.prod(input_shape)) * 4,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            stream,
        )
    )
    _check(cudart.cudaStreamSynchronize(stream))
    context.set_tensor_address(input_name, device_input)
    context.set_tensor_address(output_name, device_output)
    start_event = cudart.cudaEventCreate()[1]
    end_event = cudart.cudaEventCreate()[1]
    report: dict[str, Any] = {
        "engine": str(args.engine),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "runs": args.runs,
        "run_stats": [],
    }
    try:
        for _ in range(args.warmup):
            if not context.execute_async_v3(int(stream)):
                raise SystemExit("warmup inference failed")
        _check(cudart.cudaStreamSynchronize(stream))
        for run in range(args.runs):
            samples: list[float] = []
            for _ in range(args.iterations):
                _check(cudart.cudaEventRecord(int(start_event), int(stream)))
                if not context.execute_async_v3(int(stream)):
                    raise SystemExit("timed inference failed")
                _check(cudart.cudaEventRecord(int(end_event), int(stream)))
                _check(cudart.cudaStreamSynchronize(stream))
                elapsed = cudart.cudaEventElapsedTime(int(start_event), int(end_event))[1]
                samples.append(float(elapsed))
            samples_arr = np.array(samples)
            stats = {
                "run": run + 1,
                "min_ms": float(samples_arr.min()),
                "p50_ms": float(np.percentile(samples_arr, 50)),
                "p95_ms": float(np.percentile(samples_arr, 95)),
                "max_ms": float(samples_arr.max()),
                "mean_ms": float(samples_arr.mean()),
            }
            report["run_stats"].append(stats)
            print(
                f"run {run + 1}: p50 {stats['p50_ms']:.4f} ms  p95 {stats['p95_ms']:.4f} ms",
                file=sys.stderr,
            )
        report["aggregate"] = {
            "min_ms": min(s["min_ms"] for s in report["run_stats"]),
            "p50_ms": float(np.median([s["p50_ms"] for s in report["run_stats"]])),
            "p95_ms": float(np.median([s["p95_ms"] for s in report["run_stats"]])),
            "max_ms": max(s["max_ms"] for s in report["run_stats"]),
            "mean_ms": float(np.mean([s["mean_ms"] for s in report["run_stats"]])),
        }
    finally:
        cudart.cudaEventDestroy(int(start_event))
        cudart.cudaEventDestroy(int(end_event))
        cudart.cudaStreamDestroy(stream)
        cudart.cudaFree(device_input)
        cudart.cudaFree(device_output)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def main() -> int:
    """Parse args and dispatch to the infer or time mode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["infer", "time"])
    parser.add_argument("--list", type=Path, dest="list_file")
    parser.add_argument("--frame", type=Path, help="timing frame (mode=time)")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "infer" and not args.list_file:
        raise SystemExit("--list is required for infer mode")
    if args.mode == "time" and not args.frame:
        raise SystemExit("--frame is required for time mode")
    return mode_infer(args) if args.mode == "infer" else mode_time(args)


if __name__ == "__main__":
    sys.exit(main())
