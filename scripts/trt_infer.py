#!/usr/bin/env python3
"""Run a TensorRT engine over an image list inside the pinned container.

This file is mounted into the container; the host entrypoint is
``scripts/eval_engine_accuracy.py``. It deliberately uses only what the TensorRT image
ships (TensorRT bindings, CUDA runtime bindings, numpy, Pillow) so no host GPU Python
stack is required.

Preprocessing matches :func:`mdv6.parity.preprocess_image` exactly: RGB, bilinear resize
to 640x640 (stretch, no letterbox), 0-1 float32, NCHW.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt  # type: ignore[import-not-found]
from cuda.bindings import runtime as cudart  # type: ignore[import-not-found]
from PIL import Image

INPUT_SIZE = 640


def _check(code: Any) -> None:
    """Raise when a CUDA runtime call does not return success."""
    result = int(code[0]) if isinstance(code, tuple) else int(code)
    if result != 0:
        raise RuntimeError(f"CUDA runtime error {result}")


def preprocess(path: Path) -> np.ndarray:
    """Return ``[1,3,640,640]`` float32 NCHW."""
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])


def main() -> int:
    """Run the engine over the list and write ``det`` to an npz."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--list", required=True, type=Path, dest="list_file")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    images = [
        Path(line.strip()) for line in args.list_file.read_text().splitlines() if line.strip()
    ]
    if not images:
        raise SystemExit("empty image list")

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(args.engine.read_bytes())
    if engine is None:
        raise SystemExit(f"could not deserialize {args.engine}")
    context = engine.create_execution_context()

    input_name = output_name = None
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            input_name = name
        else:
            output_name = name
    if input_name is None or output_name is None:
        raise SystemExit("engine has no single input/output pair")

    input_shape = tuple(engine.get_tensor_shape(input_name))
    output_shape = tuple(engine.get_tensor_shape(output_name))
    if any(dim < 0 for dim in input_shape) or any(dim < 0 for dim in output_shape):
        raise SystemExit(f"dynamic shapes are not supported: {input_shape} -> {output_shape}")
    # This runner only builds float32 NCHW host buffers. A wrapped engine
    # (uint8 or NHWC input, v9 output) would otherwise read float bytes as
    # pixels or fail a shape assignment mid-run; reject it before inference.
    input_dtype = engine.get_tensor_dtype(input_name)
    output_dtype = engine.get_tensor_dtype(output_name)
    if (
        input_dtype != trt.DataType.FLOAT
        or input_shape != (1, 3, INPUT_SIZE, INPUT_SIZE)
        or output_dtype != trt.DataType.FLOAT
        or output_shape != (1, 300, 6)
    ):
        raise SystemExit(
            f"unsupported engine contract: {input_dtype} {input_shape} -> "
            f"{output_dtype} {output_shape}; expected float32 (1, 3, 640, 640) "
            "-> float32 (1, 300, 6) (det-formatted, unwrapped engine)"
        )
    context.set_input_shape(input_name, input_shape)

    input_bytes = int(np.prod(input_shape)) * 4
    output_bytes = int(np.prod(output_shape)) * 4
    device_input = cudart.cudaMalloc(input_bytes)[1]
    device_output = cudart.cudaMalloc(output_bytes)[1]
    stream = cudart.cudaStreamCreate()[1]
    host_input = np.zeros(input_shape, dtype=np.float32)
    host_output = np.zeros(output_shape, dtype=np.float32)
    context.set_tensor_address(input_name, int(device_input))
    context.set_tensor_address(output_name, int(device_output))

    if output_shape[0] != 1:
        raise SystemExit(f"expected a batch-1 output, got {output_shape}")
    detections = np.zeros((len(images), *output_shape[1:]), dtype=np.float32)
    try:
        for index, path in enumerate(images):
            host_input[...] = preprocess(path)
            _check(
                cudart.cudaMemcpyAsync(
                    device_input,
                    host_input.ctypes.data,
                    input_bytes,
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
                    output_bytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream,
                )
            )
            _check(cudart.cudaStreamSynchronize(stream))
            detections[index] = host_output[0]
            if (index + 1) % 10 == 0 or index + 1 == len(images):
                print(f"[engine] {index + 1}/{len(images)}", file=sys.stderr)
    finally:
        cudart.cudaStreamDestroy(stream)
        cudart.cudaFree(device_input)
        cudart.cudaFree(device_output)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        det=detections,
        paths=np.array([str(path) for path in images]),
        input_name=np.array(input_name),
        output_name=np.array(output_name),
    )
    print(f"wrote {args.out} ({detections.shape})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
