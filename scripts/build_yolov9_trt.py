#!/usr/bin/env python3
"""Build TensorRT engines for native YOLOv9-C ONNX graphs (experiment).

Static shape, batch 1, workspace 2048 MiB, detailed profiling + layer info,
pinned container (mdv6.trt.runtime.DEFAULT_IMAGE). Flags per precision:
fp32 -> --fp32, fp16 -> --fp16, int8 -> --int8 --fp16 (explicit QDQ graph,
no second calibration). Input is already static [1,3,640,640] fp32 NCHW, so
no optimization-profile flags are needed. Writes <engine>.json sidecar and
<engine>.build.log next to the engine, mirroring mdv6.trt.build.

    uv run python scripts/build_yolov9_trt.py \
        --onnx artifacts/yolov9-int8/trt/yolov9-c_fp32_fp32-nchw_640.onnx \
        --precision fp32 --output artifacts/yolov9-int8/trt/yolov9-c_fp32.trt
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import onnx

from mdv6.trt.runtime import (
    DEFAULT_IMAGE,
    host_gpu_info,
    host_id,
    image_digest,
    parse_versions,
    run_trtexec,
)
from mdv6.trt.sidecar import layers_path, log_path, write_sidecar

FLAGS = {"fp32": [], "fp16": ["--fp16"], "int8": ["--int8", "--fp16"]}  # fp32 is trtexec's default


def build(onnx_path: Path, precision: str, output: Path, workspace_mib: int = 2048) -> Path:
    """Build a TensorRT engine from an ONNX graph in the pinned container."""
    if precision not in FLAGS:
        raise SystemExit(f"unsupported precision {precision!r}; expected fp32/fp16/int8")
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX graph not found: {onnx_path}")
    model = onnx.load(str(onnx_path))
    if precision == "int8" and not any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        raise SystemExit(f"{onnx_path.name} has no QuantizeLinear nodes; not an INT8 QDQ graph")
    facts = {
        "inputs": [
            {"name": v.name, "elem_type": v.type.tensor_type.elem_type} for v in model.graph.input
        ],
        "outputs": [{"name": v.name} for v in model.graph.output],
        "nodes": len(model.graph.node),
        "quantize": sum(1 for n in model.graph.node if n.op_type == "QuantizeLinear"),
        "dequantize": sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    layer_target, transcript = layers_path(output), log_path(output)
    args = [
        f"--onnx=/input/{onnx_path.name}",
        f"--saveEngine=/output/{output.name}",
        *FLAGS[precision],
        f"--memPoolSize=workspace:{workspace_mib}",
        "--profilingVerbosity=detailed",
        f"--exportLayerInfo=/output/{layer_target.name}",
    ]
    result = run_trtexec(
        args,
        mounts=[(onnx_path.parent, "/input:ro"), (output.parent, "/output")],
        timeout=3600,
        progress=print,
    )
    transcript.write_text(result.text, encoding="utf-8")
    if not output.exists() or output.stat().st_size == 0 or not layer_target.exists():
        raise SystemExit(f"trtexec did not produce a usable engine at {output}")
    versions = parse_versions(result.text)
    build_seconds = next(
        (
            float(line.split("Engine built in ", 1)[1].split(" sec", 1)[0])
            for line in result.text.splitlines()
            if "Engine built in " in line
        ),
        None,
    )
    write_sidecar(
        output,
        onnx=onnx_path,
        model="yolov9-c",
        precision=precision,
        build={
            "tool": "trtexec",
            "container_image": result.container_image,
            "container_digest": image_digest(DEFAULT_IMAGE) if result.container_image else None,
            "tensorrt_version": versions.get("trt"),
            "flags": FLAGS[precision],
            "workspace_mib": workspace_mib,
            "trtexec_args": args,
            "mounts": result.mount_pairs,
            "device": None,
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "build_seconds": build_seconds,
            "wall_seconds": round(result.wall_seconds, 2),
            "log": transcript.name,
            "layers": layer_target.name,
            "graph": facts,
        },
        host={
            **host_gpu_info(),
            **host_id(),
            "trt_version": versions.get("trt"),
            "cuda_version": versions.get("cuda"),
        },
    )
    print(f"engine: {output} ({output.stat().st_size / 1024 / 1024:.1f} MiB)")
    return output


def main() -> int:
    """Parse args and build one TensorRT engine."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--precision", required=True, choices=list(FLAGS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workspace-mib", type=int, default=2048)
    args = parser.parse_args()
    build(args.onnx, args.precision, args.output, args.workspace_mib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
