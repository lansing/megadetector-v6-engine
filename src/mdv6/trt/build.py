"""Engine build: parse the ONNX graph, capture layer info, write provenance.

Build flags are deliberately the reference ones: ``--int8 --fp16`` for the quantized
graph and ``--fp16`` for the float graph, a workspace pool, detailed profiling and an
exported layer table for :mod:`mdv6.trt.layers`. Nothing here profiles for latency; that
is :mod:`mdv6.trt.profile`, which uses a separate invocation so a benchmark never shares
a process with a build.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.fetch import sha256_file
from mdv6.registry import model_keys
from mdv6.trt.runtime import (
    DEFAULT_IMAGE,
    RunResult,
    host_gpu_info,
    host_id,
    image_digest,
    parse_versions,
    run_trtexec,
)
from mdv6.trt.sidecar import layers_path, log_path, write_sidecar


@dataclass
class EngineBuild:
    """Result of one engine build."""

    engine: Path
    sidecar: Path
    layers: Path
    log: Path
    sha256: str
    size_bytes: int
    trt_version: str
    gpu_name: str
    sm: int
    workspace_mib: int
    build_seconds: float | None
    wall_seconds: float


def engine_name(model_key: str, precision: str, scheme: str = "h_c", suffix: str = "") -> str:
    """Default engine filename, e.g. ``rtdetr-c_h_c_int8.trt``.

    fp16 has no scheme suffix: the float graph is scheme-independent. ``suffix``
    describes an output format / input transform, e.g. ``_v9_uint8_nhwc``.
    """
    if precision == "int8":
        return f"{model_key}_{scheme}_int8{suffix}.trt"
    return f"{model_key}_{precision}{suffix}.trt"


def infer_model(onnx_path: Path) -> str | None:
    """Infer the registry key from an artifact filename, when possible."""
    for key in model_keys():
        if key in onnx_path.name:
            return key
    return None


def _graph_facts(model: onnx.ModelProto) -> dict[str, Any]:
    """Inputs/outputs and quantizer presence, for the sidecar."""
    return {
        "inputs": [
            {"name": value.name, "elem_type": value.type.tensor_type.elem_type}
            for value in model.graph.input
        ],
        "outputs": [{"name": value.name} for value in model.graph.output],
        "nodes": len(model.graph.node),
        "quantize": sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear"),
        "dequantize": sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear"),
    }


def _build_seconds(text: str) -> float | None:
    """Parse ``Engine built in N sec`` from the transcript."""
    for line in text.splitlines():
        marker = "Engine built in "
        if marker in line:
            try:
                return float(line.split(marker, 1)[1].split(" sec", 1)[0].strip())
            except ValueError:
                return None
    return None


def build_engine(
    onnx_path: Path,
    *,
    precision: str,
    workspace_mib: int = 2048,
    output: Path | None = None,
    docker: bool | None = None,
    image: str = DEFAULT_IMAGE,
    device: int | None = None,
    timeout: int = 3600,
    progress: Callable[[str], None] | None = None,
) -> EngineBuild:
    """Build a TensorRT engine and its sidecar from ``onnx_path``.

    Args:
        onnx_path: Quantized (int8) or float (fp16) ONNX graph.
        precision: ``int8`` or ``fp16``.
        workspace_mib: TensorRT workspace pool.
        output: Engine destination; defaults to the ONNX path with ``.trt``.
        docker: See :func:`mdv6.trt.runtime.run_trtexec`.
        image: Pinned TensorRT image.
        device: CUDA device index.
        timeout: Build timeout in seconds.
        progress: Optional line reporter.

    Returns:
        An :class:`EngineBuild`.

    Raises:
        UsageError: The graph does not match the requested precision.
        VerificationError: trtexec reported success but produced no usable engine.
    """
    say = progress or (lambda _: None)
    if precision not in {"int8", "fp16"}:
        raise UsageError(f"unsupported engine precision {precision!r}")
    if workspace_mib < 64:
        raise UsageError("workspace must be at least 64 MiB")
    if not onnx_path.exists():
        raise UsageError(f"ONNX graph not found: {onnx_path}")

    model = onnx.load(str(onnx_path))
    facts = _graph_facts(model)
    if precision == "int8" and facts["quantize"] == 0:
        raise UsageError(
            f"{onnx_path.name} has no QuantizeLinear nodes; run 'mdv6 quantize' first "
            "(an int8 engine needs explicit Q/DQ, not framework calibration)"
        )

    target = output or onnx_path.with_suffix(".trt")
    target.parent.mkdir(parents=True, exist_ok=True)
    layer_target = layers_path(target)
    transcript = log_path(target)

    flags = ["--int8", "--fp16"] if precision == "int8" else ["--fp16"]
    trtexec_args = [
        f"--onnx=/input/{onnx_path.name}",
        f"--saveEngine=/output/{target.name}",
        *flags,
        f"--memPoolSize=workspace:{workspace_mib}",
        "--profilingVerbosity=detailed",
        f"--exportLayerInfo=/output/{layer_target.name}",
    ]
    mounts = [(onnx_path.parent, "/input:ro"), (target.parent, "/output")]
    result: RunResult = run_trtexec(
        trtexec_args,
        mounts=mounts,
        docker=docker,
        image=image,
        device=device,
        timeout=timeout,
        progress=say,
    )
    transcript.write_text(result.text, encoding="utf-8")

    if not target.exists() or target.stat().st_size == 0:
        raise VerificationError(f"trtexec did not write a usable engine at {target}")
    if not layer_target.exists():
        raise VerificationError(
            f"trtexec did not export layer info at {layer_target}; rebuild with "
            "--profilingVerbosity=detailed"
        )

    versions = parse_versions(result.text)
    gpu = host_gpu_info(device)
    build: dict[str, Any] = {
        "tool": "trtexec",
        "container_image": result.container_image,
        "container_digest": image_digest(image) if result.container_image else None,
        "tensorrt_version": versions.get("trt"),
        "flags": flags,
        "workspace_mib": workspace_mib,
        "trtexec_args": trtexec_args,
        "mounts": result.mount_pairs,
        "device": device,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "build_seconds": _build_seconds(result.text),
        "wall_seconds": round(result.wall_seconds, 2),
        "log": transcript.name,
        "layers": layer_target.name,
        "graph": facts,
    }
    host = {
        **gpu,
        **host_id(),
        "trt_version": versions.get("trt"),
        "cuda_version": versions.get("cuda"),
    }
    sidecar = write_sidecar(
        target,
        onnx=onnx_path,
        model=infer_model(onnx_path),
        precision=precision,
        build=build,
        host=host,
    )
    say(f"engine: {target} ({target.stat().st_size / 1024 / 1024:.1f} MiB)")
    say(f"sidecar: {sidecar}")
    return EngineBuild(
        engine=target,
        sidecar=sidecar,
        layers=layer_target,
        log=transcript,
        sha256=sha256_file(target),
        size_bytes=target.stat().st_size,
        trt_version=versions.get("trt", "unknown"),
        gpu_name=str(host.get("gpu_name")),
        sm=int(host.get("sm", 0)),
        workspace_mib=workspace_mib,
        build_seconds=_build_seconds(result.text),
        wall_seconds=round(result.wall_seconds, 2),
    )
