"""One-command model build: fetch -> export -> quantize -> engine -> profile.

The steps are idempotent and skip artifacts that already exist (``force`` rebuilds
them). Each step's output is verified before it is used as the next step's input, so a
stale or hand-edited file fails the build instead of producing a plausible engine:

* checkpoint: SHA256 from the registry;
* fp32 graph: reference contract (node names, IO, counts);
* quantized graph: structural gate + bundled-scale base hash;
* engine: sidecar written with ONNX hash, engine hash, TRT version and GPU.

fp16 skips quantization entirely: it exports the float graph and builds with ``--fp16``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import onnx

from mdv6 import paths
from mdv6.errors import UsageError
from mdv6.export.contract import assert_contract, capture, contract_path, to_json
from mdv6.export.torch2onnx import InputTransform, artifact_name, export_onnx
from mdv6.fetch import fetch_checkpoint
from mdv6.format.pipeline import format_graph
from mdv6.quant.pipeline import quantize
from mdv6.quant.scheme import H_C
from mdv6.registry import ModelSpec, get_spec, require_implemented
from mdv6.trt.build import EngineBuild, build_engine, engine_name
from mdv6.trt.profile import Timing, time_engines
from mdv6.trt.runtime import DEFAULT_IMAGE
from mdv6.trt.sidecar import set_profile


@dataclass
class BuildResult:
    """Everything one ``mdv6 build`` produced."""

    model: str
    precision: str
    checkpoint: Path
    onnx: Path
    engine: EngineBuild
    timing: Timing | None
    steps_built: list[str]


def _say(progress: Callable[[str], None] | None) -> Callable[[str], None]:
    return progress or (lambda _: None)


def _ensure_checkpoint(spec: ModelSpec, progress: Callable[[str], None]) -> Path:
    checkpoint = paths.checkpoints_dir() / spec.filename
    if checkpoint.exists():
        progress(f"checkpoint: cached ({checkpoint.name})")
        return checkpoint
    progress(f"checkpoint: downloading {spec.filename}")
    result = fetch_checkpoint(spec)
    return result.path


def _ensure_fp32(
    spec: ModelSpec, artifacts: Path, force: bool, progress: Callable[[str], None]
) -> tuple[Path, bool]:
    target = artifacts / artifact_name(spec.key, "fp32")
    if target.exists() and not force:
        proto = onnx.load(str(target))
        assert_contract(proto, contract_path(spec.key))
        progress(f"fp32 graph: cached and contract-valid ({target.name})")
        return target, False

    progress(f"fp32 graph: exporting {target.name}")
    from mdv6.models.rtdetr import build_deployed_model

    checkpoint = paths.checkpoints_dir() / spec.filename
    model = build_deployed_model(spec.key, checkpoint)
    export_onnx(
        model,
        target,
        precision="fp32",
        transform=InputTransform(),
        input_size=spec.input_size,
    )
    proto = onnx.load(str(target))
    contract = assert_contract(proto, contract_path(spec.key))
    sidecar = target.with_name(target.stem + ".contract.json")
    sidecar.write_text(to_json(contract), encoding="utf-8")
    progress(f"fp32 graph: contract passed ({contract['node_count']} nodes)")
    return target, True


def _ensure_fp16(
    spec: ModelSpec, artifacts: Path, force: bool, progress: Callable[[str], None]
) -> tuple[Path, bool]:
    target = artifacts / artifact_name(spec.key, "fp16")
    if target.exists() and not force:
        progress(f"fp16 graph: cached ({target.name})")
        return target, False
    progress(f"fp16 graph: exporting {target.name}")
    from mdv6.models.rtdetr import build_deployed_model

    model = build_deployed_model(spec.key, paths.checkpoints_dir() / spec.filename)
    export_onnx(
        model,
        target,
        precision="fp16",
        transform=InputTransform(),
        input_size=spec.input_size,
    )
    proto = onnx.load(str(target))
    sidecar = target.with_name(target.stem + ".contract.json")
    sidecar.write_text(to_json(capture(proto)), encoding="utf-8")
    progress(f"fp16 graph: {len(proto.graph.node)} nodes")
    return target, True


def _ensure_quantized(
    spec: ModelSpec,
    base: Path,
    artifacts: Path,
    force: bool,
    progress: Callable[[str], None],
) -> tuple[Path, bool]:
    target = artifacts / f"{spec.key}_{H_C.name}_int8_raw.onnx"
    if target.exists() and not force:
        progress(f"int8 raw graph: cached ({target.name})")
        return target, False
    progress(f"int8 raw graph: quantizing with {H_C.name} (bundled scales)")
    result = quantize(
        model_key=spec.key,
        scheme=H_C,
        base_path=base,
        output=target,
        scales="bundled",
    )
    progress(f"int8 raw graph: {result.nodes} nodes, {result.quantize} Q, {result.dequantize} DQ")
    return target, True


def _ensure_formatted(
    spec: ModelSpec,
    raw: Path,
    artifacts: Path,
    force: bool,
    progress: Callable[[str], None],
) -> tuple[Path, bool]:
    target = artifacts / f"{spec.key}_{H_C.name}_int8_det.onnx"
    if target.exists() and not force:
        progress(f"det graph: cached ({target.name})")
        return target, False
    progress(f"det graph: formatting {raw.name}")
    result = format_graph(raw, "det", output=target)
    progress(f"det graph: {result.nodes} nodes, output det [1,300,6]")
    return target, True


def build_model(
    model_key: str,
    *,
    precision: str,
    workspace_mib: int = 2048,
    force: bool = False,
    output: Path | None = None,
    docker: bool | None = None,
    image: str = DEFAULT_IMAGE,
    device: int | None = None,
    profile: bool = True,
    blocks: int = 5,
    progress: Callable[[str], None] | None = None,
) -> BuildResult:
    """Run the pipeline for one model/precision and return what was built.

    Args:
        model_key: Registry key.
        precision: ``int8`` or ``fp16``.
        workspace_mib: TensorRT workspace pool.
        force: Rebuild every stage even when the artifact exists.
        output: Engine destination; defaults next to the other artifacts.
        docker: See :func:`mdv6.trt.runtime.run_trtexec`.
        image: Pinned TensorRT image.
        device: CUDA device index.
        profile: Measure latency after the build and store it in the sidecar.
        blocks: Timing blocks when profiling.
        progress: Optional line reporter.

    Returns:
        A :class:`BuildResult`.
    """
    say = _say(progress)
    spec = get_spec(model_key)
    require_implemented(spec)
    if precision not in {"int8", "fp16"}:
        raise UsageError(f"unsupported precision {precision!r}")

    steps: list[str] = []
    checkpoint = _ensure_checkpoint(spec, say)
    artifacts = paths.ensure_dir(paths.artifacts_root())

    if precision == "int8":
        base, built = _ensure_fp32(spec, artifacts, force, say)
        if built:
            steps.append("export")
        raw_path, built = _ensure_quantized(spec, base, artifacts, force, say)
        if built:
            steps.append("quantize")
        onnx_path, built = _ensure_formatted(spec, raw_path, artifacts, force, say)
        if built:
            steps.append("format")
    else:
        onnx_path, built = _ensure_fp16(spec, artifacts, force, say)
        if built:
            steps.append("export")

    target = output or artifacts / engine_name(spec.key, precision, H_C.name)
    engine = build_engine(
        onnx_path,
        precision=precision,
        workspace_mib=workspace_mib,
        output=target,
        docker=docker,
        image=image,
        device=device,
        progress=say,
    )
    steps.append("engine")

    timing = None
    if profile:
        say(f"profiling: {blocks} blocks x 1000 iterations (GPU Compute Time median)")
        timings = time_engines(
            [engine.engine],
            blocks=blocks,
            docker=docker,
            image=image,
            device=device,
            progress=say,
        )
        timing = timings[engine.engine]
        set_profile(engine.engine, timing.as_dict(blocks))
        steps.append("profile")
        say(
            f"latency: median {timing.median_ms:.6f} ms "
            f"(min {timing.min_ms:.6f}, max {timing.max_ms:.6f}, CoV {timing.cov:.2%})"
        )

    return BuildResult(
        model=spec.key,
        precision=precision,
        checkpoint=checkpoint,
        onnx=onnx_path,
        engine=engine,
        timing=timing,
        steps_built=steps,
    )
