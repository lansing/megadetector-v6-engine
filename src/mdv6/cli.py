"""Command-line interface.

Deliberately built on ``argparse`` alone: no click/typer, no interactive prompts.
Every subcommand is registered now, even the ones that are not implemented yet, so
downstream scripts and documentation can be written against the final surface.

Commands that are not implemented raise :class:`mdv6.errors.NotImplementedYet`, which
``main`` turns into a one-line message and exit code 5 — never a traceback.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from mdv6 import __version__
from mdv6.errors import ExitCode, Mdv6Error, UsageError, stage_stub
from mdv6.fetch import fetch_checkpoint
from mdv6.registry import ModelSpec, get_spec, model_keys, require_implemented

if TYPE_CHECKING:
    from mdv6.format.input import InputTransform

MODEL_CHOICES = model_keys()
SCHEME_CHOICES = ["h_c"]
EPILOG = """\
exit codes:
  0 success      1 unexpected error      2 usage error
  3 verification failed                  4 network failure
  5 registered but not implemented yet

pipeline status:
  implemented: fetch, export, verify, fetch-calib, quantize, format, engine, build, inspect
  ONNX vs engine parity and latency comparison are GPU scripts (see docs/engine.md)
"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the full argument parser, including unimplemented commands."""
    parser = argparse.ArgumentParser(
        prog="mdv6",
        description="Reproducible export of MegaDetector v6 to ONNX and TensorRT.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"mdv6 {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    fetch = sub.add_parser("fetch", help="download and verify a model checkpoint")
    _add_model(fetch)
    _add_cache_dir(fetch)
    fetch.add_argument("--force", action="store_true", help="re-download even if cached")
    fetch.set_defaults(handler=_cmd_fetch)

    fetch_calib = sub.add_parser(
        "fetch-calib", help="download and verify the committed calibration images"
    )
    _add_cache_dir(fetch_calib)
    fetch_calib.add_argument("--force", action="store_true", help="re-download even if cached")
    fetch_calib.set_defaults(handler=_cmd_fetch_calib)

    export = sub.add_parser("export", help="export a checkpoint to ONNX (canonical raw graph)")
    _add_model(export)
    export.add_argument("--precision", required=True, choices=["fp32", "fp16"])
    export.add_argument(
        "--side",
        type=int,
        choices=[320, 448, 640],
        default=None,
        help="square input side (yolov10 required; rtdetr defaults to 640)",
    )
    export.add_argument(
        "--input",
        default="uint8-nhwc",
        choices=["uint8-nhwc", "fp32-nchw"],
        help="input tensor preset (yolov10-c only; rtdetr ignores it)",
    )
    export.add_argument("-o", "--out", type=Path, default=None, help="output ONNX path (raw)")
    export.set_defaults(handler=_cmd_export)

    quantize = sub.add_parser("quantize", help="insert H_c QDQ quantization into an ONNX graph")
    _add_model(quantize)
    quantize.add_argument(
        "--precision",
        default=None,
        choices=["fp16", "int8"],
        help="yolov10-c: precision to convert to (required)",
    )
    quantize.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="source ONNX (yolov10-c; rtdetr uses the fp32 artifact)",
    )
    quantize.add_argument("--scheme", default="h_c", choices=SCHEME_CHOICES)
    quantize.add_argument(
        "--scales",
        default="bundled",
        choices=["bundled", "recompute"],
        help="bundled: committed scales (default); recompute: from the calibration set",
    )
    quantize.add_argument("--calib-dir", type=Path, default=None)
    quantize.add_argument(
        "--side",
        type=int,
        choices=[320, 448, 640],
        default=None,
        help="rtdetr: base graph side (defaults to 640; non-640 recomputes scales)",
    )
    quantize.add_argument(
        "--quant-profile",
        default="blanket",
        choices=["conv", "blanket"],
        help="yolov10-c int8: blanket (Conv+Add+MaxPool, default) or conv (Conv only)",
    )
    quantize.add_argument("-o", "--out", type=Path, default=None, help="output ONNX path")
    quantize.set_defaults(handler=_cmd_quantize)

    format_parser = sub.add_parser(
        "format", help="convert a raw ONNX graph to det/v9, or wrap its input"
    )
    format_parser.add_argument("--onnx", type=Path, required=True, metavar="PATH")
    format_parser.add_argument(
        "--format",
        choices=["raw", "det", "v9"],
        default=None,
        help="output contract; raw only wraps the input (required unless --frigate)",
    )
    _add_input_flags(format_parser)
    format_parser.add_argument(
        "--family",
        default="auto",
        choices=["auto", "rtdetr", "yolov9", "yolov10"],
        help="graph family; auto identifies by IO signature (default)",
    )
    format_parser.add_argument("-o", "--out", type=Path, default=None, help="output ONNX path")
    format_parser.set_defaults(handler=_cmd_format)

    engine = sub.add_parser("engine", help="build a TensorRT engine from an ONNX graph")
    engine.add_argument("--onnx", type=Path, required=True, metavar="PATH")
    engine.add_argument("--precision", required=True, choices=["int8", "fp16"])
    engine.add_argument("--workspace-mib", type=int, default=2048)
    engine.add_argument("--device", type=int, default=None, help="CUDA device index")
    engine.add_argument("--image", default=None, help="override the pinned TensorRT image")
    _add_docker_flag(engine)
    engine.add_argument("--profile", action="store_true", help="time the engine after building")
    engine.add_argument("--blocks", type=int, default=5)
    engine.add_argument("-o", "--out", type=Path, default=None, help="output engine path")
    engine.set_defaults(handler=_cmd_engine)

    build = sub.add_parser("build", help="run fetch -> export -> quantize -> format -> engine")
    _add_model(build)
    build.add_argument("--precision", required=True, choices=["int8", "fp16"])
    _add_input_flags(build)
    build.add_argument("--force", action="store_true", help="rebuild stages that appear current")
    build.add_argument("--workspace-mib", type=int, default=2048)
    build.add_argument("--device", type=int, default=None, help="CUDA device index")
    build.add_argument("--image", default=None, help="override the pinned TensorRT image")
    _add_docker_flag(build)
    profile_group = build.add_mutually_exclusive_group()
    profile_group.add_argument(
        "--profile",
        dest="profile",
        action="store_true",
        default=True,
        help="measure latency after building (default)",
    )
    profile_group.add_argument(
        "--no-profile", dest="profile", action="store_false", help="skip latency measurement"
    )
    build.add_argument("--blocks", type=int, default=5)
    build.add_argument("-o", "--out", type=Path, default=None, help="output engine path")
    build.set_defaults(handler=_cmd_build)

    inspect = sub.add_parser("inspect", help="layer / quantization audit of an ONNX or engine file")
    target = inspect.add_mutually_exclusive_group(required=True)
    target.add_argument("--onnx", type=Path, metavar="PATH")
    target.add_argument("--engine", type=Path, metavar="PATH")
    inspect.set_defaults(handler=_cmd_inspect)

    verify = sub.add_parser("verify", help="numeric parity check between model implementations")
    verify.add_argument("--onnx", type=Path, required=True, metavar="PATH")
    verify.add_argument("--engine", type=Path, default=None, metavar="PATH")
    verify.add_argument("--model", choices=MODEL_CHOICES, default=None)
    verify.add_argument(
        "--image-dir", type=Path, default=None, metavar="DIR", help="directory of real images"
    )
    verify.add_argument("--images", type=int, default=10)
    verify.add_argument("--confidence", type=float, default=0.25)
    verify.set_defaults(handler=_cmd_verify)

    return parser


def _add_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, metavar="MODEL")


def _add_input_flags(parser: argparse.ArgumentParser) -> None:
    """In-graph input preprocessing flags shared by ``format`` and ``build``."""
    parser.add_argument(
        "--input-uint8",
        action="store_true",
        help="input uint8; cast to float and divide by 255 inside the graph",
    )
    parser.add_argument(
        "--input-nhwc",
        action="store_true",
        help="input [1,640,640,3]; transpose to NCHW inside the graph",
    )
    parser.add_argument(
        "--frigate",
        action="store_true",
        help="preset: --input-uint8 --input-nhwc with v9 output",
    )


def _add_docker_flag(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--docker",
        dest="docker",
        action="store_true",
        default=None,
        help="force trtexec to run in the pinned TensorRT container",
    )
    group.add_argument(
        "--no-docker",
        dest="docker",
        action="store_false",
        help="force the host trtexec binary",
    )


def _add_cache_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="cache root (default: $MDV6_CACHE_DIR or ~/.cache/mdv6)",
    )


def _cmd_fetch(args: argparse.Namespace) -> int:
    spec = get_spec(args.model)
    require_implemented(spec)
    result = fetch_checkpoint(spec, cache_dir=args.cache_dir, force=args.force)
    state = "verified" if result.downloaded else "already cached"
    print(f"{state}: {result.path} ({result.size_bytes} bytes, sha256 {result.sha256})")
    return int(ExitCode.OK)


def _cmd_fetch_calib(args: argparse.Namespace) -> int:
    from mdv6.calib import load_manifest
    from mdv6.fetch import fetch_calibration_image
    from mdv6.paths import calib_dir

    entries = load_manifest()
    root = calib_dir(args.cache_dir)
    total = 0
    for index, entry in enumerate(entries, start=1):
        path = fetch_calibration_image(
            entry, cache_dir=args.cache_dir, force=args.force, stream=sys.stderr
        )
        total += path.stat().st_size
        print(f"[{index}/{len(entries)}] {entry.lila_path} -> {path}")
    print(
        f"calibration set verified: {len(entries)} images, {total / 1024 / 1024:.1f} MiB in {root}"
    )
    return int(ExitCode.OK)


def _cmd_export(args: argparse.Namespace) -> int:
    # Validate the request before importing any optional dependency, so a
    # bare Apache install reports usage errors instead of ModuleNotFoundError.
    spec = get_spec(args.model)
    require_implemented(spec)
    if spec.family == "yolov10":
        return _cmd_export_yolov10(args, spec)
    if spec.family != "rtdetr":
        raise stage_stub(f"export for the {spec.family} family", stage=5)

    import onnx

    from mdv6 import paths
    from mdv6.export.contract import assert_contract, capture, contract_path, to_json
    from mdv6.export.torch2onnx import artifact_name, export_onnx, sha256_file
    from mdv6.models.rtdetr import build_deployed_model

    checkpoint = paths.checkpoints_dir() / spec.filename
    if not checkpoint.exists():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model {spec.key}' first"
        )

    side = args.side or spec.input_size
    if side not in (320, 448, 640):
        raise UsageError(f"rtdetr export requires --side 320|448|640; got {side}")
    if args.out is None and side != spec.input_size:
        output = (
            paths.ensure_dir(paths.artifacts_root())
            / f"{spec.key}_{args.precision}_base_{side}.onnx"
        )
    else:
        output = args.out or (
            paths.ensure_dir(paths.artifacts_root()) / artifact_name(spec.key, args.precision)
        )
    model = build_deployed_model(spec.key, checkpoint, input_size=side)
    export_onnx(model, output, precision=args.precision, input_size=side)

    proto = onnx.load(str(output))
    if args.precision == "fp32" and side == spec.input_size:
        contract = assert_contract(proto, contract_path(spec.key))
        verdict = f"contract: {contract['node_count']} nodes, matches reference"
    else:
        contract = capture(proto)
        if args.precision == "fp16":
            verdict = (
                f"contract: {contract['node_count']} nodes "
                "(fp16; the reference gate applies to the fp32 graph)"
            )
        else:
            verdict = (
                f"contract: {contract['node_count']} nodes "
                f"(fp32 at side {side}; the reference gate applies to the 640 graph)"
            )
    sidecar = output.with_name(output.stem + ".contract.json")
    sidecar.write_text(to_json(contract), encoding="utf-8")

    print(f"wrote {output}")
    print(f"sha256: {sha256_file(output)}")
    print(verdict)
    print(f"contract: {sidecar}")
    return int(ExitCode.OK)


def _cmd_export_yolov10(args: argparse.Namespace, spec: ModelSpec) -> int:
    """FP32 static export of ``MDV6-yolov10-c`` via the AGPL distribution."""
    if args.precision != "fp32":
        raise UsageError(
            f"yolov10-c export supports fp32 only, not {args.precision!r}; "
            "fp16/int8 are separate, later work (see docs/yolov10.md)"
        )
    if args.side is None or args.side not in spec.sides:
        sides = ", ".join(str(s) for s in spec.sides)
        raise UsageError(f"yolov10-c export requires --side {sides}; got {args.side}")

    from mdv6 import paths
    from mdv6.fetch import sha256_file
    from mdv6.models import yolov10 as yolov10_models

    exporter = {
        "yolov10-c": yolov10_models.export_yolov10_c,
        "yolov10-e": yolov10_models.export_yolov10_e,
    }.get(spec.key)
    if exporter is None:
        raise UsageError(f"no FP32 export preset for {spec.key}")

    checkpoint = paths.checkpoints_dir() / spec.filename
    if not checkpoint.exists():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model {spec.key}' first"
        )
    output = args.out or (
        paths.ensure_dir(paths.artifacts_root())
        / _yolov10_artifact_name(spec.key, args.side, input_mode=args.input)
    )
    try:
        from mdv6_yolov10.exporter import require_ultralytics

        require_ultralytics()
        exporter(
            checkpoint,
            output,
            side=args.side,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
            input_mode=args.input,
        )
    except ModuleNotFoundError as exc:
        raise UsageError(
            "YOLOv10 export needs the AGPL mdv6-yolov10 distribution: "
            "install it with 'pip install mdv6-yolov10' or, from this "
            "repository, 'uv pip install -e ./yolov10' and re-run"
        ) from exc

    # The exporter validated the staged graph and wrote the sidecar before
    # promotion; this reopen is for reporting only.
    import onnx
    from mdv6_yolov10.validate import validate_yolov10_graph

    proto = onnx.load(str(output), load_external_data=False)
    summary = validate_yolov10_graph(proto, side=args.side, input_mode=args.input)
    print(f"wrote {output}")
    print(f"sha256: {sha256_file(output)}")
    print(
        f"contract: {summary['input']['dtype']} {summary['input']['shape']} -> "
        f"{summary['output']['dtype']} {summary['output']['shape']}, "
        f"opset {summary['opset']}, {summary['node_count']} nodes, "
        f"{summary['initializer_count']} initializers"
    )
    print(f"contract: {output.with_name(output.stem + '.contract.json')}")
    return int(ExitCode.OK)


def _yolov10_artifact_name(model_key: str, side: int, *, input_mode: str = "uint8-nhwc") -> str:
    """Default FP32 artifact filename (plan §6.1), without the AGPL package."""
    return f"mdv6-{model_key}_fp32_{input_mode}_det_{side}.onnx"


def _cmd_quantize(args: argparse.Namespace) -> int:
    from mdv6 import paths
    from mdv6.errors import UsageError
    from mdv6.export.torch2onnx import artifact_name
    from mdv6.quant.pipeline import quantize
    from mdv6.quant.scheme import get_scheme

    spec = get_spec(args.model)
    require_implemented(spec)
    if spec.family == "yolov10":
        return _cmd_quantize_yolov10(args, spec)
    if spec.family != "rtdetr":
        raise stage_stub(f"quantize for the {spec.family} family", stage=5)
    scheme = get_scheme(args.scheme)

    side = getattr(args, "side", None) or spec.input_size
    if side not in (320, 448, 640):
        raise UsageError(f"rtdetr quantize requires --side 320|448|640; got {side}")
    if side == spec.input_size:
        base_path = paths.artifacts_root() / artifact_name(spec.key, "fp32")
    else:
        base_path = paths.artifacts_root() / f"{spec.key}_fp32_base_{side}.onnx"
    if not base_path.exists():
        raise UsageError(
            f"base ONNX not found at {base_path}; run "
            f"'mdv6 export --model {spec.key} --precision fp32 --side {side}' first"
        )
    # Bundled scales are measured on the 640 base graph only.
    effective_scales = args.scales if side == spec.input_size else "recompute"
    if effective_scales != args.scales:
        print(f"  note: bundled scales are 640-only; recomputing for side {side}")
    mode = "custom" if args.calib_dir is not None else effective_scales
    if args.out is None and side != spec.input_size:
        output = (
            paths.ensure_dir(paths.artifacts_root())
            / f"{spec.key}_{scheme.name}_int8_raw_{side}.onnx"
        )
    else:
        output = args.out or (
            paths.ensure_dir(paths.artifacts_root()) / f"{spec.key}_{scheme.name}_int8_raw.onnx"
        )

    result = quantize(
        model_key=spec.key,
        scheme=scheme,
        base_path=base_path,
        output=output,
        scales=mode,
        calib_dir=args.calib_dir,
        progress=lambda line: print(f"  {line}"),
        input_size=side,
    )
    print(f"wrote {result.output}")
    print(
        f"structure: {result.nodes} nodes, {result.quantize} Q, "
        f"{result.dequantize} DQ (raw outputs; run 'mdv6 format' for det/v9)"
    )
    print(
        f"scales: {result.scales_kind}, {result.activation_edges} activation edges, "
        f"{result.weights} weights"
    )
    if result.deviations:
        print(
            f"deviation vs bundled: max {result.max_deviation:.2%} over "
            f"{len(result.deviations)} tensors"
        )
        for name, value in result.deviations[:5]:
            print(f"  {value:8.2%}  {name}")
    print(f"sidecar: {result.sidecar}")
    return int(ExitCode.OK)


def _format_request(
    args: argparse.Namespace, *, default: str | None = None
) -> tuple[str, InputTransform]:
    """Resolve ``--format``/``--frigate``/``--input-*`` into a format and transform."""
    from mdv6.format.input import InputTransform

    uint8 = bool(args.input_uint8) or bool(args.frigate)
    nhwc = bool(args.input_nhwc) or bool(args.frigate)
    format_name = getattr(args, "format", None)
    if args.frigate:
        if format_name not in (None, "v9"):
            raise UsageError("--frigate implies --format v9; drop the explicit --format")
        format_name = "v9"
    if format_name is None:
        if default is None:
            raise UsageError("--format is required unless --frigate is given")
        format_name = default
    transform = InputTransform(uint8=uint8, nhwc=nhwc)
    if format_name == "raw" and not transform.enabled:
        raise UsageError("--format raw needs --input-uint8 and/or --input-nhwc")
    return str(format_name), transform


def _cmd_format(args: argparse.Namespace) -> int:
    from mdv6.format.pipeline import format_graph

    format_name, transform = _format_request(args)
    result = format_graph(
        args.onnx,
        format_name,
        output=args.out,
        family=args.family,
        transform=transform,
        progress=lambda line: print(f"  {line}"),
    )
    print(f"wrote {result.output}")
    print(f"family: {result.family}  format: {result.format_name}  dtype: {result.dtype}")
    print(f"input: {result.input_dtype} {result.input_shape}")
    print(f"structure: {result.nodes} nodes, {result.quantize} Q, {result.dequantize} DQ")
    print(f"sidecar: {result.sidecar}")
    return int(ExitCode.OK)


def _cmd_engine(args: argparse.Namespace) -> int:
    from mdv6.trt.build import build_engine
    from mdv6.trt.profile import time_engines
    from mdv6.trt.runtime import DEFAULT_IMAGE
    from mdv6.trt.sidecar import set_profile

    result = build_engine(
        args.onnx,
        precision=args.precision,
        workspace_mib=args.workspace_mib,
        output=args.out,
        docker=args.docker,
        image=args.image or DEFAULT_IMAGE,
        device=args.device,
        progress=lambda line: print(line),
    )
    print(f"engine: {result.engine}")
    print(f"sha256: {result.sha256}  size: {result.size_bytes} bytes")
    print(f"TensorRT: {result.trt_version}  GPU: {result.gpu_name} (SM {result.sm})")
    print(f"sidecar: {result.sidecar}")
    if args.profile:
        timings = time_engines(
            [result.engine],
            blocks=args.blocks,
            docker=args.docker,
            image=args.image or DEFAULT_IMAGE,
            device=args.device,
            progress=lambda line: print(line),
        )
        timing = timings[result.engine]
        set_profile(result.engine, timing.as_dict(args.blocks))
        print(
            f"latency: median {timing.median_ms:.6f} ms (min {timing.min_ms:.6f}, "
            f"max {timing.max_ms:.6f}, CoV {timing.cov:.2%})"
        )
    return int(ExitCode.OK)


def _cmd_build(args: argparse.Namespace) -> int:
    from mdv6.build import build_model
    from mdv6.trt.runtime import DEFAULT_IMAGE

    spec = get_spec(args.model)
    require_implemented(spec)
    if spec.family != "rtdetr":
        raise stage_stub(f"build for the {spec.family} family", stage=5)

    format_name, transform = _format_request(args, default="det")
    result = build_model(
        args.model,
        precision=args.precision,
        workspace_mib=args.workspace_mib,
        force=args.force,
        output=args.out,
        docker=args.docker,
        image=args.image or DEFAULT_IMAGE,
        device=args.device,
        profile=args.profile,
        blocks=args.blocks,
        format_name=format_name,
        transform=transform,
        progress=lambda line: print(line),
    )
    print(f"steps: {', '.join(result.steps_built)}")
    print(f"engine: {result.engine.engine}")
    print(f"sha256: {result.engine.sha256}  size: {result.engine.size_bytes} bytes")
    print(
        f"TensorRT: {result.engine.trt_version}  GPU: {result.engine.gpu_name} "
        f"(SM {result.engine.sm})  workspace: {result.engine.workspace_mib} MiB"
    )
    print(f"sidecar: {result.engine.sidecar}")
    if result.timing is not None:
        print(
            f"latency: median {result.timing.median_ms:.6f} ms "
            f"(CoV {result.timing.cov:.2%}, {args.blocks} blocks)"
        )
    return int(ExitCode.OK)


def _cmd_inspect(args: argparse.Namespace) -> int:
    import onnx

    from mdv6.trt.layers import audit_engine, audit_onnx
    from mdv6.trt.sidecar import layers_path, verify_engine

    if args.onnx is not None:
        if not args.onnx.exists():
            raise UsageError(f"file not found: {args.onnx}")
        audit = audit_onnx(onnx.load(str(args.onnx)))
        print(f"onnx: {args.onnx}")
        print(audit.render())
        return (
            int(ExitCode.OK) if not audit.excluded_path_quantizers else int(ExitCode.VERIFICATION)
        )

    engine = args.engine
    payload, warnings = verify_engine(engine)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    host = payload.get("host", {})
    build = payload.get("build", {})
    print(f"engine: {engine}")
    print(
        f"built: {build.get('started_at')}  tool: {build.get('tool')}  "
        f"image: {build.get('container_image')}"
    )
    print(
        f"host: {host.get('gpu_name')} (SM {host.get('sm')}), driver {host.get('driver_version')}, "
        f"TensorRT {host.get('trt_version')}"
    )
    print(
        f"graph: {payload.get('onnx', {}).get('file')} "
        f"sha256 {str(payload.get('onnx', {}).get('sha256'))[:16]}…  "
        f"workspace {build.get('workspace_mib')} MiB"
    )
    recorded_layers = build.get("layers")
    info = engine.parent / recorded_layers if recorded_layers else layers_path(engine)
    if not info.exists():
        raise UsageError(f"layer info missing: {info}; rebuild the engine with 'mdv6 engine'")
    print(audit_engine(info).render())
    profile = payload.get("profile")
    if profile:
        print(
            f"latency: median {profile.get('median_ms')} ms over {profile.get('blocks')} blocks "
            f"(CoV {float(profile.get('cov', 0)):.2%})"
        )
    return int(ExitCode.OK)


def _cmd_verify(args: argparse.Namespace) -> int:
    from mdv6 import paths
    from mdv6.errors import UsageError
    from mdv6.models.rtdetr import build_deployed_model
    from mdv6.parity import format_report, run_parity

    if args.engine is not None:
        raise UsageError(
            "ONNX vs engine parity is a GPU script, not a pipeline stage; run "
            "scripts/eval_engine_accuracy.py --engine ENGINE --onnx ONNX "
            "--images-list LIST --labels-dir DIR, or scripts/compare_latency.py "
            "for timing"
        )
    if args.image_dir is None:
        raise UsageError(
            "--image-dir is required: pass a directory of real images "
            "(the committed calibration cache lands in stage 3)"
        )
    model_key = args.model or _model_from_filename(args.onnx.name)
    if model_key is None:
        raise UsageError(
            "cannot infer the model from the ONNX filename; pass --model rtdetr-c|rtdetr-e"
        )
    spec = get_spec(model_key)
    require_implemented(spec)
    if spec.family != "rtdetr":
        raise stage_stub(f"verify for the {spec.family} family", stage=5)

    checkpoint = paths.checkpoints_dir() / spec.filename
    if not checkpoint.exists():
        raise UsageError(
            f"checkpoint not cached: {checkpoint}; run 'mdv6 fetch --model {spec.key}' first"
        )
    images = _collect_images(args.image_dir, args.images)
    side = _graph_input_side(args.onnx)
    model = build_deployed_model(spec.key, checkpoint, input_size=side)
    report = run_parity(model, args.onnx, images, confidence=args.confidence, input_size=side)
    print(format_report(report))
    return int(ExitCode.OK) if report.ok else int(ExitCode.VERIFICATION)


def _graph_input_side(onnx_path: Path) -> int:
    """Square input side of a static graph, from its NCHW or NHWC input."""
    import onnx

    model = onnx.load(str(onnx_path))
    if len(model.graph.input) != 1:
        raise UsageError(f"{onnx_path.name}: expected one graph input")
    dims = [dim.dim_value for dim in model.graph.input[0].type.tensor_type.shape.dim]
    if len(dims) != 4 or dims[0] != 1:
        raise UsageError(f"{onnx_path.name}: expected a static [1, ...] input, got {dims}")
    if dims[1] == 3 and dims[2] == dims[3]:
        side = dims[2]  # NCHW
    elif dims[3] == 3 and dims[1] == dims[2]:
        side = dims[1]  # NHWC
    else:
        raise UsageError(f"{onnx_path.name}: unrecognised input shape {dims}")
    if side not in (320, 448, 640):
        raise UsageError(f"{onnx_path.name}: unsupported input side {side}")
    return int(side)


def _model_from_filename(name: str) -> str | None:
    for key in MODEL_CHOICES:
        if key in name:
            return key
    return None


def _collect_images(directory: Path, limit: int) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    if directory.is_file():
        return [directory]
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in suffixes)
    if not images:
        raise UsageError(f"no images found in {directory}")
    return images[:limit]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        handler = args.handler
        code: int = handler(args)
    except Mdv6Error as exc:
        print(f"mdv6: error: {exc}", file=sys.stderr)
        return int(exc.exit_code)
    except KeyboardInterrupt:
        print("mdv6: interrupted", file=sys.stderr)
        return 130
    return code


def _cmd_quantize_yolov10(args: argparse.Namespace, spec: ModelSpec) -> int:
    """FP16/INT8 conversion of a yolov10-c FP32 export."""
    from mdv6.fetch import sha256_file
    from mdv6.quant.yolov10 import convert_to_fp16, quantize_int8, quantized_name

    if args.precision is None:
        raise UsageError("yolov10-c quantize requires --precision fp16|int8")
    if args.onnx is None:
        raise UsageError("yolov10-c quantize requires --onnx PATH (the fp32 export)")
    source = args.onnx
    if not source.is_file():
        raise UsageError(f"source ONNX not found: {source}")
    output = args.out or quantized_name(source, args.precision)
    if output.resolve() == source.resolve():
        raise UsageError("output path must differ from the source graph")
    if args.precision == "fp16":
        convert_to_fp16(source, output)
        print(f"wrote {output} (fp16, graph I/O preserved)")
    else:
        # The graph is the contract: renamed exports are fine, and a
        # filename that disagrees with the graph must not steer the
        # calibration reader.
        side, input_mode = _yolov10_variant_from_graph(source)
        if getattr(args, "quant_profile", "blanket") == "conv":
            quantize_int8(
                source, output, side=side, input_mode=input_mode, calib_dir=args.calib_dir
            )
            print(f"wrote {output} (int8 QDQ, Conv only, {input_mode} {side})")
        else:
            try:
                from mdv6_yolov10.quant import quantize_yolov10_int8
            except ModuleNotFoundError as exc:
                raise UsageError(
                    "yolov10-c int8 blanket quantization needs the AGPL "
                    "mdv6-yolov10 distribution: install it with "
                    "'pip install mdv6-yolov10' or, from this repository, "
                    "'uv pip install -e ./yolov10' and re-run (or use "
                    "--quant-profile conv)"
                ) from exc
            quantize_yolov10_int8(
                source,
                output,
                side=side,
                input_mode=input_mode,
                calib_dir=args.calib_dir,
            )
            print(f"wrote {output} (int8 QDQ, blanket, {input_mode} {side})")
    print(f"sha256: {sha256_file(output)}")
    return int(ExitCode.OK)


def _yolov10_variant_from_graph(source: Path) -> tuple[int, str]:
    """Derive ``(side, input_mode)`` from the single graph input.

    ``uint8 [1, S, S, 3]`` is uint8-nhwc; ``float32 [1, 3, S, S]`` is
    fp32-nchw. Anything else (dynamic dims, other dtypes or layouts) is
    refused rather than guessed.
    """
    import onnx

    model = onnx.load(str(source), load_external_data=False)
    # Initializers sometimes also appear in graph.input; the contract is
    # the single non-initializer input.
    initializers = {t.name for t in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in initializers]
    if len(inputs) != 1:
        raise UsageError(f"expected one graph input in {source.name}, found {len(inputs)}")
    value = inputs[0].type.tensor_type
    dims = [dim.dim_value for dim in value.shape.dim]
    if len(dims) != 4 or any(d <= 0 for d in dims):
        raise UsageError(f"unsupported input signature {dims} in {source.name}")
    if (
        value.elem_type == onnx.TensorProto.UINT8
        and dims[0] == 1
        and dims[3] == 3
        and dims[1] == dims[2]
        and dims[1] in (320, 448, 640)
    ):
        return dims[1], "uint8-nhwc"
    if (
        value.elem_type == onnx.TensorProto.FLOAT
        and dims[0] == 1
        and dims[1] == 3
        and dims[2] == dims[3]
        and dims[2] in (320, 448, 640)
    ):
        return dims[2], "fp32-nchw"
    raise UsageError(
        f"unsupported input signature dtype={value.elem_type} dims={dims} in "
        f"{source.name}; expected uint8 [1,S,S,3] or float32 [1,3,S,S], S in 320/448/640"
    )
