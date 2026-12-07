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

from mdv6 import __version__
from mdv6.errors import ExitCode, Mdv6Error, stage_stub
from mdv6.fetch import fetch_checkpoint
from mdv6.registry import get_spec, model_keys, require_implemented

MODEL_CHOICES = model_keys()
SCHEME_CHOICES = ["h_c"]
EPILOG = """\
exit codes:
  0 success      1 unexpected error      2 usage error
  3 verification failed                  4 network failure
  5 registered but not implemented yet

stages (docs/planning/PRODUCTION-PLAN.md):
  1 fetch (implemented)    2 export / verify        3 quantize / fetch-calib
  4 engine / build / inspect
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
        "fetch-calib", help="download and verify the 100 committed calibration images"
    )
    _add_cache_dir(fetch_calib)
    fetch_calib.add_argument("--force", action="store_true", help="re-download even if cached")
    fetch_calib.set_defaults(handler=_cmd_fetch_calib)

    export = sub.add_parser("export", help="export a checkpoint to ONNX")
    _add_model(export)
    export.add_argument("--precision", required=True, choices=["fp32", "fp16"])
    export.add_argument(
        "--input-uint8", action="store_true", help="input dtype uint8, cast in graph"
    )
    export.add_argument(
        "--input-nhwc", action="store_true", help="input [1,640,640,3], permute in graph"
    )
    export.add_argument(
        "--input-denorm", action="store_true", help="accept 0-255 float, divide by 255 in graph"
    )
    export.add_argument("--output", choices=["raw", "det", "v9"], default="raw")
    export.add_argument("-o", "--out", type=Path, default=None, help="output ONNX path")
    export.set_defaults(handler=_cmd_export)

    quantize = sub.add_parser("quantize", help="insert H_c QDQ quantization into an ONNX graph")
    _add_model(quantize)
    quantize.add_argument("--scheme", default="h_c", choices=SCHEME_CHOICES)
    quantize.add_argument(
        "--scales",
        default="bundled",
        choices=["bundled", "recompute"],
        help="bundled: committed scales (default); recompute: from the calibration set",
    )
    quantize.add_argument("--calib-dir", type=Path, default=None)
    quantize.add_argument("-o", "--out", type=Path, default=None, help="output ONNX path")
    quantize.set_defaults(handler=_cmd_quantize)

    engine = sub.add_parser("engine", help="build a TensorRT engine from an ONNX graph")
    engine.add_argument("--onnx", type=Path, required=True, metavar="PATH")
    engine.add_argument("--precision", required=True, choices=["int8", "fp16"])
    engine.add_argument("--workspace-mib", type=int, default=2048)
    engine.add_argument("--docker", action="store_true", help="run trtexec in the pinned container")
    engine.add_argument("-o", "--out", type=Path, default=None, help="output engine path")
    engine.set_defaults(handler=_cmd_engine)

    build = sub.add_parser("build", help="run fetch -> export -> quantize -> engine")
    _add_model(build)
    build.add_argument("--precision", required=True, choices=["int8", "fp16"])
    build.add_argument("--force", action="store_true", help="rebuild stages that appear current")
    build.add_argument("--workspace-mib", type=int, default=2048)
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
    verify.add_argument("--images", type=int, default=10)
    verify.set_defaults(handler=_cmd_verify)

    return parser


def _add_model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, metavar="MODEL")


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
    raise stage_stub("fetch-calib", stage=3)


def _cmd_export(args: argparse.Namespace) -> int:
    raise stage_stub("export", stage=2)


def _cmd_quantize(args: argparse.Namespace) -> int:
    raise stage_stub("quantize", stage=3)


def _cmd_engine(args: argparse.Namespace) -> int:
    raise stage_stub("engine", stage=4)


def _cmd_build(args: argparse.Namespace) -> int:
    raise stage_stub("build", stage=4)


def _cmd_inspect(args: argparse.Namespace) -> int:
    raise stage_stub("inspect", stage=4)


def _cmd_verify(args: argparse.Namespace) -> int:
    raise stage_stub("verify", stage=2)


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
