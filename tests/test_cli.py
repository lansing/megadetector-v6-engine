"""CLI surface tests: every command exists, stubs fail clearly, fetch is wired."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mdv6.cli import _format_request, build_parser, main
from mdv6.errors import ExitCode, UsageError
from mdv6.registry import model_keys

COMMANDS = [
    "fetch",
    "fetch-calib",
    "export",
    "quantize",
    "format",
    "engine",
    "build",
    "inspect",
    "verify",
]


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for command in COMMANDS:
        assert command in out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert re.fullmatch(r"mdv6 \d+\.\d+\.\d+\n", capsys.readouterr().out)


def test_no_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == ExitCode.USAGE


def test_export_no_longer_advertises_det_or_v9() -> None:
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(
            ["export", "--model", "rtdetr-c", "--precision", "fp32", "--output", "det"]
        )
    assert excinfo.value.code == ExitCode.USAGE


def test_format_requires_onnx_and_format() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["format", "--format", "det"])
    assert excinfo.value.code == ExitCode.USAGE


def test_unimplemented_model_fails_clearly(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fetch", "--model", "yolov9-c"]) == ExitCode.NOT_IMPLEMENTED
    err = capsys.readouterr().err
    assert "yolov9-c" in err
    assert "not implemented in this build" in err
    assert "Traceback" not in err


def test_verify_without_images_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify", "--onnx", "rtdetr-c_fp32_base.onnx"]) == ExitCode.USAGE
    assert "--image-dir is required" in capsys.readouterr().err


def test_unknown_model_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["fetch", "--model", "no-such-model"])
    assert excinfo.value.code == ExitCode.USAGE
    assert "invalid choice" in capsys.readouterr().err


def test_fetch_requires_model() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["fetch"])
    assert excinfo.value.code == ExitCode.USAGE


def test_every_registered_model_is_accepted_by_the_parser() -> None:
    parser = build_parser()
    for key in model_keys():
        args = parser.parse_args(["fetch", "--model", key])
        assert args.model == key


# --- format/build input preprocessing flags ---------------------------------


def test_format_requires_a_format_or_frigate() -> None:
    args = build_parser().parse_args(["format", "--onnx", "graph.onnx"])
    with pytest.raises(UsageError, match="--format is required"):
        _format_request(args)


def test_frigate_preset_selects_v9_and_both_input_transforms() -> None:
    args = build_parser().parse_args(["format", "--onnx", "graph.onnx", "--frigate"])
    format_name, transform = _format_request(args)
    assert format_name == "v9"
    assert transform.uint8 is True
    assert transform.nhwc is True
    assert transform.suffix == "_uint8_nhwc"


def test_frigate_rejects_a_conflicting_format() -> None:
    args = build_parser().parse_args(
        ["format", "--onnx", "graph.onnx", "--frigate", "--format", "det"]
    )
    with pytest.raises(UsageError, match="implies --format v9"):
        _format_request(args)


def test_format_raw_requires_an_input_transform() -> None:
    args = build_parser().parse_args(["format", "--onnx", "graph.onnx", "--format", "raw"])
    with pytest.raises(UsageError, match="needs --input-uint8"):
        _format_request(args)


def test_build_defaults_to_det_without_frigate() -> None:
    args = build_parser().parse_args(["build", "--model", "rtdetr-c", "--precision", "fp16"])
    format_name, transform = _format_request(args, default="det")
    assert format_name == "det"
    assert transform.enabled is False


def test_build_frigate_preset() -> None:
    args = build_parser().parse_args(
        ["build", "--model", "rtdetr-c", "--precision", "int8", "--frigate"]
    )
    format_name, transform = _format_request(args, default="det")
    assert format_name == "v9"
    assert transform.uint8 is True
    assert transform.nhwc is True


def test_export_no_longer_accepts_input_transform_flags() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["export", "--model", "rtdetr-c", "--precision", "fp32", "--input-uint8"]
        )


def test_cli_format_frigate_writes_a_v9_uint8_nhwc_graph(tmp_path: Path) -> None:
    import onnx

    from mdv6 import paths

    raw = paths.artifacts_root() / "rtdetr-c_h_c_int8_raw.onnx"
    if not raw.exists():
        pytest.skip(f"artifact not built: {raw}")
    out = tmp_path / "frigate.onnx"
    assert main(["format", "--onnx", str(raw), "--frigate", "--out", str(out)]) == ExitCode.OK
    model = onnx.load(str(out))
    assert model.graph.output[0].name == "v9"
    value = model.graph.input[0]
    assert value.type.tensor_type.elem_type == onnx.TensorProto.UINT8
    assert [dim.dim_value for dim in value.type.tensor_type.shape.dim] == [1, 640, 640, 3]
    assert out.with_name(out.name + ".json").exists()
