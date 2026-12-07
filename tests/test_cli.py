"""CLI surface tests: every command exists, stubs fail clearly, fetch is wired."""

from __future__ import annotations

import re

import pytest

from mdv6.cli import build_parser, main
from mdv6.errors import ExitCode
from mdv6.registry import model_keys

COMMANDS = [
    "fetch",
    "fetch-calib",
    "export",
    "quantize",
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


@pytest.mark.parametrize(
    ("argv", "stage"),
    [
        (["fetch-calib"], 3),
        (["export", "--model", "rtdetr-c", "--precision", "fp32", "--output", "det"], 3),
        (["quantize", "--model", "rtdetr-c"], 3),
        (["engine", "--onnx", "x.onnx", "--precision", "int8"], 4),
        (["build", "--model", "rtdetr-c", "--precision", "int8"], 4),
        (["inspect", "--onnx", "x.onnx"], 4),
    ],
)
def test_stubs_fail_with_one_line_message(
    argv: list[str], stage: int, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == ExitCode.NOT_IMPLEMENTED
    err = capsys.readouterr().err
    assert "not implemented yet" in err
    assert f"stage {stage}" in err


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
