"""Tests for error types and their exit-code contract."""

from __future__ import annotations

import pytest

from mdv6.errors import (
    DownloadError,
    ExitCode,
    Mdv6Error,
    NotImplementedYet,
    UnknownModelError,
    UnknownSchemeError,
    UsageError,
    VerificationError,
    stage_stub,
)


def test_exit_codes_are_distinct_and_stable() -> None:
    assert ExitCode.OK.value == 0
    assert ExitCode.ERROR.value == 1
    assert ExitCode.USAGE.value == 2
    assert ExitCode.VERIFICATION.value == 3
    assert ExitCode.NETWORK.value == 4
    assert ExitCode.NOT_IMPLEMENTED.value == 5


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (UsageError("x"), ExitCode.USAGE),
        (VerificationError("x"), ExitCode.VERIFICATION),
        (DownloadError("x"), ExitCode.NETWORK),
        (NotImplementedYet("x"), ExitCode.NOT_IMPLEMENTED),
        (Mdv6Error("x"), ExitCode.ERROR),
    ],
)
def test_error_to_exit_code_mapping(error: Mdv6Error, code: ExitCode) -> None:
    assert error.exit_code == code


def test_stage_stub_is_also_not_implemented_error() -> None:
    exc = stage_stub("export", stage=2)
    assert isinstance(exc, NotImplementedError)
    assert isinstance(exc, Mdv6Error)
    assert exc.exit_code == ExitCode.NOT_IMPLEMENTED
    assert "export" in str(exc) and "stage 2" in str(exc)


def test_unknown_model_lists_choices() -> None:
    exc = UnknownModelError("nope", ["a", "b"])
    assert "nope" in str(exc)
    assert "a, b" in str(exc)
    assert exc.exit_code == ExitCode.USAGE


def test_unknown_scheme_lists_choices() -> None:
    exc = UnknownSchemeError("nope", ["h_c"])
    assert "h_c" in str(exc)
    assert exc.exit_code == ExitCode.USAGE
