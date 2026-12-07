"""Typed exceptions for ``mdv6``, each mapped to a stable process exit code.

The CLI never leaks a traceback for an expected failure: it catches :class:`Mdv6Error`,
prints ``mdv6: error: ...`` on stderr, and exits with ``exc.exit_code``. Unexpected
exceptions deliberately keep their traceback — they are bugs, not user errors.
"""

from __future__ import annotations

from enum import IntEnum
from typing import ClassVar


class ExitCode(IntEnum):
    """Stable process exit codes. Documented in the README and tested in CI."""

    OK = 0
    ERROR = 1
    USAGE = 2
    VERIFICATION = 3
    NETWORK = 4
    NOT_IMPLEMENTED = 5


class Mdv6Error(Exception):
    """Base class for every error ``mdv6`` reports to the user."""

    exit_code: ClassVar[ExitCode] = ExitCode.ERROR


class UsageError(Mdv6Error):
    """The request is well-formed for argparse but invalid for mdv6."""

    exit_code = ExitCode.USAGE


class UnknownModelError(UsageError):
    """The requested model is not in the registry."""

    def __init__(self, model: str, choices: list[str]) -> None:
        """Record the rejected key and the valid alternatives."""
        self.model = model
        self.choices = choices
        super().__init__(f"unknown model {model!r}; choose one of: {', '.join(choices)}")


class UnknownSchemeError(UsageError):
    """The requested quantization scheme is not registered."""

    def __init__(self, scheme: str, choices: list[str]) -> None:
        """Record the rejected scheme and the valid alternatives."""
        self.scheme = scheme
        self.choices = choices
        super().__init__(f"unknown scheme {scheme!r}; choose one of: {', '.join(choices)}")


class VerificationError(Mdv6Error):
    """An artifact did not match its committed contract (hash, size, structure)."""

    exit_code = ExitCode.VERIFICATION


class DownloadError(Mdv6Error):
    """A remote artifact could not be retrieved."""

    exit_code = ExitCode.NETWORK


class NotImplementedYet(Mdv6Error, NotImplementedError):
    """A registered capability that this stage of the port has not implemented yet."""

    exit_code = ExitCode.NOT_IMPLEMENTED


def stage_stub(feature: str, stage: int) -> NotImplementedYet:
    """Build the standard "not implemented yet" error for a pipeline feature.

    Args:
        feature: User-facing command or capability name, e.g. ``"export"``.
        stage: Production-plan stage that will implement it.

    Returns:
        An exception ready to be raised by a CLI stub.
    """
    return NotImplementedYet(
        f"{feature} is not implemented yet (production plan stage {stage}); "
        f"run 'mdv6 --help' to see what is available in this build"
    )
