"""YOLOv9 placeholder tests: honest failures, not tracebacks.

YOLOv10 is no longer a placeholder (see tests/test_yolov10.py); its
``mdv6.models.yolov10`` module is a lazy dispatch to the AGPL package.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mdv6.errors import UsageError
from mdv6.models import yolov9, yolov10


def test_yolov9_placeholder_build_names_the_blockers() -> None:
    with pytest.raises(NotImplementedError) as excinfo:
        yolov9.build()
    message = str(excinfo.value)
    assert "yolov9" in message.lower()
    assert "not supported in v1" in message
    assert "no PyTorch source graph" in message
    assert "output contract" in message
    assert yolov9.FAMILY == "yolov9"


def test_yolov9_placeholder_accepts_arguments_so_callers_get_the_reason() -> None:
    with pytest.raises(NotImplementedError, match="MD5-only"):
        yolov9.build("checkpoint", precision="int8", arbitrary=True)


def test_yolov10_dispatch_is_lazy_and_names_the_checkpoint() -> None:
    assert yolov10.FAMILY == "yolov10"
    with pytest.raises(UsageError, match="checkpoint not cached"):
        yolov10.export_yolov10_c(
            Path("/nonexistent/MDV6-yolov10-c.pt"),
            Path("/tmp/out.onnx"),
            side=320,
            expected_sha256="0" * 64,
            expected_size=1,
        )
