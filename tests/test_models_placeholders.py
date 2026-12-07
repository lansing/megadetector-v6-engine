"""YOLOv9/v10 placeholder tests: honest failures, not tracebacks."""

from __future__ import annotations

import pytest

from mdv6.models import yolov9, yolov10


@pytest.mark.parametrize(
    ("module", "family"),
    [(yolov9, "yolov9"), (yolov10, "yolov10")],
)
def test_placeholder_build_names_the_blockers(module: object, family: str) -> None:
    with pytest.raises(NotImplementedError) as excinfo:
        module.build()  # type: ignore[attr-defined]
    message = str(excinfo.value)
    assert family in message.lower()
    assert "not supported in v1" in message
    assert "no PyTorch source graph" in message
    assert "output contract" in message
    assert family == module.FAMILY  # type: ignore[attr-defined]


def test_placeholders_accept_arguments_so_callers_get_the_reason() -> None:
    with pytest.raises(NotImplementedError, match="MD5-only"):
        yolov9.build("checkpoint", precision="int8", arbitrary=True)
    with pytest.raises(NotImplementedError, match="MD5-only"):
        yolov10.build(None)
