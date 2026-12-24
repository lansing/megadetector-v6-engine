"""RT-DETR matrix reuse is keyed on the source digest, not existence."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mdv6.export.torch2onnx import sha256_file


def _load_matrix_module() -> object:
    path = Path(__file__).parents[1] / "scripts" / "export_rtdetr_matrix.py"
    spec = importlib.util.spec_from_file_location("export_rtdetr_matrix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stub_format(module: object, calls: list[str]) -> None:
    """Replace format_graph with a sidecar-writing stub (pipeline's contract)."""

    def fake_format(
        source: Path, fmt: str, *, output: Path, transform: Any = None, family: Any = None
    ) -> None:
        calls.append(f"{fmt}:{output.name}")
        output.write_bytes(b"formatted")
        sidecar = output.with_name(output.name + ".json")
        sidecar.write_text(json.dumps({"input": {"sha256": sha256_file(source)}}), encoding="utf-8")

    module.format_graph = fake_format  # type: ignore[attr-defined]


def test_variant_reuses_only_current_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_matrix_module()
    calls: list[str] = []
    _stub_format(module, calls)
    raw = tmp_path / "raw.onnx"
    raw.write_bytes(b"raw-v1")
    det = tmp_path / "det.onnx"

    module._variant(raw, det, "det", "uint8-nhwc", force=False)  # type: ignore[attr-defined]
    module._variant(raw, det, "det", "uint8-nhwc", force=False)  # type: ignore[attr-defined]
    assert calls == ["det:det.onnx"], "second run must reuse the verified det"

    raw.write_bytes(b"raw-v2-changed")
    module._variant(raw, det, "det", "uint8-nhwc", force=False)  # type: ignore[attr-defined]
    assert calls == ["det:det.onnx", "det:det.onnx"], "changed source must regenerate"

    module._variant(raw, det, "det", "uint8-nhwc", force=True)  # type: ignore[attr-defined]
    assert len(calls) == 3, "--force must rebuild even a verified artifact"


def test_native_copy_reuses_only_byte_equal_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_matrix_module()
    raw = tmp_path / "raw.onnx"
    raw.write_bytes(b"raw-v1")
    native = tmp_path / "native.onnx"

    module._variant(raw, native, "native", "fp32-nchw", force=False)  # type: ignore[attr-defined]
    assert native.read_bytes() == b"raw-v1"
    raw.write_bytes(b"raw-v2")
    module._variant(raw, native, "native", "fp32-nchw", force=False)  # type: ignore[attr-defined]
    assert native.read_bytes() == b"raw-v2", "stale native copy must be refreshed"
