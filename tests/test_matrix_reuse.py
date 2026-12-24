"""Matrix INT8 reuse is keyed on the stamped profile and source digest."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from mdv6.fetch import sha256_file


def _load_matrix_module() -> object:
    path = Path(__file__).parents[1] / "scripts" / "export_yolov10_matrix.py"
    spec = importlib.util.spec_from_file_location("export_yolov10_matrix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_graph(profile: str | None) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["out"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 320, 320, 3])],
        [helper.make_tensor_value_info("out", TensorProto.UINT8, [1, 320, 320, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    if profile is not None:
        entry = model.metadata_props.add()
        entry.key, entry.value = "mdv6.quant.profile", profile
    return model


def _run_matrix(
    module: object, tmp_path: Path, profile: str, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Run main() with export/quantize/format stubbed; return call log."""
    calls: list[str] = []

    def fake_export(checkpoint: object, output: Path, **kwargs: object) -> None:
        calls.append(f"export:{output.name}")
        output.write_bytes(b"fp32")

    def make_quantize(label: str) -> Callable[..., None]:
        def fake_quantize(source: Path, output: Path, **kwargs: object) -> None:
            calls.append(f"{label}:{output.name}")
            onnx.save(_tiny_graph(label), str(output))

        return fake_quantize

    def fake_format(source: Path, fmt: str, *, family: str, output: Path) -> None:
        calls.append(f"format:{fmt}:{output.name}")
        output.write_bytes(b"v9")
        sidecar = output.with_name(output.name + ".json")
        sidecar.write_text(json.dumps({"input": {"sha256": sha256_file(source)}}), encoding="utf-8")

    monkeypatch.setattr(module, "_exporter_for", lambda _key: fake_export)
    monkeypatch.setattr(module, "quantize_int8", make_quantize("conv"))
    monkeypatch.setattr(module, "format_graph", fake_format)
    # The blanket quantizer is imported lazily inside main(); stub the
    # module in sys.modules so the import resolves to the fake.
    import types

    fake_agpl = types.ModuleType("mdv6_yolov10.quant")
    fake_agpl.quantize_yolov10_int8 = make_quantize("blanket")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mdv6_yolov10.quant", fake_agpl)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "matrix",
            "--out-dir",
            str(tmp_path),
            "--sides",
            "320",
            "--precisions",
            "int8",
            "--quant-profile",
            profile,
        ],
    )
    assert module.main() == 0  # type: ignore[attr-defined]
    return calls


def test_profile_switch_regenerates_det_and_v9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_matrix_module()
    first = _run_matrix(module, tmp_path, "blanket", monkeypatch)
    assert any(c.startswith("blanket:") for c in first)
    assert any(c.startswith("format:v9:") for c in first)

    # Switching to conv must not reuse the blanket det or its v9.
    second = _run_matrix(module, tmp_path, "conv", monkeypatch)
    assert any(c.startswith("conv:") for c in second)
    assert any(c.startswith("format:v9:") for c in second)

    # Re-running with the same profile reuses both.
    third = _run_matrix(module, tmp_path, "conv", monkeypatch)
    assert third == []


def test_only_v9_remaining_regenerates_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_matrix_module()
    _run_matrix(module, tmp_path, "blanket", monkeypatch)
    det = tmp_path / "mdv6-yolov10-c_int8_uint8-nhwc_det_320.onnx"
    det.unlink()
    calls = _run_matrix(module, tmp_path, "blanket", monkeypatch)
    assert any(c.startswith("blanket:") for c in calls)
    assert any(c.startswith("format:v9:") for c in calls)


def test_unmarked_det_is_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_matrix_module()
    det = tmp_path / "mdv6-yolov10-c_int8_uint8-nhwc_det_320.onnx"
    onnx.save(_tiny_graph(None), str(det))  # pre-stamping artifact
    calls = _run_matrix(module, tmp_path, "blanket", monkeypatch)
    assert any(c.startswith("blanket:") for c in calls)
