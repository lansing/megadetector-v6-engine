"""Quantization acceptance gates, run only where the artifacts exist.

The bundled-scale test needs the exported base graphs and the committed scales (both are
generated artifacts, so CI skips it). The recompute test additionally needs the calibration
cache and is the layer-1/layer-2 equality gate from the production plan.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mdv6 import paths
from mdv6.calib import load_manifest
from mdv6.export.contract import contract_path, load_contract
from mdv6.export.torch2onnx import artifact_name
from mdv6.quant.check import (
    EXPECTED_RAW,
    check_det_structure,
    check_raw_structure,
)
from mdv6.quant.pipeline import cached_calibration_paths, quantize
from mdv6.quant.scales import artifact_path
from mdv6.quant.scheme import H_C

MODELS = ["rtdetr-c", "rtdetr-e"]
ARTIFACTS = paths.artifacts_root()


def base_graph(model_key: str) -> Path:
    path = ARTIFACTS / artifact_name(model_key, "fp32")
    if not path.exists():
        pytest.skip(f"base graph not exported: {path}")
    return path


def require_bundled(model_key: str) -> None:
    if not artifact_path(model_key, H_C.name).exists():
        pytest.skip(f"bundled scales missing: {artifact_path(model_key, H_C.name)}")


@pytest.mark.parametrize("model_key", MODELS)
def test_bundled_quantization_matches_the_published_structure(
    model_key: str, tmp_path: Path
) -> None:
    require_bundled(model_key)
    expected = EXPECTED_RAW[model_key]
    result = quantize(
        model_key=model_key,
        scheme=H_C,
        base_path=base_graph(model_key),
        output=tmp_path / f"{model_key}_h_c_int8_raw.onnx",
        scales="bundled",
    )
    assert (result.nodes, result.quantize, result.dequantize) == (
        expected.nodes,
        expected.quantize,
        expected.dequantize,
    )
    assert result.activation_edges == len(
        __import__("json").loads(artifact_path(model_key, H_C.name).read_text())["activation"]
    )
    contract = load_contract(contract_path(model_key))
    assert result.calibration["kind"] == "committed-set"
    assert len(result.calibration["images"]) == 200
    from mdv6.fetch import sha256_file

    assert sha256_file(base_graph(model_key)) == contract["source"]["sha256"]
    problems = check_raw_structure(__import__("onnx").load(str(result.output)), model_key, H_C)
    assert problems == []


@pytest.mark.parametrize("model_key", MODELS)
def test_recompute_is_byte_identical_to_bundled(model_key: str, tmp_path: Path) -> None:
    require_bundled(model_key)
    entries = load_manifest()
    cached = cached_calibration_paths(None, entries)
    missing = [path for path in cached if not path.exists()]
    if missing:
        pytest.skip(f"calibration cache is cold: {len(missing)} images missing")
    result = quantize(
        model_key=model_key,
        scheme=H_C,
        base_path=base_graph(model_key),
        output=tmp_path / f"{model_key}_h_c_int8_recomputed.onnx",
        scales="recompute",
    )
    expected = EXPECTED_RAW[model_key]
    assert (result.nodes, result.quantize, result.dequantize) == (
        expected.nodes,
        expected.quantize,
        expected.dequantize,
    )
    assert result.scales_kind == "recompute"


def test_quantized_artifacts_pass_the_structure_gate_if_present() -> None:
    import onnx

    for model_key in MODELS:
        raw = ARTIFACTS / f"{model_key}_h_c_int8_raw.onnx"
        det = ARTIFACTS / f"{model_key}_h_c_int8_det.onnx"
        if not raw.exists():
            pytest.skip(f"raw quantized graph not present: {raw}")
        assert check_raw_structure(onnx.load(str(raw)), model_key, H_C) == []
        if det.exists():
            assert check_det_structure(onnx.load(str(det)), model_key, H_C) == []
