"""Tests for TensorRT build metadata, profiling and layer audits.

Nothing here needs a GPU or Docker: builds are mocked out at the trtexec boundary, and
the audit/sidecar/profile code reads files. The GPU acceptance run lives in the production
log and in `scripts/compare_latency.py` / `scripts/eval_engine_accuracy.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mdv6.errors import UsageError, VerificationError
from mdv6.trt.build import build_engine, engine_name
from mdv6.trt.layers import audit_engine, audit_onnx
from mdv6.trt.profile import Timing, parse_gpu_compute_time
from mdv6.trt.runtime import EngineError
from mdv6.trt.sidecar import read_sidecar, verify_engine, write_sidecar


def sample_transcript(median: float = 0.65332) -> str:
    """A minimal trtexec transcript with the two lines the parser needs."""
    return (
        "NVIDIA TensorRT Version 10.14.1\n"
        "[I] Engine built in 22.5 sec.\n"
        f"[I] GPU Compute Time: min = {median - 0.001} ms, max = {median + 0.001} ms, "
        f"mean = {median} ms, median = {median} ms, percentile(90%) = {median} ms\n"
    )


# --- profiling --------------------------------------------------------------


def test_engine_names_distinguish_scheme_and_precision() -> None:
    assert engine_name("rtdetr-c", "int8") == "rtdetr-c_h_c_int8.trt"
    assert engine_name("rtdetr-e", "int8") == "rtdetr-e_h_c_int8.trt"
    assert engine_name("rtdetr-c", "fp16") == "rtdetr-c_fp16.trt"


def test_gpu_compute_time_is_parsed_not_latency() -> None:
    stats = parse_gpu_compute_time(sample_transcript())
    assert stats["median"] == pytest.approx(0.65332)
    assert set(stats) == {"min", "max", "mean", "median"}


def test_missing_timing_line_is_an_error() -> None:
    with pytest.raises(EngineError, match="GPU Compute Time"):
        parse_gpu_compute_time("no timing here")


def test_timing_aggregates_blocks() -> None:
    timing = Timing(
        metric="GPU Compute Time median",
        iterations=1000,
        warmup_ms=1000,
        block_medians_ms=[0.65, 0.65, 0.66, 0.65, 0.65],
        block_min_ms=[0.649] * 5,
        block_max_ms=[0.651] * 5,
    )
    assert timing.median_ms == pytest.approx(0.65)
    assert timing.min_ms == pytest.approx(0.65)
    assert timing.max_ms == pytest.approx(0.66)
    assert timing.cov < 0.01
    payload = timing.as_dict(5)
    assert payload["blocks"] == 5
    assert payload["metric"] == "GPU Compute Time median"


# --- sidecars ---------------------------------------------------------------


def make_engine(tmp_path: Path, name: str = "model_h_c_int8.trt") -> tuple[Path, Path]:
    engine = tmp_path / name
    engine.write_bytes(b"not really an engine, but hashable")
    onnx_path = tmp_path / "model_h_c_int8.onnx"
    onnx_path.write_bytes(b"onnx bytes")
    return engine, onnx_path


def test_sidecar_round_trip_and_hash_check(tmp_path: Path) -> None:
    engine, onnx_path = make_engine(tmp_path)
    written = write_sidecar(
        engine,
        onnx=onnx_path,
        model="rtdetr-c",
        precision="int8",
        build={"tool": "trtexec", "workspace_mib": 2048},
        host={"gpu_name": "Test GPU", "sm": 120, "driver_version": "1", "trt_version": "10"},
    )
    assert written.exists()
    payload = read_sidecar(engine)
    assert payload["format"] == "mdv6-engine/1"
    assert payload["onnx"]["sha256"]
    assert payload["build"]["workspace_mib"] == 2048
    assert payload["engine"]["size_bytes"] == engine.stat().st_size
    validated, warnings = verify_engine(engine)
    assert validated["model"] == "rtdetr-c"
    assert isinstance(warnings, list)


def test_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    engine, onnx_path = make_engine(tmp_path)
    write_sidecar(
        engine,
        onnx=onnx_path,
        model=None,
        precision="fp16",
        build={"tool": "trtexec"},
        host={"gpu_name": "Test GPU", "sm": 120},
    )
    engine.write_bytes(b"replaced engine")
    with pytest.raises(VerificationError, match="hash mismatch"):
        verify_engine(engine)


def test_engine_without_sidecar_is_invalid(tmp_path: Path) -> None:
    engine, _ = make_engine(tmp_path)
    with pytest.raises(VerificationError, match="no sidecar"):
        read_sidecar(engine)


# --- layer audits -----------------------------------------------------------


def layer(
    name: str,
    layer_type: str,
    metadata: str,
    inputs: list[str],
    outputs: list[str],
) -> dict[str, object]:
    return {
        "Name": name,
        "LayerType": layer_type,
        "Metadata": metadata,
        "Inputs": [{"Name": "x", "Format/Datatype": dtype} for dtype in inputs],
        "Outputs": [{"Name": "y", "Format/Datatype": dtype} for dtype in outputs],
    }


def test_engine_audit_counts_int8_input_not_output(tmp_path: Path) -> None:
    info = tmp_path / "engine.trt.layers.json"
    info.write_text(
        json.dumps(
            {
                "Layers": [
                    layer(
                        "conv0",
                        "correlation",
                        "[ONNX Layer: /model/encoder/c/Conv]",
                        ["Four wide channel vectorized row major Int8 format"],
                        ["Row major linear FP16 format"],
                    ),
                    # fused myelin layer: mentions a Conv but is not a convolution kernel
                    layer(
                        "fused",
                        "kgen",
                        "[ONNX Layer: /model/encoder/next/Conv]",
                        ["Half"],
                        ["Half"],
                    ),
                    layer(
                        "q",
                        "Reformat",
                        "[ONNX Layer: images__QuantizeLinear]",
                        ["Row major linear FP32"],
                        ["Int8"],
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )
    audit = audit_engine(info)
    assert audit.layers == 3
    assert audit.convs == 1
    assert audit.conv_int8_input == 1
    assert audit.conv_int8_output == 0
    assert audit.int8_input_share == 1.0
    assert audit.reformat == 1
    assert audit.regions["encoder"].convs == 1
    assert "conv_int8_input" not in audit.render()  # rendered as a human table
    assert "convolutions: 1 (1 consume int8" in audit.render()


def test_engine_audit_reports_a_partial_int8_region(tmp_path: Path) -> None:
    info = tmp_path / "engine.trt.layers.json"
    info.write_text(
        json.dumps(
            {
                "Layers": [
                    layer(
                        "a",
                        "correlation",
                        "[ONNX Layer: /model/backbone/a/Conv]",
                        ["Int8"],
                        ["Int8"],
                    ),
                    layer(
                        "b",
                        "correlation",
                        "[ONNX Layer: /model/backbone/b/Conv]",
                        ["Half"],
                        ["Half"],
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )
    audit = audit_engine(info)
    assert audit.int8_input_share == 0.5
    assert "WARNING" in audit.render()


def test_onnx_audit_flags_excluded_path_quantizers() -> None:
    nodes = [
        helper.make_node("Conv", ["images", "w"], ["c"], name="/model/backbone/c/Conv"),
        helper.make_node(
            "QuantizeLinear", ["images", "s", "z"], ["q"], name="images__QuantizeLinear"
        ),
        helper.make_node(
            "QuantizeLinear",
            ["c", "s", "z"],
            ["bad"],
            name="/model/dec_score_head/quant__QuantizeLinear",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "audit",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("bad", TensorProto.INT8, [1, 4, 8, 8])],
        [
            numpy_helper.from_array(np.ones((4, 3, 3, 3), dtype=np.float32), "w"),
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "z"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    audit = audit_onnx(model)
    assert audit.nodes == 3
    assert audit.quantize == 2
    assert audit.excluded_path_quantizers == ["/model/dec_score_head/quant__QuantizeLinear"]


# --- build validation (no trtexec) -----------------------------------------


def test_int8_build_requires_qdq(tmp_path: Path) -> None:
    onnx_path = tmp_path / "float.onnx"
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"], name="id")],
        "float",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)]), onnx_path)
    with pytest.raises(UsageError, match="QuantizeLinear"):
        build_engine(onnx_path, precision="int8", docker=False)
    with pytest.raises(UsageError, match="missing"):
        build_engine(tmp_path / "missing.onnx", precision="fp16", docker=False)
    with pytest.raises(UsageError, match="precision"):
        build_engine(onnx_path, precision="fp32", docker=False)
