"""Unit tests for scheme data, selection rules, QDQ rewriting, scales and gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mdv6.export.contract import contract_path, load_contract
from mdv6.quant.calibrate import ActivationStats
from mdv6.quant.check import check_structure
from mdv6.quant.qdq import apply_qdq, count_qdq, plan_pairs
from mdv6.quant.scales import (
    activation_scale_map,
    artifact_path,
    build_artifact,
    calibration_identity,
    load,
    relative_deviation,
    save,
    weight_scale_map,
)
from mdv6.quant.scheme import H_C, get_scheme
from mdv6.quant.select import select_nodes

# --- synthetic graphs -------------------------------------------------------


def conv(name: str, weight: str, x: str, out: str, bias: str | None = None) -> onnx.NodeProto:
    inputs = [x, weight] + ([bias] if bias else [])
    return helper.make_node("Conv", inputs, [out], name=name)


def tiny_backbone_encoder() -> onnx.ModelProto:
    """A graph with backbone residual Adds, a bias Add, and encoder/decoder Adds."""
    initializers = [
        numpy_helper.from_array(np.ones((4, 3, 3, 3), dtype=np.float32), "w1"),
        numpy_helper.from_array(np.zeros(4, dtype=np.float32), "b1"),
        numpy_helper.from_array(np.ones((4, 4, 3, 3), dtype=np.float32), "w2"),
        numpy_helper.from_array(np.ones((4, 4, 1, 1), dtype=np.float32), "w3"),
        numpy_helper.from_array(np.zeros(4, dtype=np.float32), "bias_add"),
    ]
    nodes = [
        conv("/model/backbone/c1/Conv", "w1", "images", "c1", "b1"),
        helper.make_node("Relu", ["c1"], ["r1"], name="/model/backbone/c1/act/Relu"),
        conv("/model/backbone/c2/Conv", "w2", "r1", "c2"),
        helper.make_node("Add", ["r1", "c2"], ["res"], name="/model/backbone/block/Add"),
        # one-operand Add: a norm bias, not a residual shortcut
        helper.make_node("Add", ["res", "bias_add"], ["biased"], name="/model/backbone/norm/Add"),
        conv("/model/encoder/c3/Conv", "w3", "biased", "c3"),
        helper.make_node("Add", ["c3", "c3"], ["enc_add"], name="/model/encoder/block/Add"),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("enc_add", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    for name in ("res", "biased", "c3"):
        model.graph.value_info.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4, 8, 8])
        )
    return onnx.shape_inference.infer_shapes(model, data_prop=True)


def simple_chain() -> onnx.ModelProto:
    """`images -> Conv -> Relu -> Conv -> output`, all inside the backbone scope."""
    initializers = [
        numpy_helper.from_array(np.ones((4, 3, 3, 3), dtype=np.float32), "w1"),
        numpy_helper.from_array(np.zeros(4, dtype=np.float32), "b1"),
        numpy_helper.from_array(np.ones((4, 4, 3, 3), dtype=np.float32), "w2"),
    ]
    nodes = [
        conv("/model/backbone/c1/Conv", "w1", "images", "c1", "b1"),
        helper.make_node("Relu", ["c1"], ["r1"], name="/model/backbone/c1/act/Relu"),
        conv("/model/backbone/c2/Conv", "w2", "r1", "c2"),
    ]
    graph = helper.make_graph(
        nodes,
        "chain",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("c2", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return onnx.shape_inference.infer_shapes(model, data_prop=True)


# --- scheme -----------------------------------------------------------------


def test_h_c_matches_the_published_design() -> None:
    assert H_C.name == "h_c"
    assert H_C.include_ops == frozenset({"Conv", "Add", "MaxPool"})
    assert H_C.exclude_paths == (
        "dec_score_head",
        "dec_bbox_head",
        "enc_score_head",
        "enc_bbox_head",
        "query_pos_head",
    )
    assert dict(H_C.op_include_paths) == {
        "Add": ("/model/backbone/",),
        "MaxPool": ("/model/backbone/",),
    }
    assert H_C.residual_adds_only is True
    assert H_C.placement == "region_input"
    assert H_C.bits == 8 and H_C.zero_point == 0
    assert H_C.weight_layout == "per_tensor"
    assert H_C.calibrator == "max_abs"
    assert H_C.levels == 127
    assert H_C.scale_for(1.27) == pytest.approx(0.01)
    assert H_C.scale_for(0.0) == pytest.approx(1 / 127)


def test_unknown_scheme_lists_choices() -> None:
    with pytest.raises(Exception, match="h_c"):
        get_scheme("nope")


def test_selection_applies_scope_and_residual_rules() -> None:
    model = tiny_backbone_encoder()
    selected = select_nodes(model, H_C)
    names = set(selected)
    assert "/model/backbone/c1/Conv" in names
    assert "/model/backbone/c2/Conv" in names
    assert "/model/backbone/c3/Conv" not in names  # does not exist
    assert "/model/backbone/block/Add" in names  # residual Add, backbone scope
    assert "/model/backbone/norm/Add" not in names  # one runtime operand: norm bias
    assert "/model/encoder/block/Add" not in names  # Add scope is the backbone only
    assert "/model/encoder/c3/Conv" in names  # Conv has no path scope


def test_plan_pairs_is_per_edge_not_per_node() -> None:
    edges = plan_pairs(simple_chain(), H_C)
    # images enters the region, Relu feeds Conv2, and c2 is a graph output (so it crosses).
    assert edges == ["images", "r1", "c2"]
    model = tiny_backbone_encoder()
    # One edge per boundary tensor: c2 is consumed by both the residual Add and (via
    # the bias) nothing else, so sharing does not create a second pair.
    assert plan_pairs(model, H_C) == ["images", "r1", "c2", "biased"]


# --- weights and scales -----------------------------------------------------


def test_weight_scales_are_per_tensor_max_abs() -> None:
    scales, skipped = weight_scale_map(simple_chain(), H_C)
    assert set(scales) == {"w1", "w2"}
    assert scales["w1"] == pytest.approx(1.0 / 127)
    assert skipped == set()


def test_zero_weight_is_skipped() -> None:
    model = simple_chain()
    for init in model.graph.initializer:
        if init.name == "w2":
            init.CopyFrom(numpy_helper.from_array(np.zeros((4, 4, 3, 3), np.float32), "w2"))
    scales, skipped = weight_scale_map(model, H_C)
    assert "w2" in skipped and "w2" not in scales


def test_activation_scales_and_skips() -> None:
    stats = {
        "a": ActivationStats(max_abs=1.27, seen=10),
        "zero": ActivationStats(max_abs=0.0, seen=10),
        "bad": ActivationStats(max_abs=0.5, nonfinite=2, seen=10),
    }
    scales, skipped = activation_scale_map(stats, H_C)
    assert scales == {"a": pytest.approx(0.01)}
    assert skipped == {"zero", "bad"}


# --- QDQ rewrite ------------------------------------------------------------


def test_apply_qdq_inserts_pairs_and_quantizes_weights() -> None:
    model = simple_chain()
    scales = {"images": 1 / 127, "r1": 1 / 127}
    weights, skipped = weight_scale_map(model, H_C)
    quantized = apply_qdq(model, H_C, scales, weights, skipped)
    assert count_qdq(quantized) == (2, 4)  # 2 activations + 2 weights
    q_nodes = [node for node in quantized.graph.node if node.op_type == "QuantizeLinear"]
    assert [node.name for node in q_nodes] == [
        "images__QuantizeLinear",
        "r1__QuantizeLinear",
    ]
    zero_points = [
        numpy_helper.to_array(init)
        for init in quantized.graph.initializer
        if init.name.endswith("__zp")
    ]
    assert zero_points and all(
        array.dtype == np.int8 and (array == 0).all() for array in zero_points
    )
    weight_codes = [
        numpy_helper.to_array(init)
        for init in quantized.graph.initializer
        if init.name.endswith("__q")
    ]
    assert weight_codes and all(array.dtype == np.int8 for array in weight_codes)


def test_apply_qdq_refuses_an_already_quantized_graph() -> None:
    model = simple_chain()
    scales = {"images": 1 / 127, "r1": 1 / 127}
    weights, skipped = weight_scale_map(model, H_C)
    once = apply_qdq(model, H_C, scales, weights, skipped)
    with pytest.raises(ValueError, match="already contains"):
        apply_qdq(once, H_C, scales, weights, skipped)


def test_apply_qdq_requires_a_scale_for_every_weight() -> None:
    with pytest.raises(ValueError, match="no scale"):
        apply_qdq(simple_chain(), H_C, {"images": 0.1, "r1": 0.1}, {}, set())


def test_structure_gate_reports_mismatches_on_a_small_graph() -> None:
    problems = check_structure(simple_chain(), "rtdetr-c", H_C)
    assert any("node count" in problem for problem in problems)
    assert any("input contract" in problem for problem in problems)


# --- committed scales -------------------------------------------------------


@pytest.mark.parametrize(
    ("model_key", "edges", "weights"),
    [("rtdetr-c", 61, 57), ("rtdetr-e", 165, 136)],
)
def test_committed_scales_are_complete(model_key: str, edges: int, weights: int) -> None:
    artifact = load(artifact_path(model_key, "h_c"))
    contract = load_contract(contract_path(model_key))
    assert artifact["model"] == model_key
    assert artifact["scheme"] == "h_c"
    assert artifact["base"]["sha256"] == contract["source"]["sha256"]
    assert len(artifact["activation"]) == edges
    assert len(artifact["weight"]) == weights
    assert artifact["skipped"] == {"activation": [], "weight": []}
    assert artifact["grid"]["zero_point"] == 0
    assert artifact["grid"]["calibrator"] == "max_abs"
    assert len(artifact["calibration"]["images"]) == 200
    assert all(value > 0 for value in artifact["activation"].values())
    assert all(value > 0 for value in artifact["weight"].values())


def test_scales_round_trip_and_deviation(tmp_path: Path) -> None:
    base = tmp_path / "base.onnx"
    base.write_bytes(b"not really onnx")
    artifact = build_artifact(
        model_key="rtdetr-c",
        scheme=H_C,
        base_onnx=base,
        activation={"a": 0.1, "b": 0.2},
        weight={"w": 0.3},
        skipped_activation=["c"],
        skipped_weight=[],
        calibration=calibration_identity(kind="unit", manifest_path=None, entries=[]),
    )
    target = tmp_path / "scales.json"
    save(target, artifact)
    assert load(target) == artifact
    deviations = relative_deviation({"a": 0.1}, {"a": 0.11, "z": 1.0})
    assert len(deviations) == 1
    assert deviations[0][0] == "a"
    assert deviations[0][1] == pytest.approx(0.1)
    assert json.loads(target.read_text())["format"] == "mdv6-scales/1"


def _tiny_base(tmp_path: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["pred_logits"], name="to_logits")],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("pred_logits", TensorProto.FLOAT, [1, 300, 3])],
    )
    path = tmp_path / "tiny_base.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)]), str(path))
    return path


def test_640_base_sha_mismatch_is_fatal_in_recompute(tmp_path: Path) -> None:
    """A 640 base that does not match the bundled scales must not recalibrate."""
    from mdv6.errors import UsageError
    from mdv6.quant.pipeline import quantize
    from mdv6.quant.scheme import get_scheme

    with pytest.raises((ValueError, UsageError), match="scales were derived"):
        quantize(
            model_key="rtdetr-c",
            scheme=get_scheme("h_c"),
            base_path=_tiny_base(tmp_path),
            output=tmp_path / "out.onnx",
            scales="recompute",
            input_size=640,
        )


def test_unbundled_320_recompute_records_unknown_equality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a reference, the sidecar must not claim bundled_identical."""
    import json

    import mdv6.quant.pipeline as pipeline
    from mdv6.quant.pipeline import quantize
    from mdv6.quant.scheme import get_scheme

    fake_artifact = {
        "activation": {},
        "weight": {},
        "skipped": {"weight": []},
        "calibration": {"kind": "committed"},
    }
    monkeypatch.setattr(
        pipeline,
        "recompute_scales",
        lambda *args, **kwargs: (
            fake_artifact,
            {"observed": 0, "skipped": [], "nonfinite_tensors": 0},
        ),
    )
    monkeypatch.setattr(pipeline, "load_manifest", lambda: [])
    (tmp_path / "x.jpg").write_bytes(b"not-a-jpeg")
    monkeypatch.setattr(
        pipeline, "cached_calibration_paths", lambda cache_dir, entries: [tmp_path / "x.jpg"]
    )
    monkeypatch.setattr(pipeline, "apply_qdq", lambda model, *args, **kwargs: model)
    monkeypatch.setattr(pipeline, "check_raw_structure", lambda *args, **kwargs: [])

    result = quantize(
        model_key="rtdetr-c",
        scheme=get_scheme("h_c"),
        base_path=_tiny_base(tmp_path),
        output=tmp_path / "out_320.onnx",
        scales="recompute",
        input_size=320,
    )
    sidecar = json.loads(result.sidecar.read_text())
    assert sidecar["scales"]["bundled_identical"] is None
    assert sidecar["scales"]["max_relative_deviation"] is None
    assert sidecar["scales"]["input_size"] == 320
    assert sidecar["scales"]["kind"] == "recompute"
