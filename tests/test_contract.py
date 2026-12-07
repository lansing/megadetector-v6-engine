"""Graph contract capture, comparison and the committed reference contracts."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from mdv6.errors import VerificationError
from mdv6.export.contract import (
    capture,
    compare,
    contract_path,
    load_contract,
    to_json,
)

REFERENCE_SHA256 = {
    "rtdetr-c": "d25ec0cf20cfd7354a1f138cf5a2d478043a87d1e93384f87285db08be9f810e",
    "rtdetr-e": "e36e744ca1aace6d9891af3fdccf78122238ba82259fe366224328367cba6caf",
}
REFERENCE_NODES = {"rtdetr-c": 772, "rtdetr-e": 1655}


def tiny_model(op: str = "Relu", node_name: str = "n") -> onnx.ModelProto:
    """A valid one-node graph: input X -> node -> output Y."""
    node = helper.make_node(op, ["X"], ["Y"], name=node_name)
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def test_capture_describes_io_and_nodes() -> None:
    contract = capture(tiny_model())
    assert contract["opset"] == [{"domain": "", "version": 21}]
    assert contract["input"] == [{"name": "X", "dtype": "float32", "shape": [1, 3]}]
    assert contract["output"] == [{"name": "Y", "dtype": "float32", "shape": [1, 3]}]
    assert contract["node_count"] == 1
    assert contract["ops"] == {"Relu": 1}
    assert contract["nodes"] == [["n", "Relu"]]


def test_identical_contracts_compare_clean() -> None:
    assert compare(capture(tiny_model()), capture(tiny_model())) == []


def test_renamed_node_is_reported() -> None:
    problems = compare(capture(tiny_model(node_name="renamed")), capture(tiny_model()))
    assert len(problems) == 2  # one missing, one unexpected
    assert "missing" in problems[0]
    assert "unexpected" in problems[1]


def test_changed_op_is_reported() -> None:
    problems = compare(capture(tiny_model(op="Sigmoid")), capture(tiny_model()))
    assert any("op mismatch" in problem for problem in problems)


def test_changed_input_shape_is_reported() -> None:
    model = tiny_model()
    dim = model.graph.input[0].type.tensor_type.shape.dim[1]
    dim.dim_value = 4
    problems = compare(capture(model), capture(tiny_model()))
    assert any(problem.startswith("input:") for problem in problems)


def test_extra_node_is_reported() -> None:
    model = tiny_model()
    model.graph.node.append(helper.make_node("Identity", ["Y"], ["Y2"], name="extra"))
    problems = compare(capture(model), capture(tiny_model()))
    assert any("unexpected node" in problem for problem in problems)


def test_json_round_trip() -> None:
    contract = capture(tiny_model())
    assert json.loads(to_json(contract)) == contract


@pytest.mark.parametrize("model_key", sorted(REFERENCE_NODES))
def test_committed_contracts_are_the_reference_graphs(model_key: str) -> None:
    contract = load_contract(contract_path(model_key))
    assert contract["node_count"] == REFERENCE_NODES[model_key]
    assert contract["source"]["sha256"] == REFERENCE_SHA256[model_key]
    assert contract["source"]["nodes"] == REFERENCE_NODES[model_key]
    assert contract["input"] == [{"name": "images", "dtype": "float32", "shape": [1, 3, 640, 640]}]
    assert [out["name"] for out in contract["output"]] == ["pred_logits", "pred_boxes"]
    assert len(contract["nodes"]) == contract["node_count"]


def test_mismatch_raises_verification_error(tmp_path: Path) -> None:
    from mdv6.export.contract import assert_contract

    wrong = tmp_path / "contract.json"
    wrong.write_text(to_json(capture(tiny_model(node_name="different"))), encoding="utf-8")
    with pytest.raises(VerificationError, match="contract mismatch"):
        assert_contract(tiny_model(), wrong)
