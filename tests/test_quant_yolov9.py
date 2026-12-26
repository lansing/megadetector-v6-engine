"""YOLOv9 selective INT8 selector tests (synthetic graphs)."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mdv6.errors import UsageError
from mdv6.quant.yolov9 import build_allowlist, module_of, select_conv_nodes, select_residual_adds


def _conv(name: str, weight_name: str) -> onnx.NodeProto:
    return helper.make_node(
        "Conv", ["x", weight_name, weight_name + "_bias"], ["y_" + name], name=name
    )


def _graph(nodes: list[onnx.NodeProto], inits: list[onnx.TensorProto]) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _weight(name: str, out: int = 4) -> onnx.TensorProto:
    return numpy_helper.from_array(np.zeros((out, 3, 1, 1), dtype=np.float32), name)


def _bias(name: str, out: int = 4) -> onnx.TensorProto:
    return numpy_helper.from_array(np.zeros(out, dtype=np.float32), name)


def test_module_of_exact_segments():
    assert module_of("/model.1/conv/Conv") == 1
    assert module_of("/model.10/conv/Conv") == 10
    assert module_of("model.1/conv/Conv") is None
    assert module_of("/model.x/Conv") is None


def test_select_conv_nodes_excludes_model_10_prefix_collision():
    # Build 63 backbone Convs (1 + 14*4 + 2*3) plus traps in 0, 10, 22.
    nodes, inits = [], []
    plan = [(1, 1), (2, 14), (3, 2), (4, 14), (5, 2), (6, 14), (7, 2), (8, 14)]
    for module, count in plan:
        for i in range(count):
            w = f"model.{module}.w{i}"
            nodes.append(_conv(f"/model.{module}/c{i}/Conv", w))
            inits += [_weight(w), _bias(w + "_bias")]
    for module in (0, 10, 22):
        w = f"model.{module}.trap"
        nodes.append(_conv(f"/model.{module}/conv/Conv", w))
        inits += [_weight(w), _bias(w + "_bias")]
    names = select_conv_nodes(_graph(nodes, inits))
    assert len(names) == 63
    assert all(module_of(n) in range(1, 9) for n in names)


def test_select_conv_nodes_fails_on_wrong_coverage():
    nodes = [_conv("/model.1/conv/Conv", "model.1.w")]
    inits = [_weight("model.1.w"), _bias("model.1.w_bias")]
    with pytest.raises(UsageError, match="expected 63"):
        select_conv_nodes(_graph(nodes, inits))


def test_select_conv_nodes_rejects_unrecognized_naming():
    nodes = [_conv("Conv_no_prefix", "w")]
    inits = [_weight("w"), _bias("w_bias")]
    with pytest.raises(UsageError, match="unrecognized node naming"):
        select_conv_nodes(_graph(nodes, inits))


def _residual_graph() -> onnx.ModelProto:
    nodes, inits = [], []
    for module in (2, 4, 6, 8):
        for branch in ("cv2", "cv3"):
            prefix = f"/model.{module}/{branch}/cv2.0/m/m.0"
            nodes.append(
                helper.make_node(
                    "Mul",
                    ["a", "b"],
                    [prefix + "/cv1/act/Mul_output_0"],
                    name=prefix + "/cv1/act/Mul",
                )
            )
            nodes.append(
                helper.make_node(
                    "Mul",
                    ["c", "d"],
                    [prefix + "/cv2/act/Mul_output_0"],
                    name=prefix + "/cv2/act/Mul",
                )
            )
            nodes.append(
                helper.make_node(
                    "Add",
                    [prefix + "/cv1/act/Mul_output_0", prefix + "/cv2/act/Mul_output_0"],
                    [prefix + "/Add_output_0"],
                    name=prefix + "/Add",
                )
            )
    # Decode Add: operands are not Mul outputs — must be excluded.
    nodes.append(helper.make_node("Add", ["x", "x"], ["decode_out"], name="/model.22/Add_1"))
    return _graph(nodes, inits)


def test_select_residual_adds_only_backbone_mul_operands():
    names = select_residual_adds(_residual_graph())
    assert len(names) == 8
    assert all(module_of(n) in (2, 4, 6, 8) for n in names)


def test_build_allowlist_profiles():
    model = _residual_graph()
    # No backbone Convs in this graph, so profile A must fail coverage.
    with pytest.raises(UsageError, match="expected 63"):
        build_allowlist(model, "A")
    with pytest.raises(UsageError, match="unknown YOLOv9 INT8 profile"):
        build_allowlist(model, "blanket")
