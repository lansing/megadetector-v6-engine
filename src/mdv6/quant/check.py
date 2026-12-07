"""Structural gates for the quantized graph.

These are the numbers that make a build verifiable without a GPU: node counts per graph,
Q/DQ counts, IO contract, and the absence of quantizers under the excluded heads. A
graph can be numerically mediocre and still pass these gates — accuracy is a separate
gate — but a graph that fails them is wrong, not merely worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
import onnx.numpy_helper as onh

from mdv6.quant.scheme import QuantScheme


@dataclass(frozen=True, slots=True)
class StructuralExpectation:
    """Expected structure of the merged, quantized graph."""

    nodes: int
    quantize: int
    dequantize: int


EXPECTED: dict[str, StructuralExpectation] = {
    "rtdetr-c": StructuralExpectation(nodes=984, quantize=61, dequantize=118),
    "rtdetr-e": StructuralExpectation(nodes=2154, quantize=165, dequantize=301),
}

MERGE_PREFIX = "RTDETR"


def strip_prefix(name: str) -> str:
    """Remove the merge prefix so base-graph path rules can be applied after merging."""
    return name[len(MERGE_PREFIX) :] if name.startswith(MERGE_PREFIX) else name


def check_structure(model: onnx.ModelProto, model_key: str, scheme: QuantScheme) -> list[str]:
    """Return a list of structural problems (empty means the gate passed)."""
    problems: list[str] = []
    expected = EXPECTED.get(model_key)
    if expected is None:
        problems.append(f"no structural expectation registered for {model_key!r}")
        return problems

    nodes = len(model.graph.node)
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")

    if nodes != expected.nodes:
        problems.append(f"node count {nodes}, expected {expected.nodes}")
    if q != expected.quantize:
        problems.append(f"QuantizeLinear count {q}, expected {expected.quantize}")
    if dq != expected.dequantize:
        problems.append(f"DequantizeLinear count {dq}, expected {expected.dequantize}")

    inputs = [
        (
            value.name,
            value.type.tensor_type.elem_type,
            [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim],
        )
        for value in model.graph.input
    ]
    if len(inputs) != 1 or inputs[0][0] != "RTDETRimages":
        problems.append(f"input contract: {inputs}, expected single 'RTDETRimages'")
    elif inputs[0][1] != onnx.TensorProto.FLOAT or inputs[0][2] != [1, 3, 640, 640]:
        problems.append(f"input dtype/shape: {inputs[0][1:]}, expected float32 [1,3,640,640]")

    outputs = [
        (value.name, [d.dim_value for d in value.type.tensor_type.shape.dim])
        for value in model.graph.output
    ]
    if outputs != [("det", [1, 300, 6])]:
        problems.append(f"output contract: {outputs}, expected [('det', [1,300,6])]")

    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        base = strip_prefix(node.name)
        for excluded in scheme.exclude_paths:
            if excluded in base:
                problems.append(f"quantizer under excluded path {excluded!r}: {node.name}")
                break

    if not _zero_points_are_zero(model, scheme):
        problems.append("a Q/DQ zero point is not the scheme's 0 for int8 storage")
    if not _scales_are_positive(model):
        problems.append("a Q/DQ scale is non-positive or non-finite")
    return _dedupe(problems)


def _zero_points_are_zero(model: onnx.ModelProto, scheme: QuantScheme) -> bool:
    for init in model.graph.initializer:
        if init.name.endswith("__zp"):
            array = onh.to_array(init)
            if array.dtype != np.int8:
                return False
            if not np.all(array == scheme.zero_point):
                return False
    return True


def _scales_are_positive(model: onnx.ModelProto) -> bool:
    for init in model.graph.initializer:
        if init.name.endswith("__scale"):
            array = onh.to_array(init).astype(np.float64)
            if not np.all(np.isfinite(array)) or np.any(array <= 0):
                return False
    return True


def _dedupe(problems: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for problem in problems:
        if problem not in seen:
            seen.add(problem)
            unique.append(problem)
    return unique
