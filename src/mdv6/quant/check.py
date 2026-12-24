"""Structural gates for quantized graphs.

Two graph shapes are gated here:

* **raw quantized** — Q/DQ inserted, still two outputs (``pred_logits``/``pred_boxes``);
  this is what ``quantize`` now writes;
* **det merged** — the legacy post-quantization output (``det`` ``[1,300,6]``), retained
  as a gate because it is the contract the shipped engines and accuracy evidence use.

The numbers make a build verifiable without a GPU. A graph can be numerically mediocre
and still pass these gates — accuracy is a separate gate — but a graph that fails them is
wrong, not merely worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
import onnx.numpy_helper as onh

from mdv6.quant.scheme import QuantScheme


@dataclass(frozen=True, slots=True)
class StructuralExpectation:
    """Expected structure of a quantized graph."""

    nodes: int
    quantize: int
    dequantize: int


# Raw QDQ graph: converter not merged yet.
EXPECTED_RAW: dict[str, StructuralExpectation] = {
    "rtdetr-c": StructuralExpectation(nodes=951, quantize=61, dequantize=118),
    "rtdetr-e": StructuralExpectation(nodes=2121, quantize=165, dequantize=301),
}

# Merged det graph: kept as the published contract for engines and accuracy runs.
EXPECTED_DET: dict[str, StructuralExpectation] = {
    "rtdetr-c": StructuralExpectation(nodes=984, quantize=61, dequantize=118),
    "rtdetr-e": StructuralExpectation(nodes=2154, quantize=165, dequantize=301),
}

# Backwards-compatible alias for callers that gated the merged graph.
EXPECTED = EXPECTED_DET

MERGE_PREFIX = "RTDETR"
RAW_INPUT = "images"
RAW_OUTPUTS = ("pred_logits", "pred_boxes")
DET_INPUT = "RTDETRimages"
DET_OUTPUT = "det"


def strip_prefix(name: str) -> str:
    """Remove the merge prefix so base-graph path rules can be applied after merging."""
    return name[len(MERGE_PREFIX) :] if name.startswith(MERGE_PREFIX) else name


def _dims(value: onnx.ValueInfoProto) -> list[int | str]:
    return [dim.dim_value or dim.dim_param for dim in value.type.tensor_type.shape.dim]


def _check_raw_io(model: onnx.ModelProto, *, input_size: int = 640) -> list[str]:
    problems: list[str] = []
    inputs = [(value.name, _dims(value)) for value in model.graph.input]
    if inputs != [(RAW_INPUT, [1, 3, input_size, input_size])]:
        problems.append(
            f"raw input contract: {inputs}, expected "
            f"[('{RAW_INPUT}', [1,3,{input_size},{input_size}])]"
        )
    outputs = [(value.name, _dims(value)) for value in model.graph.output]
    expected = [(RAW_OUTPUTS[0], [1, 300, 3]), (RAW_OUTPUTS[1], [1, 300, 4])]
    if outputs != expected:
        problems.append(f"raw output contract: {outputs}, expected {expected}")
    return problems


def _check_det_io(model: onnx.ModelProto, *, input_size: int = 640) -> list[str]:
    problems: list[str] = []
    inputs = [(value.name, _dims(value)) for value in model.graph.input]
    if inputs != [(DET_INPUT, [1, 3, input_size, input_size])]:
        problems.append(
            f"det input contract: {inputs}, expected "
            f"[('{DET_INPUT}', [1,3,{input_size},{input_size}])]"
        )
    outputs = [(value.name, _dims(value)) for value in model.graph.output]
    if outputs != [(DET_OUTPUT, [1, 300, 6])]:
        problems.append(f"det output contract: {outputs}, expected [('{DET_OUTPUT}', [1,300,6])]")
    return problems


def _check_counts(
    model: onnx.ModelProto,
    expected: StructuralExpectation,
    *,
    quantized: bool,
) -> list[str]:
    problems: list[str] = []
    nodes = len(model.graph.node)
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    if nodes != expected.nodes:
        problems.append(f"node count {nodes}, expected {expected.nodes}")
    if quantized:
        if q != expected.quantize:
            problems.append(f"QuantizeLinear count {q}, expected {expected.quantize}")
        if dq != expected.dequantize:
            problems.append(f"DequantizeLinear count {dq}, expected {expected.dequantize}")
    elif q or dq:
        problems.append(f"unquantized graph contains Q/DQ nodes ({q} Q, {dq} DQ)")
    return problems


def _check_quantizer_placement(
    model: onnx.ModelProto,
    scheme: QuantScheme,
    *,
    merged: bool,
) -> list[str]:
    problems: list[str] = []
    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        base = strip_prefix(node.name) if merged else node.name
        for excluded in scheme.exclude_paths:
            if excluded in base:
                problems.append(f"quantizer under excluded path {excluded!r}: {node.name}")
                break
    return problems


def _check_grid(model: onnx.ModelProto, scheme: QuantScheme) -> list[str]:
    problems: list[str] = []
    for init in model.graph.initializer:
        if init.name.endswith("__zp"):
            array = onh.to_array(init)
            if array.dtype != np.int8 or not np.all(array == scheme.zero_point):
                problems.append("a Q/DQ zero point is not the scheme's int8 zero point")
        if init.name.endswith("__scale"):
            array = onh.to_array(init).astype(np.float64)
            if not np.all(np.isfinite(array)) or np.any(array <= 0):
                problems.append("a Q/DQ scale is non-positive or non-finite")
    return problems


def check_raw_structure(
    model: onnx.ModelProto, model_key: str, scheme: QuantScheme, *, input_size: int = 640
) -> list[str]:
    """Gate the raw quantized graph (two outputs, converter not merged)."""
    problems: list[str] = []
    expected = EXPECTED_RAW.get(model_key)
    if expected is None:
        problems.append(f"no raw structural expectation registered for {model_key!r}")
        return problems
    problems += _check_raw_io(model, input_size=input_size)
    problems += _check_counts(model, expected, quantized=True)
    problems += _check_quantizer_placement(model, scheme, merged=False)
    problems += _check_grid(model, scheme)
    return _dedupe(problems)


def check_det_structure(
    model: onnx.ModelProto, model_key: str, scheme: QuantScheme, *, input_size: int = 640
) -> list[str]:
    """Gate the merged det graph (the legacy published contract)."""
    problems: list[str] = []
    expected = EXPECTED_DET.get(model_key)
    if expected is None:
        problems.append(f"no det structural expectation registered for {model_key!r}")
        return problems
    problems += _check_det_io(model, input_size=input_size)
    problems += _check_counts(model, expected, quantized=True)
    problems += _check_quantizer_placement(model, scheme, merged=True)
    problems += _check_grid(model, scheme)
    return _dedupe(problems)


def check_structure(
    model: onnx.ModelProto, model_key: str, scheme: QuantScheme, *, input_size: int = 640
) -> list[str]:
    """Backwards-compatible alias for :func:`check_raw_structure`."""
    return check_raw_structure(model, model_key, scheme, input_size=input_size)


def _dedupe(problems: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for problem in problems:
        if problem not in seen:
            seen.add(problem)
            unique.append(problem)
    return unique
