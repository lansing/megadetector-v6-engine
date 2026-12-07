"""Structural gates for formatted graphs.

A formatted graph must have exactly one output with the right name, shape and dtype, and
no quantizer may live under a converter node. On a quantized input the Q/DQ counts must be
unchanged: formatting adds post-processing, it does not alter the int8 region.
"""

from __future__ import annotations

import onnx
import onnx.numpy_helper as onh

from mdv6.format.converters import (
    OUTPUT_SHAPES,
    converter_node_prefixes,
)

EXPECTED_DET = {"rtdetr-c": 984, "rtdetr-e": 2154}
# Measured once the v9 converter is merged; kept here so the count cannot drift silently.
EXPECTED_V9 = {"rtdetr-c": 1030, "rtdetr-e": 2200}

DTYPE_ELEM = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16}


def check_format(
    model: onnx.ModelProto,
    *,
    format_name: str,
    dtype: str,
    model_key: str | None = None,
    quantized: bool = False,
    q_before: int = 0,
    dq_before: int = 0,
) -> list[str]:
    """Return structural problems for a formatted graph (empty means pass)."""
    problems: list[str] = []
    outputs = list(model.graph.output)
    if len(outputs) != 1:
        problems.append(f"formatted graph has {len(outputs)} outputs, expected 1")
        return problems
    output = outputs[0]
    dims = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
    expected_dims = OUTPUT_SHAPES.get(format_name)
    if output.name != format_name:
        problems.append(f"output name {output.name!r}, expected {format_name!r}")
    if dims != expected_dims:
        problems.append(f"output shape {dims}, expected {expected_dims}")
    if output.type.tensor_type.elem_type != DTYPE_ELEM[dtype]:
        problems.append(
            f"output dtype {output.type.tensor_type.elem_type}, expected {DTYPE_ELEM[dtype]}"
        )

    prefixes = converter_node_prefixes(format_name)
    for node in model.graph.node:
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"} and any(
            node.name.startswith(prefix) for prefix in prefixes
        ):
            problems.append(f"quantizer under a converter node: {node.name}")

    if quantized:
        q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
        dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
        if q != q_before or dq != dq_before:
            problems.append(
                f"Q/DQ counts changed by formatting: {q}/{dq}, expected {q_before}/{dq_before}"
            )
        expected_counts = EXPECTED_DET if format_name == "det" else EXPECTED_V9
        expected = expected_counts.get(model_key or "")
        if expected is not None and len(model.graph.node) != expected:
            problems.append(
                f"{format_name} node count {len(model.graph.node)}, expected {expected}"
            )

    if dtype == "float16":
        for initializer in model.graph.initializer:
            if any(initializer.name.startswith(prefix) for prefix in prefixes):
                array = onh.to_array(initializer)
                if array.dtype != "float16" and array.dtype.kind == "f":
                    problems.append(
                        f"converter initializer {initializer.name} is {array.dtype}, "
                        "expected float16"
                    )
    return problems
