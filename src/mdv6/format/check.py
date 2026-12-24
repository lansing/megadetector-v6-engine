"""Structural gates for formatted graphs.

A formatted graph must have exactly one output with the right name, shape and dtype, and
no quantizer may live under a converter node. On a quantized input the Q/DQ counts must be
unchanged: formatting adds post-processing, it does not alter the int8 region.

Input wrapping is gated the same way: one input, the requested dtype and layout, and
exactly the expected preprocessor chain at the front of the graph — before the first
``QuantizeLinear``. A ``raw`` format keeps the two raw outputs and only wraps the input.
"""

from __future__ import annotations

import onnx
import onnx.numpy_helper as onh

from mdv6.format.converters import (
    OUTPUT_SHAPES,
    RAW_OUTPUTS,
    converter_node_prefixes,
)
from mdv6.format.input import NODE_PREFIX, SCALE_INITIALIZER, InputTransform

EXPECTED_DET = {"rtdetr-c": 984, "rtdetr-e": 2154}
# Measured once the v9 converter is merged; kept here so the count cannot drift silently.
EXPECTED_V9 = {"rtdetr-c": 1030, "rtdetr-e": 2200}
# Raw two-output graphs. Mirrors ``quant.check.EXPECTED_RAW`` so ``--format raw`` stays
# gated to the same structure the quantize stage produced.
EXPECTED_RAW = {"rtdetr-c": 951, "rtdetr-e": 2121}

DTYPE_ELEM = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16}
INPUT_DTYPE_ELEM = {**DTYPE_ELEM, "uint8": onnx.TensorProto.UINT8}
DEFAULT_BASE_DIMS = [1, 3, 640, 640]


def _dims(value: onnx.ValueInfoProto) -> list[int]:
    return [dim.dim_value for dim in value.type.tensor_type.shape.dim]


def check_format(
    model: onnx.ModelProto,
    *,
    format_name: str,
    dtype: str,
    family: str = "rtdetr",
    model_key: str | None = None,
    quantized: bool = False,
    q_before: int = 0,
    dq_before: int = 0,
    transform: InputTransform | None = None,
    base_dims: list[int] | None = None,
) -> list[str]:
    """Return structural problems for a formatted graph (empty means pass)."""
    transform = transform or InputTransform()
    base = list(base_dims) if base_dims is not None else list(DEFAULT_BASE_DIMS)
    problems: list[str] = []
    problems.extend(_check_outputs(model, format_name, dtype))
    if family == "yolov10":
        problems.extend(_check_yolov10_input(model))
    else:
        problems.extend(_check_input(model, transform, dtype, base))
    problems.extend(_check_quantizers(model, format_name))

    if quantized:
        q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
        dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
        if q != q_before or dq != dq_before:
            problems.append(
                f"Q/DQ counts changed by formatting: {q}/{dq}, expected {q_before}/{dq_before}"
            )
        expected = _expected_nodes(format_name, model_key)
        if expected is not None:
            expected += transform.node_count()
            if len(model.graph.node) != expected:
                problems.append(
                    f"{format_name} node count {len(model.graph.node)}, expected {expected}"
                )

    if dtype == "float16":
        prefixes = (*converter_node_prefixes(format_name), NODE_PREFIX)
        for initializer in model.graph.initializer:
            if initializer.name.startswith(prefixes):
                array = onh.to_array(initializer)
                if array.dtype != "float16" and array.dtype.kind == "f":
                    problems.append(
                        f"converter initializer {initializer.name} is {array.dtype}, "
                        "expected float16"
                    )
    return problems


def _expected_nodes(format_name: str, model_key: str | None) -> int | None:
    counts = {"det": EXPECTED_DET, "v9": EXPECTED_V9, "raw": EXPECTED_RAW}[format_name]
    return counts.get(model_key or "")


def _check_outputs(model: onnx.ModelProto, format_name: str, dtype: str) -> list[str]:
    problems: list[str] = []
    outputs = list(model.graph.output)
    if format_name == "raw":
        actual = [(value.name, _dims(value)) for value in outputs]
        expected = list(RAW_OUTPUTS.items())
        if actual != expected:
            problems.append(f"raw outputs {actual}, expected {expected}")
        for value in outputs:
            if value.type.tensor_type.elem_type != DTYPE_ELEM[dtype]:
                problems.append(
                    f"raw output {value.name!r} dtype {value.type.tensor_type.elem_type}, "
                    f"expected {DTYPE_ELEM[dtype]}"
                )
        return problems

    if len(outputs) != 1:
        return [f"formatted graph has {len(outputs)} outputs, expected 1"]
    output = outputs[0]
    dims = _dims(output)
    expected_dims = OUTPUT_SHAPES.get(format_name)
    if output.name != format_name:
        problems.append(f"output name {output.name!r}, expected {format_name!r}")
    if dims != expected_dims:
        problems.append(f"output shape {dims}, expected {expected_dims}")
    if output.type.tensor_type.elem_type != DTYPE_ELEM[dtype]:
        problems.append(
            f"output dtype {output.type.tensor_type.elem_type}, expected {DTYPE_ELEM[dtype]}"
        )
    return problems


def _check_input(
    model: onnx.ModelProto,
    transform: InputTransform,
    dtype: str,
    base_dims: list[int],
) -> list[str]:
    problems: list[str] = []
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        return [f"formatted graph has {len(inputs)} inputs, expected 1"]
    value = inputs[0]
    expected_elem = INPUT_DTYPE_ELEM[transform.input_dtype(dtype)]
    expected_dims = transform.input_shape(base_dims)
    if value.type.tensor_type.elem_type != expected_elem:
        problems.append(f"input dtype {value.type.tensor_type.elem_type}, expected {expected_elem}")
    if _dims(value) != expected_dims:
        problems.append(f"input shape {_dims(value)}, expected {expected_dims}")

    expected_names = transform.node_names()
    actual_names = tuple(
        node.name
        for node in model.graph.node[: len(expected_names)]
        if node.name.startswith(NODE_PREFIX)
    )
    if actual_names != expected_names:
        problems.append(f"preprocessor nodes {list(actual_names)}, expected {list(expected_names)}")
    if not transform.enabled:
        stray = [node.name for node in model.graph.node if node.name.startswith(NODE_PREFIX)]
        if stray:
            problems.append(f"unexpected preprocessor nodes: {stray[:5]}")
        return problems

    produced = {output for node in model.graph.node for output in node.output}
    for node in model.graph.node:
        if not node.name.startswith(NODE_PREFIX):
            continue
        for name in node.input:
            if name and name != value.name and name != SCALE_INITIALIZER and name not in produced:
                problems.append(f"preprocessor node {node.name} reads unknown tensor {name!r}")
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            problems.append(f"quantizer inside the preprocessor: {node.name}")
    problems.extend(_check_preprocessor_semantics(model, transform, dtype, value))
    return problems


def _check_preprocessor_semantics(
    model: onnx.ModelProto,
    transform: InputTransform,
    dtype: str,
    graph_input: onnx.ValueInfoProto,
) -> list[str]:
    """Check the preprocessor chain's operations, not just node names.

    The chain must be exactly Cast(to compute dtype) -> Transpose(perm
    [0, 3, 1, 2]) -> Div by the 255.0 scale initializer, consuming the graph
    input and feeding the rest of the graph. A renamed or rescaled chain
    with the right names is still a wrong graph.
    """
    if not transform.enabled:
        return []
    nodes = {node.name: node for node in model.graph.node if node.name in transform.node_names()}
    expected_dtype = onnx.TensorProto.FLOAT16 if dtype == "float16" else onnx.TensorProto.FLOAT
    source = graph_input.name
    for name in transform.node_names():
        node = nodes.get(name)
        if node is None:
            continue  # missing-node problem already reported above
        if name == "PreprocessorCast":
            if node.op_type != "Cast" or len(node.input) != 1 or node.input[0] != source:
                return ["PreprocessorCast must be a single-input Cast of the graph input"]
            target = _int_attr(node, "to")
            if target != expected_dtype:
                return [f"PreprocessorCast targets dtype {target}, expected {expected_dtype}"]
        elif name == "PreprocessorTranspose":
            if (
                node.op_type != "Transpose"
                or len(node.input) != 1
                or node.input[0] != source
                or _ints_attr(node, "perm") != [0, 3, 1, 2]
            ):
                return [
                    "PreprocessorTranspose must be a single-input Transpose with perm [0, 3, 1, 2]"
                ]
        elif name == "PreprocessorNormalized":
            if (
                node.op_type != "Div"
                or len(node.input) != 2
                or node.input[0] != source
                or node.input[1] != SCALE_INITIALIZER
            ):
                return ["PreprocessorNormalized must be Div(input, PreprocessorScale)"]
            scale = next((t for t in model.graph.initializer if t.name == SCALE_INITIALIZER), None)
            if scale is None:
                return [f"missing scale initializer {SCALE_INITIALIZER!r}"]
            if scale.data_type != expected_dtype:
                return [
                    f"{SCALE_INITIALIZER} has dtype {scale.data_type}, expected {expected_dtype}"
                ]
            value = onh.to_array(scale)
            if value.size != 1 or float(value.ravel()[0]) != 255.0:
                return [f"{SCALE_INITIALIZER} must be scalar 255.0, got {value!r}"]
        source = node.output[0]
    # The chain's final output must feed the original graph, not dead-end.
    consumers = {
        name
        for node in model.graph.node
        if not node.name.startswith(NODE_PREFIX)
        for name in node.input
    }
    if source not in consumers:
        return [f"preprocessor output {source!r} is not consumed by the graph"]
    return []


def _int_attr(node: onnx.NodeProto, name: str) -> int | None:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return None


def _ints_attr(node: onnx.NodeProto, name: str) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in attr.ints]
    return None


def _check_quantizers(model: onnx.ModelProto, format_name: str) -> list[str]:
    problems: list[str] = []
    prefixes = converter_node_prefixes(format_name)
    for node in model.graph.node:
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"} and any(
            node.name.startswith(prefix) for prefix in prefixes
        ):
            problems.append(f"quantizer under a converter node: {node.name}")
    return problems


def _check_yolov10_input(model: onnx.ModelProto) -> list[str]:
    """YOLOv10 graphs keep their export input preset; gate only the contract."""
    problems: list[str] = []
    inputs = list(model.graph.input)
    if len(inputs) != 1:
        return [f"formatted graph has {len(inputs)} inputs, expected 1"]
    value = inputs[0]
    dims = _dims(value)
    elem = value.type.tensor_type.elem_type
    if elem == onnx.TensorProto.UINT8:
        ok = len(dims) == 4 and dims[0] == 1 and dims[1] == dims[2] and dims[3] == 3
    elif elem in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        ok = len(dims) == 4 and dims[0] == 1 and dims[1] == 3 and dims[2] == dims[3]
    else:
        ok = False
    if not ok or dims[1 if elem == onnx.TensorProto.UINT8 else 2] not in (320, 448, 640):
        problems.append(
            f"yolov10 input {dims} dtype {elem}, expected uint8 [1,S,S,3] "
            "or float [1,3,S,S], S in 320/448/640"
        )
    # Preprocessor* nodes are expected in uint8-nhwc exports (they are the
    # export's in-graph preprocessing, not a format-stage wrap).
    return problems
