"""Node selection for a quantization scheme.

Selection is deliberately graph-structural, not name-list based: op type, module-path
scope, and the residual-Add rule (two runtime float operands). That is what makes the
scheme portable between the two RT-DETR variants without enumerating 136 convolutions.

Only float tensors can carry a Q/DQ, so the selector asks shape inference for element
types and refuses nodes whose runtime inputs are all non-float. Coordinate/geometry
chains (Shape/Slice/Gather int64 tensors) are excluded by that dtype rule rather than by
a hand-maintained list.
"""

from __future__ import annotations

import onnx
from onnx import TensorProto

from mdv6.quant.scheme import QuantScheme


def _elem_type(tensor_type: onnx.TypeProto) -> int:
    if tensor_type.HasField("tensor_type"):
        return tensor_type.tensor_type.elem_type
    return int(tensor_type.sparse_element_type)


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    """Name -> ONNX element type for every tensor in the graph."""
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    types: dict[str, int] = {}
    for value in inferred.graph.input:
        types[value.name] = _elem_type(value.type)
    for init in inferred.graph.initializer:
        types[init.name] = init.data_type
    for value in inferred.graph.value_info:
        types[value.name] = _elem_type(value.type)
    for output in inferred.graph.output:
        types[output.name] = _elem_type(output.type)
    return types


def float_tensors(types: dict[str, int]) -> set[str]:
    """Names of float32 tensors, the only ones that may carry a Q/DQ."""
    return {name for name, dtype in types.items() if dtype == TensorProto.FLOAT}


def dynamic_inputs(node: onnx.NodeProto, init_names: set[str], float_names: set[str]) -> list[str]:
    """Runtime float operands of a node (weights and non-float tensors excluded)."""
    return [i for i in node.input if i and i not in init_names and i in float_names]


def select_nodes(
    model: onnx.ModelProto,
    scheme: QuantScheme,
    float_names: set[str] | None = None,
) -> dict[str, onnx.NodeProto]:
    """Return the nodes a scheme quantizes, keyed by node name.

    Rules, in order: op include, path exclusions, per-op path scope, residual-Add rule,
    and at least one runtime float operand.
    """
    init_names = {init.name for init in model.graph.initializer}
    if float_names is None:
        float_names = float_tensors(tensor_types(model))
    op_paths = scheme.ops_with_paths()
    targets: dict[str, onnx.NodeProto] = {}

    for node in model.graph.node:
        if node.op_type not in scheme.include_ops:
            continue
        if any(pattern in node.name for pattern in scheme.exclude_paths):
            continue
        scoped = op_paths.get(node.op_type)
        if scoped is not None and not any(path in node.name for path in scoped):
            continue
        dyn = dynamic_inputs(node, init_names, float_names)
        if scheme.residual_adds_only and node.op_type == "Add" and len(dyn) < 2:
            # One-operand Add is a normalisation bias, not a residual shortcut. Quantizing
            # it would place a requant inside the conv -> norm -> activation epilogue.
            continue
        if not dyn:
            continue
        targets[node.name] = node
    return targets
