"""QDQ graph rewrite for the H_c scheme.

Emitted form (explicit quantization, what TensorRT and ONNX Runtime fuse):

    producer (fp32) --Q--> int8 --DQ--> fp32 --> op --> ...

Placement is ``region_input``: a Q/DQ pair sits on each tensor where it *enters* the
quantized region, and on a selected node's output only where that output leaves the
region (a graph output, or a consumer that is not selected). A block's own norm and
activation therefore stay inside the int8 region, which is the shape TensorRT fuses.

Consequence worth knowing before reading the counts: a pair is emitted **per tensor
edge and shared by every consumer**, not per selected node. On `-c` 66 nodes are
selected but only 61 Q nodes are emitted: nine selected ops (the stem shortcut conv, the
five input projections that read an already-quantized level, and the three CSP `conv2`
branches) consume only tensors an earlier selected op already quantized, while four
residual `Add`s consume two fresh tensors each — 66 - 9 + 4 = 61. `-e` follows the same
rule (170 selected, 165 edges). This is the quantizer's semantics, not a lost node; the
structural gate encodes 61/118 and 165/301.

Weights are quantized at build time: the float initializer is replaced by an int8 copy
plus a DequantizeLinear. Biases stay float32 (TensorRT's parser rejects INT32 bias, and
float is valid because both DQ outputs are float).
"""

from __future__ import annotations

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh
from onnx import TensorProto

from mdv6.quant.scheme import QuantScheme
from mdv6.quant.select import float_tensors, select_nodes, tensor_types

STORAGE = np.int8
QOPS = ("QuantizeLinear", "DequantizeLinear")


def plan_pairs(model: onnx.ModelProto, scheme: QuantScheme) -> list[str]:
    """Tensor edges that will carry a Q/DQ pair, in graph order.

    Used by calibration to know exactly which tensors to observe and by the rewriter to
    keep naming deterministic. Edges whose scale is absent are skipped, matching the
    rewrite.
    """
    types = tensor_types(model)
    float_names = float_tensors(types)
    init_names = {init.name for init in model.graph.initializer}
    targets = select_nodes(model, scheme, float_names)
    consumers = _consumers(model)
    graph_outputs = {output.name for output in model.graph.output}

    def in_scope(node_name: str) -> bool:
        return not scheme.include_paths or any(path in node_name for path in scheme.include_paths)

    def crosses_boundary(tensor: str) -> bool:
        if tensor in graph_outputs:
            return True
        return any(not in_scope(node.name) for node in consumers.get(tensor, ()))

    renamed = _renamed_outputs(scheme, targets, float_names, crosses_boundary)

    edges: list[str] = []
    seen: set[str] = set()
    for node in model.graph.node:
        if node.name not in targets:
            continue
        for name in node.input:
            if not name or name not in float_names or name in init_names:
                continue
            if name in seen or name in renamed:
                continue
            seen.add(name)
            edges.append(name)
        out = node.output[0]
        if out in renamed and out not in seen:
            seen.add(out)
            edges.append(out)
    return edges


def apply_qdq(
    model: onnx.ModelProto,
    scheme: QuantScheme,
    activation_scales: dict[str, float],
    weight_scales: dict[str, float],
    skipped_weights: set[str] | None = None,
) -> onnx.ModelProto:
    """Return a new graph with explicit Q/DQ for ``scheme``.

    Args:
        model: Raw fp32 base graph (no Q/DQ yet).
        scheme: Declarative quantization design.
        activation_scales: Final per-tensor activation scales.
        weight_scales: Final per-tensor scales for Conv/Gemm weight initializers.
        skipped_weights: Initializers known to be all-zero and deliberately left float.

    Returns:
        The quantized graph, shape-inferred and checker-validated.

    Raises:
        ValueError: A float weight initializer has no scale and is not marked skipped,
            or the input graph already contains Q/DQ.
    """
    existing = [node.name for node in model.graph.node if node.op_type in QOPS]
    if existing:
        raise ValueError(
            f"source graph already contains {len(existing)} Q/DQ nodes (first: {existing[0]})"
        )

    skipped_weights = skipped_weights or set()
    types = tensor_types(model)
    float_names = float_tensors(types)
    init_map = {init.name: init for init in model.graph.initializer}
    targets = select_nodes(model, scheme, float_names)
    if not targets:
        raise ValueError(f"scheme {scheme.name!r} selected no nodes")

    graph_outputs = {output.name for output in model.graph.output}
    consumers = _consumers(model)

    def in_scope(node_name: str) -> bool:
        return not scheme.include_paths or any(path in node_name for path in scheme.include_paths)

    def crosses_boundary(tensor: str) -> bool:
        if tensor in graph_outputs:
            return True
        return any(not in_scope(node.name) for node in consumers.get(tensor, ()))

    renamed = {
        out
        for out in _renamed_outputs(scheme, targets, float_names, crosses_boundary)
        if out in activation_scales
    }

    new_nodes: list[onnx.NodeProto] = []
    new_inits: list[onnx.TensorProto] = list(model.graph.initializer)
    pairs: dict[str, str] = {}
    made_scales: set[str] = set()

    def scalar_init(name: str, value: float, dtype: np.dtype | type) -> onnx.TensorProto:
        return onh.from_array(np.asarray(value, dtype=dtype), name=name)

    def ensure_pair(name: str, q_input: str | None = None) -> str:
        if name in pairs:
            return pairs[name]
        q_in = q_input or name
        # A pair on a selected output is what renames the tensor to `__raw`; the DQ must
        # then hand the original name back. Otherwise it must not collide with the
        # producer (an fp32 tensor keeps its name).
        dq_out = name if (name in renamed or name in graph_outputs) else name + "__dq_fp32"
        scale_name = name + "__scale"
        if scale_name not in made_scales:
            new_inits.append(scalar_init(scale_name, float(activation_scales[name]), np.float32))
            new_inits.append(scalar_init(name + "__zp", scheme.zero_point, STORAGE))
            made_scales.add(scale_name)
        q_out = name + "__q_int8"
        new_nodes.append(
            oh.make_node(
                "QuantizeLinear",
                [q_in, scale_name, name + "__zp"],
                [q_out],
                name=name + "__QuantizeLinear",
            )
        )
        new_nodes.append(
            oh.make_node(
                "DequantizeLinear",
                [q_out, scale_name, name + "__zp"],
                [dq_out],
                name=name + "__DequantizeLinear",
            )
        )
        pairs[name] = dq_out
        return dq_out

    quantized_weights = 0
    for node in model.graph.node:
        if node.name not in targets:
            new_nodes.append(node)
            continue

        new_inputs: list[str] = []
        for index, name in enumerate(node.input):
            if not name:
                new_inputs.append(name)
                continue
            if name in init_map:
                if init_map[name].data_type != TensorProto.FLOAT:
                    new_inputs.append(name)
                    continue
                array = onh.to_array(init_map[name]).astype(np.float32)
                if array.ndim == 1 or (node.op_type == "Conv" and index >= 2) or array.size == 0:
                    new_inputs.append(name)  # bias / scalar / empty: stays float32
                    continue
                if name in skipped_weights:
                    new_inputs.append(name)
                    continue
                if name not in weight_scales:
                    raise ValueError(
                        f"{node.name}: weight initializer {name!r} has no scale in the "
                        f"scales artifact and is not marked skipped"
                    )
                scale = float(weight_scales[name])
                # Round on the float64 grid: dividing a float32 array by a Python float
                # rounds at the float32 halfway point first, which moves a weight code by
                # one on tensors whose scaled value lands exactly on .5 (6 of 57 conv
                # weights in the reference H_c graph). The committed scales artifact
                # reproduces the float64 result.
                codes = np.clip(np.round(array.astype(np.float64) / scale), -128, 127).astype(
                    STORAGE
                )
                new_inits.append(onh.from_array(codes, name=name + "__q"))
                new_inits.append(scalar_init(name + "__scale", scale, np.float32))
                new_inits.append(scalar_init(name + "__zp", scheme.zero_point, STORAGE))
                new_nodes.append(
                    oh.make_node(
                        "DequantizeLinear",
                        [name + "__q", name + "__scale", name + "__zp"],
                        [name + "__dq_fp32"],
                        name=name + "__DequantizeLinear",
                    )
                )
                quantized_weights += 1
                new_inputs.append(name + "__dq_fp32")
                continue
            if name in float_names:
                if name not in activation_scales:
                    new_inputs.append(name)  # never observed (dead/zero tensor)
                    continue
                new_inputs.append(ensure_pair(name))
                continue
            new_inputs.append(name)  # coordinate / int tensor

        out = node.output[0]
        rewritten = oh.make_node(
            node.op_type, new_inputs, [out + "__raw" if out in renamed else out], name=node.name
        )
        rewritten.attribute.extend(node.attribute)
        new_nodes.append(rewritten)

        if out in renamed:
            ensure_pair(out, q_input=out + "__raw")

    graph = oh.make_graph(
        new_nodes,
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output),
        new_inits,
    )
    quantized = oh.make_model(graph, opset_imports=model.opset_import)
    quantized.ir_version = model.ir_version
    quantized = onnx.shape_inference.infer_shapes(quantized, data_prop=True)
    onnx.checker.check_model(quantized)
    if quantized_weights == 0:
        raise ValueError("no weights were quantized; scheme is not a conv/linear pattern")
    return quantized


def _renamed_outputs(
    scheme: QuantScheme,
    targets: dict[str, onnx.NodeProto],
    float_names: set[str],
    crosses_boundary: object,
) -> set[str]:
    """Selected outputs that get their own pair and are renamed to ``__raw``."""
    renamed: set[str] = set()
    if scheme.placement == "module_input":
        return renamed
    for node in targets.values():
        out = node.output[0]
        if out not in float_names:
            continue
        if scheme.placement == "region_input" and not crosses_boundary(out):  # type: ignore[operator]
            continue
        renamed.add(out)
    return renamed


def _consumers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)
    return consumers


def count_qdq(model: onnx.ModelProto) -> tuple[int, int]:
    """Return ``(QuantizeLinear, DequantizeLinear)`` node counts."""
    q = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    return q, dq
