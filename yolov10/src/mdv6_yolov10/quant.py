"""YOLOv10 INT8 QDQ quantization (ported from pytorch-wildlife-onnx).

The ``blanket`` profile (default) quantizes Conv, Add and MaxPool nodes;
the ``conv`` profile quantizes Conv nodes only. Nodes in
``model.0`` (first 3-channel Conv), ``model.10`` (PSA attention) and
``model.23`` (detection head) are always excluded. Conv weights are
per-channel symmetric INT8; activations are per-tensor symmetric INT8
(zero point 0). Conv biases stay float32 inside the Conv node so
TensorRT can fuse the output DQ and following SiLU into the epilogue
(the reference found TRT's parser rejects INT32 bias).

Calibration is a single ORT pass over the committed calibration set:
each target node's dynamic activation inputs and output are exposed as
extra graph outputs and their running max-abs is collected.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnx
from mdv6.errors import UsageError, VerificationError
from onnx import TensorProto, helper, numpy_helper

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

SUPPORTED_SIDES = (320, 448, 640)
INPUT_MODES = ("uint8-nhwc", "fp32-nchw")

QUANT_PROFILES: dict[str, list[str]] = {
    "conv": ["Conv"],
    # Add Q/DQ makes shortcut tensors INT8 for the next Conv, eliminating
    # TRT Reformatting CopyNodes on residual paths. Concat is excluded:
    # the following Conv's input Q already quantizes it.
    "blanket": ["Conv", "Add", "MaxPool"],
}

INT8_EXCLUDES: list[str] = ["model.0", "model.10", "model.23"]


def quantize_yolov10_int8(
    source: Path,
    output: Path,
    *,
    side: int,
    input_mode: str,
    calib_dir: Path | None = None,
    max_images: int = 32,
    profile: str = "blanket",
) -> Path:
    """Write ``source`` as an INT8 QDQ graph using ``profile``."""
    if not source.is_file():
        raise UsageError(f"source ONNX not found: {source}")
    if side not in SUPPORTED_SIDES:
        raise UsageError(f"unsupported side {side}; expected one of {SUPPORTED_SIDES}")
    if input_mode not in INPUT_MODES:
        raise UsageError(f"unsupported input mode {input_mode!r}; expected one of {INPUT_MODES}")
    if profile not in QUANT_PROFILES:
        raise UsageError(
            f"unsupported quant profile {profile!r}; expected one of {sorted(QUANT_PROFILES)}"
        )

    from mdv6 import paths

    root = calib_dir or paths.calib_dir()
    images = sorted(root.rglob("*.jpg")) + sorted(root.rglob("*.png"))
    if not images:
        raise UsageError(
            f"no calibration images under {root}; run 'mdv6 fetch-calib' first or pass --calib-dir"
        )
    stride = max(1, len(images) // max_images)
    images = images[::stride][:max_images]

    model = onnx.load(str(source), load_external_data=False)
    # compose-merged exports declare the default-domain opset twice.
    seen: set[tuple[str, int]] = set()
    unique: list[onnx.OperatorSetIdProto] = []
    for imp in model.opset_import:
        if (imp.domain, imp.version) not in seen:
            seen.add((imp.domain, imp.version))
            unique.append(imp)
    del model.opset_import[:]
    model.opset_import.extend(unique)

    targets = _select_targets(model, QUANT_PROFILES[profile])
    if not targets:
        raise VerificationError(f"profile {profile!r} selected no nodes to quantize")
    scales = _calibrate(model, targets, images, side=side, input_mode=input_mode)
    replaced_weights: list[str] = []
    for target in targets:
        node = next(n for n in model.graph.node if n.name == target.name)
        _wrap_node(model, node, *scales[target.name])
        if node.op_type == "Conv":
            replaced_weights.append(node.input[1])
    _drop_replaced_weights(model, replaced_weights)

    q = sum(1 for n in model.graph.node if n.op_type == "QuantizeLinear")
    dq = sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear")
    if q == 0 or dq == 0:
        raise VerificationError(f"blanket quantization inserted no Q/DQ nodes ({q} Q, {dq} DQ)")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise VerificationError(f"blanket INT8 graph failed the checker: {exc}") from exc
    _stamp_profile(model, profile)

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        Path(tmp_name).replace(output)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return output


def _stamp_profile(model: onnx.ModelProto, profile: str) -> None:
    """Record the INT8 profile so reuse can be keyed on it (plan §6)."""
    for prop in model.metadata_props:
        if prop.key == "mdv6.quant.profile":
            prop.value = profile
            return
    entry = model.metadata_props.add()
    entry.key, entry.value = "mdv6.quant.profile", profile


def _drop_replaced_weights(model: onnx.ModelProto, names: Sequence[str]) -> None:
    """Remove replaced FP32 weight initializers that nothing references.

    A replaced weight is kept if another node still consumes it or a
    graph output exposes it.
    """
    referenced = {inp for node in model.graph.node for inp in node.input}
    referenced.update(value.name for value in model.graph.output)
    drop = {name for name in names if name not in referenced}
    if drop:
        kept = [t for t in model.graph.initializer if t.name not in drop]
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)


def _select_targets(model: onnx.ModelProto, op_types: Sequence[str]) -> list[onnx.NodeProto]:
    targets: list[onnx.NodeProto] = []
    for op_type in op_types:
        targets.extend(
            node
            for node in model.graph.node
            if node.op_type == op_type and not any(ex in node.name for ex in INT8_EXCLUDES)
        )
    return targets


def _dynamic_inputs(node: onnx.NodeProto, initializers: set[str]) -> list[str]:
    if node.op_type == "Conv":
        return [node.input[0]]
    return [inp for inp in node.input if inp and inp not in initializers]


def _calibration_frames(
    images: Sequence[Path], *, side: int, input_mode: str
) -> Iterator[np.ndarray]:
    from PIL import Image

    for path in images:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB").resize((side, side), Image.Resampling.BILINEAR))
        if input_mode == "uint8-nhwc":
            yield array[None]
        else:
            yield np.ascontiguousarray(array[None].astype("float32").transpose(0, 3, 1, 2) / 255.0)


def _calibrate(
    model: onnx.ModelProto,
    targets: Sequence[onnx.NodeProto],
    images: Sequence[Path],
    *,
    side: int,
    input_mode: str,
) -> dict[str, tuple[list[float], float]]:
    """Single ORT pass collecting running max-abs per observed tensor."""
    import onnxruntime as ort

    initializers = {init.name for init in model.graph.initializer}
    existing_outputs = {value.name for value in model.graph.output}
    observe: dict[str, tuple[list[str], str]] = {}
    extra_outputs: list[onnx.ValueInfoProto] = []
    # Every observed tensor is fetched, whether or not it is already a
    # graph output; existing_outputs only suppresses duplicate output
    # declarations.
    seen: set[str] = set()
    for node in targets:
        inputs = _dynamic_inputs(node, initializers)
        observe[node.name] = (inputs, node.output[0])
        for tensor in [*inputs, node.output[0]]:
            if tensor not in seen:
                seen.add(tensor)
                if tensor not in existing_outputs:
                    extra_outputs.append(
                        helper.make_tensor_value_info(tensor, TensorProto.FLOAT, None)
                    )
    calib_graph = helper.make_graph(
        list(model.graph.node),
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output) + extra_outputs,
        list(model.graph.initializer),
    )
    calib_model = helper.make_model(calib_graph, opset_imports=model.opset_import)
    calib_model.ir_version = model.ir_version
    fd, tmp_path = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)
    try:
        onnx.save(calib_model, tmp_path)
        session = ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])
    finally:
        Path(tmp_path).unlink()

    input_name = session.get_inputs()[0].name
    fetch = sorted(seen)
    running_max = {tensor: 0.0 for tensor in fetch}
    for frame in _calibration_frames(images, side=side, input_mode=input_mode):
        for tensor, array in zip(fetch, session.run(fetch, {input_name: frame}), strict=True):
            running_max[tensor] = max(running_max[tensor], float(np.max(np.abs(array))))
    return {
        name: (
            [_scale(running_max[tensor]) for tensor in inputs],
            _scale(running_max[output]),
        )
        for name, (inputs, output) in observe.items()
    }


def _scale(max_abs: float) -> float:
    return max_abs / 127.0 if max_abs > 0 else 1.0 / 127.0


def _scalar_init(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name=name)


def _qdq_pair(
    tensor_name: str, scale_name: str, zp_name: str, nodes: list[onnx.NodeProto], prefix: str
) -> str:
    q_out = f"{prefix}__{tensor_name}__q_int8"
    dq_out = f"{prefix}__{tensor_name}__dq_fp32"
    nodes.append(
        helper.make_node(
            "QuantizeLinear",
            [tensor_name, scale_name, zp_name],
            [q_out],
            name=f"{prefix}__{tensor_name}__QuantizeLinear",
        )
    )
    nodes.append(
        helper.make_node(
            "DequantizeLinear",
            [q_out, scale_name, zp_name],
            [dq_out],
            name=f"{prefix}__{tensor_name}__DequantizeLinear",
        )
    )
    return dq_out


def _wrap_node(
    model: onnx.ModelProto,
    node: onnx.NodeProto,
    in_scales: list[float],
    out_scale: float,
) -> None:
    """Insert Q/DQ pairs around ``node`` in place, following the reference."""
    graph = model.graph
    index = next(i for i, candidate in enumerate(graph.node) if candidate is node)
    init_map = {init.name: init for init in graph.initializer}
    prefix = node.name
    zp_name = f"{prefix}__zp_int8"
    out_scale_name = f"{prefix}__out_scale"
    graph.initializer.append(_scalar_init(zp_name, np.array(0, dtype=np.int8)))
    graph.initializer.append(_scalar_init(out_scale_name, np.array(out_scale, dtype=np.float32)))

    new_nodes: list[onnx.NodeProto] = []
    if node.op_type == "Conv":
        act_scale_name = f"{prefix}__act_scale"
        graph.initializer.append(
            _scalar_init(act_scale_name, np.array(in_scales[0], dtype=np.float32))
        )
        x_dq = _qdq_pair(node.input[0], act_scale_name, zp_name, new_nodes, prefix)
        weight = np.asarray(numpy_helper.to_array(init_map[node.input[1]]), dtype=np.float32)
        w_scale = np.max(np.abs(weight), axis=tuple(range(1, weight.ndim))).astype(np.float32)
        w_scale = np.where(w_scale > 0, w_scale / 127.0, np.float32(1.0 / 127.0))
        w_int8 = np.clip(
            np.round(weight / w_scale.reshape(-1, *([1] * (weight.ndim - 1)))),
            -128,
            127,
        ).astype(np.int8)
        w_int8_name = node.input[1] + "__int8"
        w_scale_name = node.input[1] + "__scale"
        w_zp_name = node.input[1] + "__zp_int8"
        graph.initializer.append(numpy_helper.from_array(w_int8, name=w_int8_name))
        graph.initializer.append(numpy_helper.from_array(w_scale, name=w_scale_name))
        graph.initializer.append(
            numpy_helper.from_array(np.zeros_like(w_scale, dtype=np.int8), name=w_zp_name)
        )
        w_dq_out = node.input[1] + "__dq_fp32"
        weight_dq = helper.make_node(
            "DequantizeLinear",
            [w_int8_name, w_scale_name, w_zp_name],
            [w_dq_out],
            name=node.input[1] + "__DequantizeLinear",
            axis=0,
        )
        new_nodes.append(weight_dq)
        inputs = [x_dq, w_dq_out]
        if len(node.input) > 2 and node.input[2]:
            inputs.append(node.input[2])  # bias stays float32 inside Conv
    elif node.op_type == "MaxPool":
        act_scale_name = f"{prefix}__act_scale"
        graph.initializer.append(
            _scalar_init(act_scale_name, np.array(in_scales[0], dtype=np.float32))
        )
        inputs = [_qdq_pair(node.input[0], act_scale_name, zp_name, new_nodes, prefix)]
    elif node.op_type == "Add":
        # in_scales covers only dynamic inputs (see _dynamic_inputs);
        # constant operands pass through unchanged and do not consume
        # a scale, so track the dynamic cursor separately from the
        # original input position.
        inputs = []
        dynamic = 0
        for i, inp in enumerate(node.input):
            if inp in init_map:
                inputs.append(inp)
                continue
            scale_name = f"{prefix}__in{i}_scale"
            graph.initializer.append(
                _scalar_init(scale_name, np.array(in_scales[dynamic], dtype=np.float32))
            )
            inputs.append(_qdq_pair(inp, scale_name, zp_name, new_nodes, f"{prefix}__in{i}"))
            dynamic += 1
    else:  # pragma: no cover - _select_targets only yields profile op types
        raise UsageError(f"blanket quantization does not support {node.op_type}")

    raw_out = node.output[0] + "__raw"
    wrapped = helper.make_node(node.op_type, inputs, [raw_out], name=node.name)
    wrapped.attribute.extend(node.attribute)
    new_nodes.append(wrapped)
    q_out = raw_out + "__q_int8"
    new_nodes.append(
        helper.make_node(
            "QuantizeLinear",
            [raw_out, out_scale_name, zp_name],
            [q_out],
            name=node.output[0] + "__out_QuantizeLinear",
        )
    )
    new_nodes.append(
        helper.make_node(
            "DequantizeLinear",
            [q_out, out_scale_name, zp_name],
            [node.output[0]],
            name=node.output[0] + "__out_DequantizeLinear",
        )
    )
    del graph.node[index]
    for offset, new_node in enumerate(new_nodes):
        graph.node.insert(index + offset, new_node)
