"""Shared ONNX Runtime static QDQ helpers.

Factored out of ``mdv6.quant.yolov10`` so YOLOv9 (explicit node selection)
and YOLOv10 (all Conv nodes) share one staging/calibration/post-processing
path. YOLOv10's defaults are unchanged by this extraction: it still passes
``op_types_to_quantize=["Conv"]``, per-channel weights, symmetric
activations, bias restore and input-quantization stripping.

Callers own input validation, calibration-image selection and the
calibration reader; this module owns only the quantize_static rewrite,
bias restore, optional input stripping, checker validation and atomic
promotion. A failed rewrite never replaces a previous artifact.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import onnx

from mdv6.errors import VerificationError


def topological_sort(model: onnx.ModelProto) -> onnx.ModelProto:
    """Reorder ``model.graph.node`` in place so producers precede consumers.

    In place, not a rebuild: reconstructing the model would drop model
    metadata (license, checkpoint provenance) set by the exporter.
    """
    available = {value.name for value in model.graph.input}
    available |= {init.name for init in model.graph.initializer}
    remaining = list(model.graph.node)
    ordered: list[onnx.NodeProto] = []
    while remaining:
        progressed = False
        for node in list(remaining):
            if all(not name or name in available for name in node.input):
                ordered.append(node)
                available.update(node.output)
                remaining.remove(node)
                progressed = True
        if not progressed:
            ordered.extend(remaining)  # checker will report the cycle
            break
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    return model


def atomic_save(model: onnx.ModelProto, output: Path) -> None:
    """Save ``model`` to a temp file beside ``output`` and promote it atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        Path(tmp_name).replace(output)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def dedupe_opset_imports(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop duplicate (domain, version) opset entries, in place.

    Compose-merged exports declare the default-domain opset twice; the ORT
    quantizer requires exactly one ai.onnx entry.
    """
    seen: set[tuple[str, int]] = set()
    unique: list[onnx.OperatorSetIdProto] = []
    for imp in model.opset_import:
        if (imp.domain, imp.version) not in seen:
            seen.add((imp.domain, imp.version))
            unique.append(imp)
    del model.opset_import[:]
    model.opset_import.extend(unique)
    return model


def stamp_profile(model: onnx.ModelProto, profile: str) -> None:
    """Record the INT8 profile so matrix reuse can be keyed on it."""
    for prop in model.metadata_props:
        if prop.key == "mdv6.quant.profile":
            prop.value = profile
            return
    entry = model.metadata_props.add()
    entry.key, entry.value = "mdv6.quant.profile", profile


def restore_fp32_biases(result: onnx.ModelProto, source: onnx.ModelProto) -> None:
    """Undo ORT's bias quantization: Conv biases stay fp32 constants.

    ``quantize_static`` wraps Conv biases in Q/DQ pairs, which TensorRT
    rejects (a DequantizeLayer may only consume activation datatypes).
    The reference quantizer keeps bias as INT32 inside the Conv; fp32 is
    the safe interim. Rewire each quantized bias back to the source
    initializer and drop the now-dead Q/DQ nodes.
    """
    producers = {out: node for node in result.graph.node for out in node.output}
    source_inits = {t.name: t for t in source.graph.initializer}
    dead: set[int] = set()
    for node in result.graph.node:
        if node.op_type != "Conv" or len(node.input) < 3 or not node.input[2]:
            continue
        dq = producers.get(node.input[2])
        if dq is None or dq.op_type != "DequantizeLinear" or not dq.input:
            continue
        # ORT quantizes the bias initializer in place (``<name>_quantized``
        # INT8 initializer + scale), not via a QuantizeLinear node.
        base_name = dq.input[0].removesuffix("_quantized")
        if base_name not in source_inits:
            continue
        original = source_inits[base_name]
        if original.data_type != onnx.TensorProto.FLOAT:
            continue
        node.input[2] = original.name
        existing = next((t for t in result.graph.initializer if t.name == original.name), None)
        if existing is None:
            restored = onnx.TensorProto()
            restored.CopyFrom(original)
            result.graph.initializer.append(restored)
        else:
            existing.CopyFrom(original)
        dead.add(id(dq))
    if dead:
        kept = [n for n in list(result.graph.node) if id(n) not in dead]
        del result.graph.node[:]
        result.graph.node.extend(kept)


def strip_input_quantization(result: onnx.ModelProto) -> None:
    """Drop Q/DQ pairs on the preprocessor chain feeding the first Conv.

    ORT quantizes the graph input activation itself, which TensorRT
    rejects (unsupported UINT8 input type under --int8). A pair is stripped
    only when its Q input traces back to a graph input through
    Cast/Transpose/Div/Identity/Reshape nodes.
    """
    producers = {out: node for node in result.graph.node for out in node.output}
    input_names = {value.name for value in result.graph.input}
    dead: set[int] = set()
    for node in list(result.graph.node):
        if node.op_type != "DequantizeLinear" or not node.input:
            continue
        qnode = producers.get(node.input[0])
        if qnode is None or qnode.op_type != "QuantizeLinear" or not qnode.input:
            continue
        cursor = qnode.input[0]
        while cursor not in input_names:
            producer = producers.get(cursor)
            if producer is None or producer.op_type not in {
                "Cast",
                "Transpose",
                "Div",
                "Identity",
                "Reshape",
            }:
                break
            cursor = producer.input[0] if producer.input else ""
        else:
            # Reached a graph input through preprocessor nodes only.
            consumers = [n for n in result.graph.node if node.output[0] in n.input]
            for consumer in consumers:
                for index, value in enumerate(consumer.input):
                    if value == node.output[0]:
                        consumer.input[index] = qnode.input[0]
            dead.add(id(qnode))
            dead.add(id(node))
    if dead:
        kept = [n for n in list(result.graph.node) if id(n) not in dead]
        del result.graph.node[:]
        result.graph.node.extend(kept)


def quantize_static_qdq(
    source: Path,
    output: Path,
    *,
    reader: object,
    op_types_to_quantize: Sequence[str],
    nodes_to_quantize: Sequence[str] | None = None,
    per_channel: bool = True,
    activation_type: str = "QInt8",
    weight_type: str = "QInt8",
    extra_options: dict[str, object] | None = None,
    bias_hook: Callable[[onnx.ModelProto, onnx.ModelProto], None] | None = None,
    strip_input_hook: Callable[[onnx.ModelProto], None] | None = None,
    stamp: str | None = None,
) -> Path:
    """Quantize ``source`` with ORT static QDQ and atomically promote ``output``.

    ``bias_hook(result, source)`` and ``strip_input_hook(result)`` run on
    the staged model before validation; pass the module-level helpers
    (``restore_fp32_biases`` / ``strip_input_quantization``) or wrappers.
    """
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    type_map = {"QInt8": QuantType.QInt8, "QUInt8": QuantType.QUInt8}
    model = onnx.load(str(source), load_external_data=False)
    dedupe_opset_imports(model)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        staged = staging / output.name
        kwargs: dict[str, object] = {
            "model_input": model,
            "model_output": str(staged),
            "calibration_data_reader": reader,
            "quant_format": QuantFormat.QDQ,
            "weight_type": type_map[weight_type],
            "activation_type": type_map[activation_type],
            "per_channel": per_channel,
            "op_types_to_quantize": list(op_types_to_quantize),
            "calibrate_method": CalibrationMethod.MinMax,
        }
        if nodes_to_quantize is not None:
            kwargs["nodes_to_quantize"] = list(nodes_to_quantize)
        if extra_options:
            kwargs["extra_options"] = extra_options
        quantize_static(**kwargs)
        result = onnx.load(str(staged), load_external_data=False)
        if bias_hook is not None:
            bias_hook(result, onnx.load(str(source)))
        if strip_input_hook is not None:
            strip_input_hook(result)
        q = sum(1 for node in result.graph.node if node.op_type == "QuantizeLinear")
        dq = sum(1 for node in result.graph.node if node.op_type == "DequantizeLinear")
        if q == 0 or dq == 0:
            raise VerificationError(f"INT8 quantization inserted no Q/DQ nodes ({q} Q, {dq} DQ)")
        try:
            onnx.checker.check_model(result)
        except onnx.checker.ValidationError as exc:
            raise VerificationError(f"INT8 graph failed the checker: {exc}") from exc
        if stamp:
            stamp_profile(result, stamp)
        onnx.save(result, str(staged))
        staged.replace(output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output
