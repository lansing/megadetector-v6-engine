"""FP16 and INT8 quantization of YOLOv10-C ONNX graphs.

Both are precision conversions of an already-exported FP32 graph, in the
shared Apache-2.0 package: no Ultralytics, no Torch.

FP16 uses ONNX Runtime's ``convert_float_to_float16`` with graph I/O
preserved (uint8 NHWC input stays uint8, det output stays float32), as
for RT-DETR. FP16 compute in the detection head is safe; a random-noise
frame is *not* a valid parity test (all 300 rows are low-confidence
junk whose order shuffles), so parity is checked on real images.

INT8 inserts QDQ via ONNX Runtime's quantizer: per-channel QUINT8
weights, per-tensor QUINT8 activations, calibrated on the committed
calibration set. Only ``Conv`` nodes are quantized; the detection head's
MatMul/Gemm decode stays fp32 (quantizing it collapsed confidences).
Accuracy qualification is the §5.3 gate, not this stage. The graph stays
self-contained (no external data) and the input preset (uint8 NHWC or
fp32 NCHW) is preserved.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.export.torch2onnx import FP16_BLOCK_LIST

SUPPORTED_SIDES = (320, 448, 640)
INPUT_MODES = ("uint8-nhwc", "fp32-nchw")


def _topological_sort(model: onnx.ModelProto) -> onnx.ModelProto:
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


def convert_to_fp16(source: Path, output: Path) -> Path:
    """Write ``source`` as an FP16 graph, keeping graph I/O types."""
    if not source.is_file():
        raise UsageError(f"source ONNX not found: {source}")
    from onnxruntime.transformers import float16

    model = onnx.load(str(source), load_external_data=False)
    converted = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=FP16_BLOCK_LIST
    )
    # ORT inserts casts for blocked ops after their consumers; re-sort.
    converted = _topological_sort(converted)
    try:
        onnx.checker.check_model(converted)
    except onnx.checker.ValidationError as exc:
        raise VerificationError(f"FP16 conversion failed the checker: {exc}") from exc
    _atomic_save(converted, output)
    return output


def _atomic_save(model: onnx.ModelProto, output: Path) -> None:
    """Save ``model`` to a temp file beside ``output`` and promote it.

    A failed conversion never replaces a previous artifact: the caller
    validates before this runs, and the rename is atomic.
    """
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        Path(tmp_name).replace(output)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class _CalibrationReader:
    """Yield calibration frames in the graph's input preset."""

    def __init__(self, images: Sequence[Path], *, side: int, input_mode: str) -> None:
        self._images = list(images)
        self._side = side
        self._input_mode = input_mode
        self._index = 0
        self._name: str | None = None

    def set_name(self, name: str) -> None:  # onnxruntime API
        self._name = name

    def get_next(self) -> dict[str, object] | None:
        if self._index >= len(self._images):
            return None
        import numpy as np
        from PIL import Image

        image = Image.open(self._images[self._index]).convert("RGB")
        image = image.resize((self._side, self._side), Image.Resampling.BILINEAR)
        array = np.array(image)
        self._index += 1
        if self._input_mode == "uint8-nhwc":
            return {self._name: array[None]}  # type: ignore[dict-item]
        return {self._name: array[None].astype("float32").transpose(0, 3, 1, 2) / 255.0}  # type: ignore[dict-item]


def quantize_int8(
    source: Path,
    output: Path,
    *,
    side: int,
    input_mode: str,
    calib_dir: Path | None = None,
    max_images: int = 32,
) -> Path:
    """Write ``source`` as a QDQ INT8 graph calibrated on real images."""
    if not source.is_file():
        raise UsageError(f"source ONNX not found: {source}")
    if side not in SUPPORTED_SIDES:
        raise UsageError(f"unsupported side {side}; expected one of {SUPPORTED_SIDES}")
    if input_mode not in INPUT_MODES:
        raise UsageError(f"unsupported input mode {input_mode!r}; expected one of {INPUT_MODES}")
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    from mdv6 import paths

    root = calib_dir or paths.calib_dir()
    images = sorted(root.rglob("*.jpg")) + sorted(root.rglob("*.png"))
    if not images:
        raise UsageError(
            f"no calibration images under {root}; run 'mdv6 fetch-calib' first or pass --calib-dir"
        )
    # Deterministic stride sample: spread across the set, capped for speed.
    stride = max(1, len(images) // max_images)
    images = images[::stride][:max_images]

    model = onnx.load(str(source), load_external_data=False)
    # compose-merged exports declare the default-domain opset twice; the
    # ORT quantizer requires exactly one ai.onnx entry.
    seen: set[tuple[str, int]] = set()
    unique: list[onnx.OperatorSetIdProto] = []
    for imp in model.opset_import:
        if (imp.domain, imp.version) not in seen:
            seen.add((imp.domain, imp.version))
            unique.append(imp)
    del model.opset_import[:]
    model.opset_import.extend(unique)
    input_name = model.graph.input[0].name
    reader = _CalibrationReader(images, side=side, input_mode=input_mode)
    reader.set_name(input_name)

    # Stage in a temp directory on the destination filesystem: a failed
    # rewrite or validation must never replace a previous artifact, and
    # the matrix runner must not see an unverified intermediate.
    import shutil
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        staged = staging / output.name
        quantize_static(
            model_input=model,
            model_output=str(staged),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
            extra_options={"ActivationSymmetric": True},
        )
        result = onnx.load(str(staged), load_external_data=False)
        # External data on: bias restore needs the actual fp32 bytes.
        _restore_fp32_biases(result, onnx.load(str(source)))
        _strip_input_quantization(result)
        onnx.save(result, str(staged))
        q = sum(1 for node in result.graph.node if node.op_type == "QuantizeLinear")
        dq = sum(1 for node in result.graph.node if node.op_type == "DequantizeLinear")
        if q == 0 or dq == 0:
            raise VerificationError(f"INT8 quantization inserted no Q/DQ nodes ({q} Q, {dq} DQ)")
        try:
            onnx.checker.check_model(result)
        except onnx.checker.ValidationError as exc:
            raise VerificationError(f"INT8 graph failed the checker: {exc}") from exc
        _stamp_profile(result, "conv")
        onnx.save(result, str(staged))
        staged.replace(output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output


def _stamp_profile(model: onnx.ModelProto, profile: str) -> None:
    """Record the INT8 profile so matrix reuse can be keyed on it."""
    for prop in model.metadata_props:
        if prop.key == "mdv6.quant.profile":
            prop.value = profile
            return
    entry = model.metadata_props.add()
    entry.key, entry.value = "mdv6.quant.profile", profile


def _restore_fp32_biases(result: onnx.ModelProto, source: onnx.ModelProto) -> None:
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


def _strip_input_quantization(result: onnx.ModelProto) -> None:
    """Drop Q/DQ pairs on the preprocessor chain feeding the first Conv.

    ORT quantizes the graph input activation itself, which TensorRT
    rejects (unsupported UINT8 input type under --int8). The reference
    quantizer keeps the first Conv (model.0, 3-channel) unquantized
    anyway. A pair is stripped only when its Q input traces back to a
    graph input through Cast/Transpose/Div/Identity/Reshape nodes.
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


def quantized_name(source: Path, precision: str) -> Path:
    """Default output name: replace the ``_fp32_`` marker in the source stem."""
    if precision not in ("fp16", "int8"):
        raise UsageError(f"unsupported precision {precision!r}; expected fp16 or int8")
    if "_fp32_" not in source.stem:
        raise UsageError(
            f"cannot derive a {precision} name from {source.name!r}; pass -o explicitly"
        )
    return source.with_name(source.stem.replace("_fp32_", f"_{precision}_", 1) + ".onnx")
