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

from collections.abc import Sequence
from pathlib import Path

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.export.torch2onnx import FP16_BLOCK_LIST
from mdv6.quant import ort_qdq

SUPPORTED_SIDES = (320, 448, 640)
INPUT_MODES = ("uint8-nhwc", "fp32-nchw")


# Back-compat aliases: tests patch ``_restore_fp32_biases``; the shared
# implementation lives in mdv6.quant.ort_qdq.
def _topological_sort(model: onnx.ModelProto) -> onnx.ModelProto:
    return ort_qdq.topological_sort(model)


def _atomic_save(model: onnx.ModelProto, output: Path) -> None:
    ort_qdq.atomic_save(model, output)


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
    converted = ort_qdq.topological_sort(converted)
    try:
        onnx.checker.check_model(converted)
    except onnx.checker.ValidationError as exc:
        raise VerificationError(f"FP16 conversion failed the checker: {exc}") from exc
    ort_qdq.atomic_save(converted, output)
    return output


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

    reader = _CalibrationReader(images, side=side, input_mode=input_mode)
    reader.set_name(onnx.load(str(source), load_external_data=False).graph.input[0].name)
    return ort_qdq.quantize_static_qdq(
        source,
        output,
        reader=reader,
        op_types_to_quantize=["Conv"],
        per_channel=True,
        activation_type="QInt8",
        weight_type="QInt8",
        extra_options={"ActivationSymmetric": True},
        bias_hook=_restore_fp32_biases,
        strip_input_hook=ort_qdq.strip_input_quantization,
        stamp="conv",
    )


def _stamp_profile(model: onnx.ModelProto, profile: str) -> None:
    ort_qdq.stamp_profile(model, profile)


def _restore_fp32_biases(result: onnx.ModelProto, source: onnx.ModelProto) -> None:
    ort_qdq.restore_fp32_biases(result, source)


def quantized_name(source: Path, precision: str) -> Path:
    """Default output name: replace the ``_fp32_`` marker in the source stem."""
    if precision not in ("fp16", "int8"):
        raise UsageError(f"unsupported precision {precision!r}; expected fp16 or int8")
    if "_fp32_" not in source.stem:
        raise UsageError(
            f"cannot derive a {precision} name from {source.name!r}; pass -o explicitly"
        )
    return source.with_name(source.stem.replace("_fp32_", f"_{precision}_", 1) + ".onnx")
