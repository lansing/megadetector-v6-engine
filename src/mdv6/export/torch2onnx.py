"""Checkpoint -> ONNX export for RT-DETR.

The base export is always float32 and raw-output: input ``images`` (NCHW, 0-1 float),
outputs ``pred_logits`` and ``pred_boxes``. Precision conversion and any output-format
merge are separate steps, which is what keeps int8 quantization possible later and what
the H_c contract was measured on.

Input transforms (uint8 / NHWC / denormalised) are applied inside the exported wrapper,
so they are part of the graph that gets quantized — but they sit outside ``model`` and
are therefore never selected by the quantization scheme.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from mdv6.errors import VerificationError

DEFAULT_OPSET = 21
INPUT_NAME = "images"
OUTPUT_NAMES = ["pred_logits", "pred_boxes"]
FP16_BLOCK_LIST = ["GatherElements", "TopK", "ArgMax", "Sigmoid"]


@dataclass(frozen=True, slots=True)
class InputTransform:
    """Optional in-graph input preprocessing.

    Args:
        uint8: Input dtype is uint8; a Cast to float32 is inserted.
        nhwc: Input layout is ``[N, H, W, C]``; a Permute to NCHW is inserted.
        denorm: Input values are 0-255; a division by 255 is inserted.
    """

    uint8: bool = False
    nhwc: bool = False
    denorm: bool = False

    @property
    def enabled(self) -> bool:
        """True when at least one transform is requested."""
        return self.uint8 or self.nhwc or self.denorm

    @property
    def suffix(self) -> str:
        """Filename suffix describing the transforms, e.g. ``_uint8_nhwc``."""
        parts = [name for name in ("uint8", "nhwc", "denorm") if getattr(self, name)]
        return "".join(f"_{part}" for part in parts)


def artifact_name(model_key: str, precision: str, transform: InputTransform | None = None) -> str:
    """Default artifact filename, e.g. ``rtdetr-c_fp32_base_uint8.onnx``."""
    transform = transform or InputTransform()
    return f"{model_key}_{precision}_base{transform.suffix}.onnx"


class ExportWrapper(nn.Module):
    """Wrap the detector into the raw two-output ONNX contract.

    ``self.model`` is the module the ONNX exporter sees, so node names keep the
    ``/model/backbone/...`` prefix that the reference graph and H_c scales use.
    """

    def __init__(self, model: nn.Module, transform: InputTransform) -> None:
        super().__init__()
        self.model = model
        self.transform = transform

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply optional preprocessing, then return ``(pred_logits, pred_boxes)``."""
        x = images
        if self.transform.nhwc:
            x = x.permute(0, 3, 1, 2)
        if self.transform.uint8:
            x = x.to(torch.float32)
        if self.transform.denorm:
            x = x / 255.0
        out = self.model(x)
        return out["pred_logits"], out["pred_boxes"]


def export_onnx(
    model: nn.Module,
    output_path: Path,
    *,
    precision: str = "fp32",
    transform: InputTransform | None = None,
    input_size: int = 640,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export ``model`` to ``output_path`` and return the path written.

    Args:
        model: Deployed, eval-mode RT-DETR (RepVgg branches already fused).
        output_path: Destination ``.onnx`` file.
        precision: ``fp32`` or ``fp16``.
        transform: Optional in-graph input preprocessing.
        input_size: Square input side length.
        opset: ONNX opset; 21 is what H_c was measured on.

    Returns:
        ``output_path``.

    Raises:
        ValueError: Unknown precision.
        VerificationError: The exporter produced no file, or fp16 conversion failed.
    """
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"unsupported precision {precision!r}; expected fp32 or fp16")

    transform = transform or InputTransform()
    model.eval()
    wrapper = ExportWrapper(model, transform).eval()

    channels = 3
    if transform.nhwc:
        dummy = torch.zeros(1, input_size, input_size, channels, dtype=torch.uint8)
    elif transform.uint8:
        dummy = torch.zeros(1, channels, input_size, input_size, dtype=torch.uint8)
    else:
        dummy = torch.zeros(1, channels, input_size, input_size, dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        f=str(output_path),
        opset_version=opset,
        dynamo=False,
        input_names=[INPUT_NAME],
        output_names=OUTPUT_NAMES,
    )
    wrapper.eval()

    if not output_path.exists():
        raise VerificationError(f"ONNX export did not produce {output_path}")

    if precision == "fp16":
        _convert_fp16(output_path)
    return output_path


def _convert_fp16(path: Path) -> None:
    """Convert a float32 graph to float16 internals, keeping float32 I/O."""
    from onnxruntime.transformers import float16

    model = onnx.load(str(path))
    converted = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=FP16_BLOCK_LIST
    )
    onnx.save_model(converted, str(path))


def sha256_file(path: Path) -> str:
    """Hex SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
