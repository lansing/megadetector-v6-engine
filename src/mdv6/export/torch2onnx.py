"""Checkpoint -> ONNX export for RT-DETR.

The base export is always canonical: input ``images`` (NCHW, 0-1 float32), outputs
``pred_logits`` and ``pred_boxes``. Precision conversion and any output-format merge are
separate steps, which is what keeps int8 quantization possible later and what the H_c
contract was measured on.

Input transforms (uint8 / NHWC / denormalised) are **not** applied here. They live in
the format stage (``mdv6 format --input-uint8/--input-nhwc``) so that the canonical graph
stays byte-identical to the committed contract and to the graph the bundled scales were
derived from.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from mdv6.errors import VerificationError

DEFAULT_OPSET = 21
INPUT_NAME = "images"
OUTPUT_NAMES = ["pred_logits", "pred_boxes"]
FP16_BLOCK_LIST = ["GatherElements", "TopK", "ArgMax", "Sigmoid"]


def artifact_name(model_key: str, precision: str) -> str:
    """Default artifact filename, e.g. ``rtdetr-c_fp32_base.onnx``."""
    return f"{model_key}_{precision}_base.onnx"


class ExportWrapper(nn.Module):
    """Wrap the detector into the raw two-output ONNX contract.

    ``self.model`` is the module the ONNX exporter sees, so node names keep the
    ``/model/backbone/...`` prefix that the reference graph and H_c scales use.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pred_logits, pred_boxes)`` for a canonical NCHW float input."""
        out = self.model(images)
        return out["pred_logits"], out["pred_boxes"]


def export_onnx(
    model: nn.Module,
    output_path: Path,
    *,
    precision: str = "fp32",
    input_size: int = 640,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export ``model`` to ``output_path`` and return the path written.

    Args:
        model: Deployed, eval-mode RT-DETR (RepVgg branches already fused).
        output_path: Destination ``.onnx`` file.
        precision: ``fp32`` or ``fp16``.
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

    model.eval()
    wrapper = ExportWrapper(model).eval()

    channels = 3
    dummy = torch.zeros(1, channels, input_size, input_size, dtype=torch.float32)

    # Export and (for fp16) convert into a temp sibling, replacing the
    # destination only after the finished graph passes the checker. A
    # failed conversion must never leave a half-converted (FP32) file at
    # the FP16 path, where existence-based reuse would accept it.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        torch.onnx.export(
            wrapper,
            (dummy,),
            f=str(tmp_path),
            opset_version=opset,
            dynamo=False,
            input_names=[INPUT_NAME],
            output_names=OUTPUT_NAMES,
        )
        wrapper.eval()
        if not tmp_path.exists():
            raise VerificationError(f"ONNX export did not produce {tmp_path}")
        onnx.checker.check_model(onnx.load(str(tmp_path)))
        if precision == "fp16":
            _convert_fp16(tmp_path)
        tmp_path.replace(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return output_path


def _topological_sort(model: onnx.ModelProto) -> onnx.ModelProto:
    """Reorder ``model.graph.node`` in place so producers precede consumers.

    ``onnxruntime.transformers`` leaves the I/O Casts at the end of the
    node list; in place, not a rebuild, so model metadata survives.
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


def _convert_fp16(path: Path) -> None:
    """Convert a float32 graph to float16 internals, keeping float32 I/O."""
    from onnxruntime.transformers import float16

    model = onnx.load(str(path))
    converted = float16.convert_float_to_float16(
        model, keep_io_types=True, node_block_list=FP16_BLOCK_LIST
    )
    converted = _topological_sort(converted)
    onnx.checker.check_model(converted)
    onnx.save_model(converted, str(path))


def sha256_file(path: Path) -> str:
    """Hex SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
