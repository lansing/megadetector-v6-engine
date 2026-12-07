"""In-graph output converter: raw RT-DETR tensors to the shipped ``det`` contract.

    pred_logits [1,300,3] -> sigmoid -> per-query max/argmax
    pred_boxes  [1,300,4] -> cxcywh -> xyxy, scaled to 640-pixel input space
    -> det [1,300,6] = [x1, y1, x2, y2, conf, class_id]

This module is exported separately and merged **after** quantization, so its nodes stay
float32 and TensorRT keeps the quantized region untouched. That ordering is a hard rule
in the production plan, and it is what keeps post-processing from costing accuracy.

Per-query max/argmax (not a global top-k over 900 scores) mirrors the validated
prototype: the graph always emits 300 rows and the consumer thresholds them.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import onnx
import torch
import torch.nn as nn

NUM_CLASSES = 3
INPUT_SIZE = 640
OPSET = 21


class YOLOCompatibleOutputConverter(nn.Module):
    """Torch module whose only job is to be exported and merged."""

    def __init__(self, num_classes: int = NUM_CLASSES, input_size: int = INPUT_SIZE) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size

    def forward(self, pred_logits: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
        """Return ``det`` of shape ``[1, 300, 6]``."""
        scores = torch.sigmoid(pred_logits)
        conf = torch.max(scores, dim=-1, keepdim=True).values
        class_id = scores.argmax(dim=-1, keepdim=True)

        cx, cy, w, h = (pred_boxes[..., i] for i in range(4))
        boxes = torch.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dim=-1)
        boxes = boxes * float(self.input_size)
        return torch.cat([boxes, conf, class_id.to(torch.float32)], dim=-1)


def export_converter(
    path: Path, *, num_classes: int = NUM_CLASSES, input_size: int = INPUT_SIZE
) -> Path:
    """Export the converter to a standalone ONNX file."""
    converter = YOLOCompatibleOutputConverter(num_classes, input_size).eval()
    dummy_logits = torch.zeros(1, 300, num_classes)
    dummy_boxes = torch.zeros(1, 300, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        converter,
        (dummy_logits, dummy_boxes),
        f=str(path),
        opset_version=OPSET,
        dynamo=False,
        input_names=["pred_logits", "pred_boxes"],
        output_names=["det"],
    )
    return path


def topological_sort(model: onnx.ModelProto) -> onnx.ModelProto:
    """Order nodes so producers precede consumers (compose's checker requires it)."""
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
            ordered.extend(remaining)
            break
    for index, node in enumerate(ordered):
        if not node.name:
            node.name = f"node_{index}"
    graph = onnx.helper.make_graph(
        ordered,
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output),
        list(model.graph.initializer),
    )
    rebuilt = onnx.helper.make_model(graph, opset_imports=model.opset_import)
    rebuilt.ir_version = model.ir_version
    return rebuilt


def merge_output_converter(
    base_model: onnx.ModelProto,
    converter: onnx.ModelProto,
    *,
    base_prefix: str = "RTDETR",
    converter_prefix: str = "OutputConverter",
) -> onnx.ModelProto:
    """Merge the converter onto ``base_model`` and expose a single ``det`` output."""
    merged = onnx.compose.merge_models(
        topological_sort(base_model),
        topological_sort(converter),
        io_map=[("pred_logits", "pred_logits"), ("pred_boxes", "pred_boxes")],
        prefix1=base_prefix,
        prefix2=converter_prefix,
    )
    _rename_output(merged, "det")
    merged = onnx.shape_inference.infer_shapes(merged, data_prop=True)
    onnx.checker.check_model(merged)
    return merged


def _rename_output(model: onnx.ModelProto, new_name: str) -> None:
    """Rename the graph output *and* the node producing it (renaming only the output is invalid)."""
    old = model.graph.output[0].name
    if old == new_name:
        return
    for node in model.graph.node:
        if old in node.output:
            for index, value in enumerate(node.output):
                if value == old:
                    node.output[index] = new_name
    model.graph.output[0].name = new_name


def converter_tempmodel() -> tuple[onnx.ModelProto, Path]:
    """Export the converter to a temporary file and load it.

    Returns:
        ``(model, path)``; the caller owns the temporary file's lifetime.
    """
    descriptor, name = tempfile.mkstemp(suffix="_converter.onnx")
    os.close(descriptor)
    path = Path(name)
    export_converter(path)
    return onnx.load(str(path)), path
