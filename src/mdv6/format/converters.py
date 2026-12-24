"""ONNX output converters for the RT-DETR family.

Two formats, one source of truth:

``det``  raw ``pred_logits``/``pred_boxes`` -> ``[1,300,6]``
         ``[x1,y1,x2,y2,confidence,class_id]`` in 640-pixel input space.

``v9``   ``det`` -> ``[1,7,300]`` ``[xc,yc,w,h,c0,c1,c2]`` (YOLOv9-compatible layout).
         Class scores are zero except the winning class, which carries the confidence;
         this is the legacy converter's contract, not native YOLOv9 model output.

Converters are exported in the graph's dtype (float32 or float16) and merged **after**
quantization, so their nodes stay float and the int8 region is untouched.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import onnx
import torch
import torch.nn as nn

NUM_CLASSES = 3
INPUT_SIZE = 640
NUM_QUERIES = 300
OPSET = 21

FORMATS = ("det", "v9")
FORMAT_CHOICES = ("raw", "det", "v9")
OUTPUT_NAMES = {"det": "det", "v9": "v9"}
OUTPUT_SHAPES = {"det": [1, 300, 6], "v9": [1, 7, 300]}
RAW_OUTPUTS = {"pred_logits": [1, 300, 3], "pred_boxes": [1, 300, 4]}


class YOLOCompatibleOutputConverter(nn.Module):
    """Raw RT-DETR outputs -> the shipped ``det`` tensor."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        input_size: int = INPUT_SIZE,
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.output_dtype = output_dtype

    def forward(self, pred_logits: torch.Tensor, pred_boxes: torch.Tensor) -> torch.Tensor:
        """Return ``det`` of shape ``[1, 300, 6]``."""
        scores = torch.sigmoid(pred_logits)
        conf = torch.max(scores, dim=-1, keepdim=True).values
        class_id = scores.argmax(dim=-1, keepdim=True)

        cx, cy, w, h = (pred_boxes[..., i] for i in range(4))
        boxes = torch.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dim=-1)
        boxes = boxes * float(self.input_size)
        return torch.cat([boxes, conf, class_id.to(self.output_dtype)], dim=-1)


class DetToV9Converter(nn.Module):
    """``det`` -> YOLOv9-compatible ``[B,7,N]`` layout.

    Mirrors the legacy ``YOLOv10ToYOLOv9OutputConverter``: xyxy -> xywh, class scores
    initialized to zero and the confidence scattered into the detected class, then
    transpose ``(B,N,7)`` to ``(B,7,N)``. Class ids are clamped to the valid range.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        if num_classes != 3:
            raise NotImplementedError("YOLOv9-compatible output currently supports 3 classes")
        self.num_classes = num_classes

    def forward(self, det: torch.Tensor) -> torch.Tensor:
        """Return ``v9`` of shape ``[B, 7, N]``."""
        x1 = det[..., 0:1]
        y1 = det[..., 1:2]
        x2 = det[..., 2:3]
        y2 = det[..., 3:4]
        confidence = det[..., 4:5]
        class_id = det[..., 5:6]

        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1
        class_scores = torch.zeros(
            det.shape[0], det.shape[1], self.num_classes, dtype=det.dtype, device=det.device
        )
        indices = torch.clamp(class_id.detach().long(), 0, self.num_classes - 1)
        class_scores.scatter_(-1, indices, confidence)
        flat = torch.cat([xc, yc, w, h, class_scores], dim=-1)
        return flat.transpose(1, 2)


def dtype_name(elem_type: int) -> str:
    """Map an ONNX tensor element type to a converter dtype label."""
    if elem_type == onnx.TensorProto.FLOAT16:
        return "float16"
    if elem_type == onnx.TensorProto.FLOAT:
        return "float32"
    raise ValueError(f"unsupported graph input dtype {elem_type}; expected float32/float16")


def input_dtype_name(elem_type: int) -> str:
    """Map a graph *input* element type to its record label."""
    if elem_type == onnx.TensorProto.UINT8:
        return "uint8"
    if elem_type == onnx.TensorProto.INT8:
        return "int8"
    if elem_type == onnx.TensorProto.FLOAT16:
        return "float16"
    if elem_type == onnx.TensorProto.FLOAT:
        return "float32"
    raise ValueError(f"unsupported graph input dtype {elem_type}")


def torch_dtype(name: str) -> torch.dtype:
    """Map a dtype label to a torch dtype."""
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported converter dtype {name!r}")


def export_converter(
    path: Path, format_name: str, dtype: str, *, input_size: int = INPUT_SIZE
) -> Path:
    """Export one converter module to ``path`` in ``dtype``."""
    torch_dtype_ = torch_dtype(dtype)
    if format_name == "det":
        module: nn.Module = YOLOCompatibleOutputConverter(
            input_size=input_size, output_dtype=torch_dtype_
        )
        dummies: tuple[torch.Tensor, ...] = (
            torch.zeros(1, NUM_QUERIES, NUM_CLASSES, dtype=torch_dtype_),
            torch.zeros(1, NUM_QUERIES, 4, dtype=torch_dtype_),
        )
        input_names = ["pred_logits", "pred_boxes"]
        output_names = ["det"]
    elif format_name == "v9":
        module = DetToV9Converter()
        dummies = (torch.zeros(1, NUM_QUERIES, 6, dtype=torch_dtype_),)
        input_names = ["det"]
        output_names = ["v9"]
    else:
        raise ValueError(f"unknown format {format_name!r}; expected one of {FORMATS}")
    module = module.to(dtype=torch_dtype_).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        dummies,
        f=str(path),
        opset_version=OPSET,
        dynamo=False,
        input_names=input_names,
        output_names=output_names,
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


def _rename_output(model: onnx.ModelProto, new_name: str) -> None:
    """Rename the graph output *and* the node producing it."""
    old = model.graph.output[0].name
    if old == new_name:
        return
    for node in model.graph.node:
        for index, value in enumerate(node.output):
            if value == old:
                node.output[index] = new_name
    model.graph.output[0].name = new_name


def merge_det(
    base_model: onnx.ModelProto, dtype: str, *, input_size: int = INPUT_SIZE
) -> onnx.ModelProto:
    """Merge the det converter onto a raw graph (fp32, fp16 or raw QDQ)."""
    descriptor, name = tempfile.mkstemp(suffix="_det_converter.onnx")
    os.close(descriptor)
    path = Path(name)
    try:
        converter = onnx.load(str(export_converter(path, "det", dtype, input_size=input_size)))
    finally:
        path.unlink(missing_ok=True)
    merged = onnx.compose.merge_models(
        topological_sort(base_model),
        topological_sort(converter),
        io_map=[("pred_logits", "pred_logits"), ("pred_boxes", "pred_boxes")],
        prefix1="RTDETR",
        prefix2="OutputConverter",
    )
    _rename_output(merged, "det")
    merged = onnx.shape_inference.infer_shapes(merged, data_prop=True)
    onnx.checker.check_model(merged)
    return merged


def _prefix_tensor(name: str, prefix: str) -> str:
    """Prefix a converter tensor name, leaving empty names and graph IO alone."""
    if not name or name in {"det", "v9"}:
        return name
    return f"{prefix}{name}"


def append_v9_converter(det_model: onnx.ModelProto, dtype: str) -> onnx.ModelProto:
    """Append the det -> v9 converter to a merged det graph.

    Appending (rather than a second ``compose`` merge) preserves every det/QDQ node name
    and order, so engine tactics are not disturbed beyond the added converter nodes.
    """
    descriptor, name = tempfile.mkstemp(suffix="_v9_converter.onnx")
    os.close(descriptor)
    path = Path(name)
    try:
        converter = onnx.load(str(export_converter(path, "v9", dtype)))
    finally:
        path.unlink(missing_ok=True)

    merged = onnx.ModelProto()
    merged.CopyFrom(det_model)
    prefix = "OutputV9"
    dtype_elem = onnx.TensorProto.FLOAT16 if dtype == "float16" else onnx.TensorProto.FLOAT
    for initializer in converter.graph.initializer:
        copied = onnx.TensorProto()
        copied.CopyFrom(initializer)
        copied.name = _prefix_tensor(initializer.name, prefix)
        merged.graph.initializer.append(copied)
    for node in converter.graph.node:
        copied_node = onnx.NodeProto()
        copied_node.CopyFrom(node)
        copied_node.name = _prefix_tensor(node.name, prefix)
        del copied_node.input[:]
        copied_node.input.extend(_prefix_tensor(value, prefix) for value in node.input)
        del copied_node.output[:]
        copied_node.output.extend(_prefix_tensor(value, prefix) for value in node.output)
        merged.graph.node.append(copied_node)

    del merged.graph.output[:]
    merged.graph.output.append(
        onnx.helper.make_tensor_value_info("v9", dtype_elem, OUTPUT_SHAPES["v9"])
    )
    merged = onnx.shape_inference.infer_shapes(merged, data_prop=True)
    onnx.checker.check_model(merged)
    return merged


def converter_node_prefixes(format_name: str) -> tuple[str, ...]:
    """Node-name prefixes owned by a converter, for dtype/placement checks."""
    if format_name == "det":
        return ("OutputConverter",)
    if format_name == "v9":
        return ("OutputConverter", "OutputV9")
    return ()


def looks_formatted(model: onnx.ModelProto) -> str | None:
    """Return the format name when the graph already has a single det/v9 output."""
    outputs = [value.name for value in model.graph.output]
    if len(outputs) == 1 and outputs[0] in {"det", "v9"}:
        return str(outputs[0])
    return None


def validate_graph_name(name: str) -> bool:
    """True when a tensor name is one the converters own."""
    return bool(re.match(r"^(OutputConverter|OutputV9)", name))
