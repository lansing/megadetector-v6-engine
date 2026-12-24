"""Numeric parity between the PyTorch model and an exported ONNX graph.

This is a diagnostic, not a pipeline stage: the pipeline never blocks on it. A human
runs it after changing the model rewrite or the quantizer, and reads:

* max absolute error per raw output tensor (``pred_logits``, ``pred_boxes``);
* agreement of the post-processed detection set (class + IoU + confidence).

Raw-tensor parity on synthetic input is intentionally not offered: with random input,
TopK/ArgMax tie-breaking makes the comparison meaningless. Real images separate the
top scores.

Post-processing follows the official RT-DETR focal-loss path: sigmoid, global top-k
over ``num_queries * num_classes``, then cxcywh -> xyxy scaled to input pixels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mdv6.errors import UsageError

NUM_CLASSES = 3
DEFAULT_INPUT_SIZE = 640
DEFAULT_CONFIDENCE = 0.25
CLASS_NAMES = {0: "animal", 1: "person", 2: "vehicle"}


@dataclass(frozen=True, slots=True)
class Detection:
    """One post-processed detection, boxes in input-space pixels."""

    class_id: int
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def class_name(self) -> str:
        """Human-readable MegaDetector class."""
        return CLASS_NAMES.get(self.class_id, "unknown")


@dataclass
class ImageParity:
    """Parity metrics for one image."""

    image: str
    max_abs_logits: float
    max_abs_boxes: float
    logits_close: bool
    boxes_close: bool
    torch_detections: int
    onnx_detections: int
    unmatched: int
    max_conf_delta: float
    min_iou: float


@dataclass
class ParityReport:
    """Parity metrics over a set of images."""

    onnx: str
    images: list[ImageParity] = field(default_factory=list)
    abs_tolerance: float = 1e-4
    rel_tolerance: float = 1e-5

    @property
    def ok(self) -> bool:
        """True when every tensor passes ``allclose`` and no detection is lost.

        The criterion is ``|a - b| <= atol + rtol * |b|`` (``numpy.allclose``
        semantics), not ``atol`` alone. For a logit of magnitude 3.4 that allows
        1.34e-4; fp32 accumulation order between torch and onnxruntime legitimately
        produces errors of that size in the 101-layer ``-e`` model while leaving
        every detection identical.
        """
        return all(
            row.logits_close and row.boxes_close and row.unmatched == 0 for row in self.images
        )

    @property
    def worst_abs_logits(self) -> float:
        """Largest logit error across the run."""
        return max((row.max_abs_logits for row in self.images), default=0.0)

    @property
    def worst_abs_boxes(self) -> float:
        """Largest box error across the run."""
        return max((row.max_abs_boxes for row in self.images), default=0.0)

    @property
    def total_unmatched(self) -> int:
        """Detection-set disagreements across the run."""
        return sum(row.unmatched for row in self.images)


def preprocess_image(path: Path, input_size: int = DEFAULT_INPUT_SIZE) -> np.ndarray:
    """Load an image and produce the model input: RGB, 640x640, NCHW, 0-1 float32.

    RT-DETR stretches rather than letterboxes, so a plain resize is the correct
    preprocessing for both the PyTorch and the ONNX side.
    """
    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])


def adapt_input(pixels: np.ndarray, meta: Any) -> np.ndarray:
    """Adapt canonical NCHW 0-1 float pixels to a graph's declared input.

    Graphs formatted with ``--input-uint8``/``--input-nhwc`` accept the frame as an NVR
    decodes it, so the canonical float tensor is converted back to that contract.

    Args:
        pixels: ``[1, 3, H, W]`` float32 in 0-1.
        meta: An ``onnxruntime`` ``NodeArg`` describing the graph input.

    Returns:
        A contiguous array with the graph's dtype and layout.
    """
    shape = list(meta.shape)
    dtype = str(meta.type)
    array = pixels
    if len(shape) == 4 and shape[3] == 3 and shape[1] != 3:
        array = np.transpose(array, (0, 2, 3, 1))
    if "uint8" in dtype:
        array = np.rint(array * 255.0).astype(np.uint8)
    elif "float16" in dtype:
        array = array.astype(np.float16)
    return np.ascontiguousarray(array)


def canonical_input(graph_pixels: np.ndarray, meta: Any) -> np.ndarray:
    """Inverse of :func:`adapt_input`: recover canonical NCHW 0-1 float32 pixels.

    Used so the PyTorch reference sees exactly the input the wrapped graph sees; without
    it, an 8-bit input would look like a parity failure.
    """
    shape = list(meta.shape)
    array = graph_pixels
    if len(shape) == 4 and shape[3] == 3 and shape[1] != 3:
        array = np.transpose(array, (0, 3, 1, 2))
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    else:
        array = array.astype(np.float32)
    return np.ascontiguousarray(array)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)  # type: ignore[no-any-return]


def postprocess(
    logits: np.ndarray,
    boxes: np.ndarray,
    *,
    num_queries: int = 300,
    confidence: float = DEFAULT_CONFIDENCE,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> list[Detection]:
    """Convert raw outputs to detections, following the official focal-loss path.

    Args:
        logits: ``[1, num_queries, num_classes]`` raw class logits.
        boxes: ``[1, num_queries, 4]`` normalized cxcywh.
        num_queries: Top-k budget over the flattened score matrix.
        confidence: Minimum sigmoid score to keep.
        input_size: Square input side; boxes are scaled to this pixel grid.

    Returns:
        Detections sorted by confidence, boxes as pixel xyxy on the input grid.
    """
    scores = sigmoid(np.asarray(logits, dtype=np.float32)).reshape(1, -1)
    flat_boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    n = min(num_queries, scores.shape[1])
    order = np.argsort(-scores, axis=1)[:, :n]

    detections: list[Detection] = []
    for position in range(n):
        index = int(order[0, position])
        score = float(scores[0, index])
        if score < confidence:
            continue
        query = index // NUM_CLASSES
        class_id = index % NUM_CLASSES
        cx, cy, w, h = (float(v) * input_size for v in flat_boxes[query])
        detections.append(
            Detection(
                class_id=class_id,
                confidence=score,
                box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
            )
        )
    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two pixel xyxy boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections(
    reference: list[Detection],
    candidate: list[Detection],
    *,
    iou_threshold: float = 0.99,
) -> tuple[int, int, float, float]:
    """Greedy class-constrained matching.

    Returns:
        ``(unmatched, matched, max_confidence_delta, min_matched_iou)``.
    """
    used: set[int] = set()
    matched = 0
    max_conf_delta = 0.0
    min_matched_iou = 1.0
    for det in reference:
        best: tuple[float, int] | None = None
        for idx, other in enumerate(candidate):
            if idx in used or other.class_id != det.class_id:
                continue
            overlap = iou(det.box, other.box)
            if overlap >= iou_threshold and (best is None or overlap > best[0]):
                best = (overlap, idx)
        if best is None:
            continue
        used.add(best[1])
        matched += 1
        max_conf_delta = max(max_conf_delta, abs(det.confidence - candidate[best[1]].confidence))
        min_matched_iou = min(min_matched_iou, best[0])
    unmatched = (len(reference) - matched) + (len(candidate) - matched)
    return unmatched, matched, max_conf_delta, min_matched_iou


def run_parity(
    model: Any,
    onnx_path: Path,
    image_paths: Sequence[Path],
    *,
    input_size: int = DEFAULT_INPUT_SIZE,
    confidence: float = DEFAULT_CONFIDENCE,
    atol: float = 1e-4,
    rtol: float = 1e-5,
) -> ParityReport:
    """Run PyTorch vs ONNX parity over ``image_paths``.

    Args:
        model: Deployed PyTorch RT-DETR (eval mode).
        onnx_path: Exported graph with raw ``pred_logits``/``pred_boxes`` outputs.
        image_paths: Real images; the caller decides how many.
        input_size: Square model input size.
        confidence: Detection threshold used for set agreement.
        atol: Absolute tensor error term.
        rtol: Relative tensor error term.

    Returns:
        A populated :class:`ParityReport`.
    """
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    graph_input = session.get_inputs()[0]
    input_name = graph_input.name
    if len(session.get_outputs()) != 2:
        raise UsageError(
            f"{onnx_path.name} has {len(session.get_outputs())} outputs; parity needs the "
            "raw two-output graph (pred_logits/pred_boxes), not a det/v9 formatted graph"
        )
    report = ParityReport(onnx=str(onnx_path), abs_tolerance=atol, rel_tolerance=rtol)

    model.eval()
    with torch.no_grad():
        for path in image_paths:
            pixels = preprocess_image(path, input_size)
            graph_pixels = adapt_input(pixels, graph_input)
            torch_out = model(torch.from_numpy(canonical_input(graph_pixels, graph_input)))
            logits_t = torch_out["pred_logits"].numpy()
            boxes_t = torch_out["pred_boxes"].numpy()
            logits_o, boxes_o = session.run(None, {input_name: graph_pixels})

            det_t = postprocess(logits_t, boxes_t, confidence=confidence, input_size=input_size)
            det_o = postprocess(logits_o, boxes_o, confidence=confidence, input_size=input_size)
            unmatched, _, max_conf_delta, min_iou = match_detections(det_t, det_o)

            report.images.append(
                ImageParity(
                    image=str(path),
                    max_abs_logits=float(np.max(np.abs(logits_t - logits_o))),
                    max_abs_boxes=float(np.max(np.abs(boxes_t - boxes_o))),
                    logits_close=bool(np.allclose(logits_t, logits_o, rtol=rtol, atol=atol)),
                    boxes_close=bool(np.allclose(boxes_t, boxes_o, rtol=rtol, atol=atol)),
                    torch_detections=len(det_t),
                    onnx_detections=len(det_o),
                    unmatched=unmatched,
                    max_conf_delta=max_conf_delta,
                    min_iou=min_iou if unmatched == 0 else 0.0,
                )
            )
    return report


def format_report(report: ParityReport) -> str:
    """Render a parity report as a fixed-width table plus verdict."""
    lines = [
        f"onnx: {report.onnx}",
        "image".ljust(44)
        + f"{'|dlogit|':>9} {'|dbox|':>9} {'torch':>6} {'onnx':>5}"
        + f" {'miss':>5} {'dconf':>8} {'minIoU':>7}",
    ]
    for row in report.images:
        name = Path(row.image).name
        lines.append(
            f"{name:<44} {row.max_abs_logits:9.2e} {row.max_abs_boxes:9.2e} "
            f"{row.torch_detections:6d} {row.onnx_detections:5d} {row.unmatched:5d} "
            f"{row.max_conf_delta:8.2e} {row.min_iou:7.4f}"
        )
    lines.append(
        f"worst |dlogit| {report.worst_abs_logits:.2e}, worst |dbox| {report.worst_abs_boxes:.2e}, "
        f"unmatched {report.total_unmatched} over {len(report.images)} image(s)"
    )
    lines.append(
        "PASS"
        if report.ok
        else f"FAIL (atol {report.abs_tolerance:.0e}, rtol {report.rel_tolerance:.0e})"
    )
    return "\n".join(lines)
