"""Activation calibration: ``max_abs`` per tensor over a fixed image list.

Single pass. The base graph is copied with the tensors-to-observe added as extra graph
outputs, then one ONNX Runtime session collects ``max(abs(x))`` for every image. No
re-run per node, no per-image graph surgery.

Non-finite values are counted and excluded from the maximum: the traced graph contains
dead branches that produce inf on real input (a ``reference_points`` path that is never
taken), and an inf scale would silently turn a tensor into zeros at runtime.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh
from onnx import TensorProto


@dataclass
class ActivationStats:
    """Per-tensor calibration result."""

    max_abs: float = 0.0
    nonfinite: int = 0
    seen: int = 0

    def observe(self, values: np.ndarray) -> None:
        """Fold one image's tensor into the running statistics."""
        flat = np.abs(np.asarray(values, dtype=np.float32)).ravel()
        if flat.size == 0:
            return
        finite = flat[np.isfinite(flat)]
        self.nonfinite += int(flat.size - finite.size)
        if finite.size == 0:
            return
        self.max_abs = max(self.max_abs, float(finite.max()))
        self.seen += int(finite.size)


def collect_stats(
    model: onnx.ModelProto,
    tensor_names: Sequence[str],
    image_paths: Iterable[Path],
    *,
    input_size: int = 640,
    providers: list[str] | None = None,
) -> dict[str, ActivationStats]:
    """Observe every named tensor on every image.

    Args:
        model: Raw fp32 base graph.
        tensor_names: Tensors to observe (the planned Q sites).
        image_paths: Fixed, caller-supplied image list (a manifest, not a directory scan).
        input_size: Square input size; RT-DETR stretches, never letterboxes.
        providers: ONNX Runtime providers; CPU by default.

    Returns:
        ``{tensor: ActivationStats}`` for every requested name, including tensors that
        never appeared in the session's outputs (they stay at zero and are skipped).
    """
    import onnxruntime as ort

    from mdv6.parity import preprocess_image

    wanted = sorted(set(tensor_names))
    existing = {output.name for output in model.graph.output}
    extra = [
        oh.make_tensor_value_info(name, TensorProto.FLOAT, None)
        for name in wanted
        if name not in existing
    ]
    graph = oh.make_graph(
        list(model.graph.node),
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output) + extra,
        list(model.graph.initializer),
    )
    calib_model = oh.make_model(graph, opset_imports=model.opset_import)
    calib_model.ir_version = model.ir_version
    session = ort.InferenceSession(
        calib_model.SerializeToString(), providers=providers or ["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    available = {output.name for output in session.get_outputs()}
    fetch = [name for name in wanted if name in available]

    stats = {name: ActivationStats() for name in wanted}
    images = 0
    for path in image_paths:
        pixels = preprocess_image(path, input_size)
        outputs = session.run(fetch, {input_name: pixels})
        for name, array in zip(fetch, outputs, strict=True):
            stats[name].observe(array)
        images += 1
    if images == 0:
        raise ValueError("calibration received no images")
    return stats


def summarise(stats: dict[str, ActivationStats]) -> dict[str, object]:
    """Aggregate counts for logs and sidecars."""
    skipped = sorted(
        name
        for name, stat in stats.items()
        if stat.max_abs == 0 or not math.isfinite(stat.max_abs) or stat.nonfinite > 0
    )
    return {
        "tensors": len(stats),
        "observed": sum(1 for stat in stats.values() if stat.seen > 0),
        "skipped": skipped,
        "nonfinite_tensors": sum(1 for stat in stats.values() if stat.nonfinite > 0),
    }
