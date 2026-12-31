"""Selective INT8 (profile A) for YOLOv9-C native ONNX graphs.

Private experiment (docs/private/yolov9-int8.md), not part of the public
quantize matrix. Profile A quantizes the 63 Conv layers of backbone GELAN
blocks 1-8 (including both ADown branches) with per-output-channel weights;
the RGB stem, SPPELAN, feature pyramid (10-21) and the entire Detect block
stay FP32. Profile B (A + the eight internal residual Adds) is selectable
but is not built until A passes validation.

Selection is by exact ``/model.N/`` path segment, never substring
(``model.1`` would also match 10-19). Every build starts from the original
FP32 graph. No input-strip heuristic is applied: the stem is unselected,
so ORT has no reason to quantize the graph input.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.quant import ort_qdq

BACKBONE_MODULES = frozenset(range(1, 9))
RESIDUAL_MODULES = frozenset((2, 4, 6, 8))
EXPECTED_CONV = 63
EXPECTED_ADDS = 8
_MODULE_RE = re.compile(r"^/model\.(\d+)/")


def module_of(node_name: str) -> int | None:
    """Top-level module index from an exact ``/model.N/`` prefix, else None."""
    match = _MODULE_RE.match(node_name)
    return int(match.group(1)) if match else None


def _validate_graph(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    """Fail loudly on unrecognized naming, duplicates or bad Conv constants."""
    by_name: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        if module_of(node.name) is None:
            raise UsageError(f"unrecognized node naming: {node.name!r}")
        if node.name in by_name:
            raise UsageError(f"duplicate node name: {node.name!r}")
        by_name[node.name] = node
    inits = {t.name: t for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        if len(node.input) < 2 or not node.input[1]:
            raise UsageError(f"Conv without a weight input: {node.name}")
        weight = inits.get(node.input[1])
        if weight is None or weight.data_type != onnx.TensorProto.FLOAT or len(weight.dims) != 4:
            raise UsageError(f"Conv weight is not a constant FP32 4-D tensor: {node.name}")
        if len(node.input) >= 3 and node.input[2]:
            bias = inits.get(node.input[2])
            if bias is None or bias.data_type != onnx.TensorProto.FLOAT:
                raise UsageError(f"Conv bias is not a constant FP32 tensor: {node.name}")
    return by_name


def select_conv_nodes(model: onnx.ModelProto) -> list[str]:
    """Sorted Conv node names in backbone modules 1-8 (exactly 63)."""
    _validate_graph(model)
    names = sorted(
        n.name
        for n in model.graph.node
        if n.op_type == "Conv" and module_of(n.name) in BACKBONE_MODULES
    )
    if len(names) != EXPECTED_CONV:
        raise UsageError(
            f"expected {EXPECTED_CONV} backbone Conv nodes in modules 1-8, found {len(names)}"
        )
    return names


def select_residual_adds(model: onnx.ModelProto) -> list[str]:
    """Sorted residual Add names in modules 2/4/6/8 (exactly 8).

    Verified by shape of use: both operands must be produced by Mul nodes
    (the second half of the SiLU pattern), so decode/neck Adds cannot slip in.
    """
    _validate_graph(model)
    producers = {out: node for node in model.graph.node for out in node.output}
    names = sorted(
        n.name
        for n in model.graph.node
        if n.op_type == "Add" and module_of(n.name) in RESIDUAL_MODULES
    )
    by_name = {n.name: n for n in model.graph.node}
    for name in names:
        node = by_name[name]
        if len(node.input) != 2 or len(node.output) != 1:
            raise UsageError(f"residual Add with unexpected arity: {name}")
        for operand in node.input:
            producer = producers.get(operand)
            if producer is None or producer.op_type != "Mul":
                raise UsageError(f"residual Add operand is not a Mul output: {name}")
    if len(names) != EXPECTED_ADDS:
        raise UsageError(
            f"expected {EXPECTED_ADDS} residual Adds in modules 2/4/6/8, found {len(names)}"
        )
    return names


def build_allowlist(model: onnx.ModelProto, profile: str = "A") -> list[str]:
    """Sorted allowlist for profile A (Conv only) or B (+ residual Adds)."""
    if profile == "A":
        return select_conv_nodes(model)
    if profile == "B":
        return sorted(set(select_conv_nodes(model)) | set(select_residual_adds(model)))
    raise UsageError(f"unknown YOLOv9 INT8 profile {profile!r}; expected A or B")


def exclusion_report(model: onnx.ModelProto) -> dict[str, dict[str, int]]:
    """Conv/Add counts by module for the report (excluded = everything not allowed)."""
    import collections

    report: dict[str, dict[str, int]] = collections.defaultdict(collections.Counter)
    for node in model.graph.node:
        if node.op_type in ("Conv", "Add"):
            report[f"model.{module_of(node.name)}"][node.op_type] += 1
    return {k: dict(v) for k, v in sorted(report.items())}


class LetterboxCalibrationReader:
    """Yield calibration frames letterboxed (legacy YOLO route) as FP32 NCHW.

    Same transform as scripts/yolov9_native.py: aspect preserved, integer
    pad offsets, pad colour 114, bilinear. No augmentation.
    """

    def __init__(self, images: Sequence[Path], *, side: int = 640) -> None:
        self._images = list(images)
        self._side = side
        self._index = 0
        self._name: str | None = None

    def set_name(self, name: str) -> None:  # onnxruntime API
        """Record the graph input name ORT will feed."""
        self._name = name

    def get_next(self) -> dict[str, object] | None:
        """Next letterboxed calibration frame, or None when exhausted."""
        if self._index >= len(self._images):
            return None
        import numpy as np
        from PIL import Image

        path = self._images[self._index]
        self._index += 1
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
        gain = min(self._side / width, self._side / height)
        new_w, new_h = max(1, round(width * gain)), max(1, round(height * gain))
        resized = np.asarray(
            rgb.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.float32
        )
        canvas = np.full((self._side, self._side, 3), 114, dtype=np.float32)
        pad_left = (self._side - new_w) // 2
        pad_top = (self._side - new_h) // 2
        canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
        array = np.ascontiguousarray((canvas / 255.0).transpose(2, 0, 1)[None, ...])
        return {self._name: array}  # type: ignore[dict-item]


def quantize_int8_a(
    source: Path,
    output: Path,
    *,
    calibration_images: Sequence[Path],
    side: int = 640,
    profile: str = "A",
    modules: frozenset[int] | None = None,
) -> Path:
    """Write a QDQ INT8 graph for profile A (or B) from the FP32 ``source``.

    ``modules`` restricts selection to those backbone modules (rollback
    experiments only, e.g. ``frozenset(range(3, 9))`` restores blocks 1-2).
    """
    if not source.is_file():
        raise UsageError(f"source ONNX not found: {source}")
    if not calibration_images:
        raise UsageError("no calibration images supplied")
    if modules is not None and not modules <= BACKBONE_MODULES:
        raise UsageError(f"modules must be a subset of 1-8, got {sorted(modules)}")
    model = onnx.load(str(source), load_external_data=False)
    allowlist = build_allowlist(model, profile)
    if modules is not None:
        allowlist = sorted(n for n in allowlist if module_of(n) in modules)
    reader = LetterboxCalibrationReader(calibration_images, side=side)
    reader.set_name(model.graph.input[0].name)
    op_types = ["Conv", "Add"] if profile == "B" else ["Conv"]
    return ort_qdq.quantize_static_qdq(
        source,
        output,
        reader=reader,
        op_types_to_quantize=op_types,
        nodes_to_quantize=allowlist,
        per_channel=True,
        activation_type="QInt8",
        weight_type="QInt8",
        extra_options={"ActivationSymmetric": True},
        bias_hook=ort_qdq.restore_fp32_biases,
        stamp=f"yolov9-{profile.lower()}",
    )


def audit_quantized_graph(
    source: Path, quantized: Path, allowlist: Sequence[str]
) -> dict[str, object]:
    """Audit the rewritten graph against the FP32 source before inference.

    Checks I/O identity, per-channel quantized weights on exactly the
    allowlisted Convs, FP32 biases, excluded weights byte-identical,
    finite positive scales, and no Q/DQ leakage onto unselected Convs.
    Returns a report; raises VerificationError on any violation.
    """
    src = onnx.load(str(source), load_external_data=False)
    q = onnx.load(str(quantized), load_external_data=False)
    allowed = set(allowlist)

    def io_sig(model: onnx.ModelProto) -> list[tuple[str, int, tuple[int, ...]]]:
        sig = []
        for value in list(model.graph.input) + list(model.graph.output):
            t = value.type.tensor_type
            sig.append((value.name, t.elem_type, tuple(d.dim_value for d in t.shape.dim)))
        return sig

    if io_sig(src) != io_sig(q):
        raise VerificationError("quantized graph I/O differs from FP32 source")

    producers = {out: node for node in q.graph.node for out in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in q.graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)

    quantized_convs: set[str] = set()
    scales: list[onnx.TensorProto] = []
    for node in q.graph.node:
        if node.op_type == "QuantizeLinear" and len(node.input) >= 2:
            scales.append(next(t for t in q.graph.initializer if t.name == node.input[1]))
        if node.op_type == "DequantizeLinear" and len(node.input) >= 2:
            scales.append(next(t for t in q.graph.initializer if t.name == node.input[1]))
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight_dq = producers.get(node.input[1])
        if weight_dq is not None and weight_dq.op_type == "DequantizeLinear":
            quantized_convs.add(node.name)
    if quantized_convs != {
        n for n in allowed if n in {c.name for c in q.graph.node if c.op_type == "Conv"}
    }:
        raise VerificationError(
            f"quantized Conv set mismatch: missing={sorted(allowed - quantized_convs)}, "
            f"extra={sorted(quantized_convs - allowed)}"
        )

    src_inits = {t.name: t for t in src.graph.initializer}
    q_inits = {t.name: t for t in q.graph.initializer}
    for node in q.graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight = q_inits.get(node.input[1]) if node.name not in quantized_convs else None
        if node.name not in quantized_convs:
            # Unselected: weight initializer must be untouched and FP32.
            original = src_inits.get(node.input[1])
            if original is None or weight is None or weight.raw_data != original.raw_data:
                raise VerificationError(f"excluded Conv weight changed: {node.name}")
        if len(node.input) >= 3 and node.input[2]:
            bias = q_inits.get(node.input[2])
            if bias is None or bias.data_type != onnx.TensorProto.FLOAT:
                raise VerificationError(f"Conv bias not FP32: {node.name}")
        if node.name in quantized_convs:
            # Activation input must come through a DequantizeLinear.
            if (
                producers.get(node.input[0]) is None
                or producers[node.input[0]].op_type != "DequantizeLinear"
            ):
                raise VerificationError(
                    f"selected Conv activation input not dequantized: {node.name}"
                )
            # Weight DQ must use a per-channel scale (axis 0): the scale
            # length must equal the source weight's output-channel count.
            dq = producers[node.input[1]]
            scale = next(t for t in q.graph.initializer if t.name == dq.input[1])
            src_node = next(n for n in src.graph.node if n.name == node.name)
            out_channels = src_inits[src_node.input[1]].dims[0]
            if len(scale.dims) != 1 or scale.dims[0] != out_channels:
                raise VerificationError(f"weight scale is not per-output-channel: {node.name}")

    bad_scales = []
    for scale in scales:
        import numpy as np
        from onnx import numpy_helper

        values = np.asarray(numpy_helper.to_array(scale), dtype=np.float64)
        if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0):
            bad_scales.append(scale.name)
    if bad_scales:
        raise VerificationError(f"non-finite or non-positive scales: {bad_scales[:5]}")

    # No duplicate adjacent QDQ: a DQ feeding a Q with no op between them.
    for node in q.graph.node:
        if node.op_type == "QuantizeLinear" and node.input:
            producer = producers.get(node.input[0])
            if producer is not None and producer.op_type == "DequantizeLinear":
                raise VerificationError(f"duplicate adjacent QDQ at {node.name}")

    return {
        "quantized_convs": len(quantized_convs),
        "qdq_nodes": sum(
            1 for n in q.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")
        ),
        "scales_checked": len(scales),
        "io": io_sig(q),
    }
