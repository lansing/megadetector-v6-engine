"""Layer audits for ONNX graphs and TensorRT engines.

The audit answers one question without a benchmark: did the quantization survive the
build? For an ONNX graph that means counting Q/DQ and checking that no quantizer sits
under an excluded path. For an engine it means reading trtexec's layer table and
reporting, per region, how many convolutions consume int8 codes, how many write int8,
and how much relayout/dequant work TensorRT left visible (``Reformat``, ``Scale``,
``Cast``).

The metric that matters is **int8 input**, not int8 output: a fused
``int8 conv -> fp16 residual add`` writes FP16 while consuming int8 codes. Classifying
by output dtype once produced a wrong "47 % int8" conclusion; that mistake is why this
module is explicit about the direction.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnx

from mdv6.quant.scheme import H_C, QuantScheme

ONNX_LAYER_RE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
REGION_PREFIXES = (
    ("backbone", "/model/backbone/"),
    ("encoder", "/model/encoder/"),
    ("decoder", "/model/decoder/"),
    ("converter", "OutputConverter"),
    ("input", "RTDETRimages"),
)
# TensorRT backends name convolutions differently: Blackwell fuses them into `correlation`
# kernels, Turing uses `CaskConvolution`. Fused myelin (`kgen`) layers can *mention* a
# Conv in their metadata without being one, so LayerType decides, not the metadata.
CONV_TYPES = {"correlation", "CaskConvolution", "CaskGemmConvolution", "Convolution"}


def _is_int8(dtype: str) -> bool:
    lowered = dtype.lower()
    return "int8" in lowered or "fp8" in lowered


def region_of(*names: str) -> str:
    """Bucket a layer by the ONNX subgraph it came from."""
    joined = " ".join(names)
    for label, prefix in REGION_PREFIXES:
        if prefix in joined:
            return label
    return "other"


def _onnx_layers(layer: dict[str, Any]) -> list[str]:
    metadata = str(layer.get("Metadata", ""))
    return ONNX_LAYER_RE.findall(metadata)


def _datatypes(items: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("Format/Datatype", "")) for item in items]


@dataclass
class RegionAudit:
    """Engine layer counts for one subgraph region."""

    layers: int = 0
    convs: int = 0
    conv_int8_input: int = 0
    conv_int8_output: int = 0

    @property
    def int8_input_share(self) -> float:
        """Fraction of convolutions consuming int8 codes."""
        return self.conv_int8_input / self.convs if self.convs else 0.0


@dataclass
class EngineAudit:
    """Layer-table summary of a TensorRT engine."""

    layers: int
    layer_types: Counter[str]
    convs: int
    conv_int8_input: int
    conv_int8_output: int
    reformat: int
    scale: int
    cast: int
    regions: dict[str, RegionAudit] = field(default_factory=dict)

    @property
    def int8_input_share(self) -> float:
        """Fraction of convolutions consuming int8 codes, all regions."""
        return self.conv_int8_input / self.convs if self.convs else 0.0

    def render(self) -> str:
        """Human-readable audit table."""
        lines = [
            f"engine layers: {self.layers}",
            f"convolutions: {self.convs} ({self.conv_int8_input} consume int8 "
            f"= {self.int8_input_share:.0%}, {self.conv_int8_output} write int8)",
            f"relayout/dequant residue: Reformat {self.reformat}, Scale {self.scale}, "
            f"Cast {self.cast}",
            "",
            f"{'region':<10}{'layers':>8}{'convs':>8}{'int8 in':>9}{'share':>8}",
        ]
        for name in ("backbone", "encoder", "decoder", "converter", "input", "other"):
            audit = self.regions.get(name)
            if audit is None:
                continue
            lines.append(
                f"{name:<10}{audit.layers:>8}{audit.convs:>8}{audit.conv_int8_input:>9}"
                f"{audit.int8_input_share:>7.0%}"
            )
        top = " ".join(f"{name}={count}" for name, count in self.layer_types.most_common(8))
        lines.append(f"layer types: {top}")
        if self.convs and self.int8_input_share < 1.0:
            lines.append(
                "WARNING: not every convolution consumes int8 codes; the quantized region "
                "is not fully honoured by the builder"
            )
        return "\n".join(lines)


def audit_engine(layer_info: Path) -> EngineAudit:
    """Summarise ``trtexec --exportLayerInfo`` JSON.

    Args:
        layer_info: Path to ``<engine>.layers.json``.

    Raises:
        ValueError: The file is not a layer table.
    """
    payload = json.loads(layer_info.read_text(encoding="utf-8"))
    layers = payload.get("Layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{layer_info} contains no Layers table")

    types: Counter[str] = Counter()
    regions: dict[str, RegionAudit] = {}
    convs = conv_in = conv_out = reformat = scale = cast = 0
    for layer in layers:
        layer_type = str(layer.get("LayerType", ""))
        types[layer_type] += 1
        names = _onnx_layers(layer)
        # A fused layer can mention several subgraphs; its Conv (or first ONNX layer)
        # decides the region, with backbone checked before encoder for nested names.
        conv_names = [name for name in names if name.endswith("/Conv")]
        region = region_of(*(conv_names or names), str(layer.get("Name", "")))
        bucket = regions.setdefault(region, RegionAudit())
        bucket.layers += 1

        is_conv = layer_type in CONV_TYPES
        input_types = _datatypes(layer.get("Inputs", []))
        output_types = _datatypes(layer.get("Outputs", []))
        if is_conv:
            convs += 1
            bucket.convs += 1
            if any(_is_int8(dtype) for dtype in input_types):
                conv_in += 1
                bucket.conv_int8_input += 1
            if any(_is_int8(dtype) for dtype in output_types):
                conv_out += 1
                bucket.conv_int8_output += 1
        if layer_type == "Reformat":
            reformat += 1
        elif layer_type == "Scale":
            scale += 1
        elif "Cast" in layer_type or "Cast" in str(layer.get("Name", "")):
            cast += 1

    return EngineAudit(
        layers=len(layers),
        layer_types=types,
        convs=convs,
        conv_int8_input=conv_in,
        conv_int8_output=conv_out,
        reformat=reformat,
        scale=scale,
        cast=cast,
        regions=regions,
    )


@dataclass
class OnnxAudit:
    """Structural summary of a merged ONNX graph."""

    nodes: int
    ops: Counter[str]
    quantize: int
    dequantize: int
    quantized_convs: int
    excluded_path_quantizers: list[str]
    inputs: list[tuple[str, int]]
    outputs: list[tuple[str, int]]
    regions: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        """Human-readable audit table."""
        lines = [
            f"nodes: {self.nodes}  QuantizeLinear: {self.quantize}  "
            f"DequantizeLinear: {self.dequantize}",
            f"quantized convolutions: {self.quantized_convs}",
        ]
        for name in ("backbone", "encoder", "decoder", "converter", "input", "other"):
            count = self.regions.get(name)
            if count:
                lines.append(f"  quantizers in {name}: {count}")
        lines.append("inputs: " + ", ".join(f"{name} elems={elem}" for name, elem in self.inputs))
        lines.append("outputs: " + ", ".join(f"{name} elems={elem}" for name, elem in self.outputs))
        lines.append(
            "top ops: " + " ".join(f"{op}={count}" for op, count in self.ops.most_common(10))
        )
        if self.excluded_path_quantizers:
            lines.append(
                "ERROR: quantizers under an excluded path: "
                + ", ".join(self.excluded_path_quantizers[:5])
            )
        return "\n".join(lines)


def _elem_type(model: onnx.ModelProto, name: str) -> int:
    values = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value in values:
        if value.name == name and value.type.HasField("tensor_type"):
            return int(value.type.tensor_type.elem_type)
    return 0


def audit_onnx(model: onnx.ModelProto, scheme: QuantScheme | None = None) -> OnnxAudit:
    """Summarise the graph's structure and quantizer placement."""
    scheme = scheme or H_C
    ops: Counter[str] = Counter(node.op_type for node in model.graph.node)
    quantize = ops.get("QuantizeLinear", 0)
    dequantize = ops.get("DequantizeLinear", 0)
    regions: Counter[str] = Counter()
    excluded: list[str] = []
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        regions[region_of(node.name, *node.input)] += 1
        if node.op_type == "QuantizeLinear" and any(
            marker in node.name for marker in scheme.exclude_paths
        ):
            excluded.append(node.name)
    produced_by = {output: node.op_type for node in model.graph.node for output in node.output}
    quantized_convs = sum(
        1
        for node in model.graph.node
        if node.op_type == "Conv"
        and node.input
        and produced_by.get(node.input[0]) == "DequantizeLinear"
    )
    return OnnxAudit(
        nodes=len(model.graph.node),
        ops=ops,
        quantize=quantize,
        dequantize=dequantize,
        quantized_convs=quantized_convs,
        excluded_path_quantizers=excluded,
        inputs=[(value.name, _elem_type(model, value.name)) for value in model.graph.input],
        outputs=[(value.name, _elem_type(model, value.name)) for value in model.graph.output],
        regions=dict(regions),
    )
