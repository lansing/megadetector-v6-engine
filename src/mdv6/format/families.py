"""Graph-family identification and adapter dispatch for the format stage.

The format stage must not assume RT-DETR forever. Identification is **structural** —
input/output names, shapes, dtypes and Q/DQ presence — never a filename heuristic.
Each family owns an adapter; stage 6 implements RT-DETR only, and YOLOv9/v10 adapters are
registered as recognised-but-not-implemented placeholders.

Unrecognised signatures fail closed with a usage error. A graph that is already formatted
(single ``det``/``v9`` output) is rejected rather than converted again.
"""

from __future__ import annotations

from dataclasses import dataclass

import onnx

from mdv6.errors import NotImplementedYet, UsageError
from mdv6.format.converters import (
    FORMATS,
    OUTPUT_SHAPES,
    append_v9_converter,
    looks_formatted,
    merge_det,
)

FAMILY_CHOICES = ("auto", "rtdetr", "yolov9", "yolov10")


def _dims(value: onnx.ValueInfoProto) -> list[int | str]:
    return [dim.dim_value or dim.dim_param for dim in value.type.tensor_type.shape.dim]


def describe_signature(model: onnx.ModelProto) -> str:
    """Short IO description for errors and sidecars."""
    inputs = ", ".join(f"{value.name}{_dims(value)}" for value in model.graph.input)
    outputs = ", ".join(f"{value.name}{_dims(value)}" for value in model.graph.output)
    return f"inputs=[{inputs}] outputs=[{outputs}]"


@dataclass
class RTDETRAdapter:
    """RT-DETR: raw ``pred_logits``/``pred_boxes`` -> ``det`` or ``v9``."""

    family: str = "rtdetr"
    supported_formats: tuple[str, ...] = FORMATS

    def identify(self, model: onnx.ModelProto) -> bool:
        """Match exactly two raw outputs with the RT-DETR query/class dimensions."""
        outputs = [(value.name, _dims(value)) for value in model.graph.output]
        if outputs != [("pred_logits", [1, 300, 3]), ("pred_boxes", [1, 300, 4])]:
            return False
        inputs = [(value.name, _dims(value)) for value in model.graph.input]
        return len(inputs) == 1 and inputs[0][1] == [1, 3, 640, 640]

    def convert(self, model: onnx.ModelProto, format_name: str, dtype: str) -> onnx.ModelProto:
        """Merge the det converter, plus the v9 layout converter when requested."""
        if format_name not in self.supported_formats:
            raise UsageError(
                f"rtdetr supports formats {self.supported_formats}, not {format_name!r}"
            )
        det = merge_det(model, dtype)
        return det if format_name == "det" else append_v9_converter(det, dtype)


@dataclass
class YoloPlaceholderAdapter:
    """Recognised family whose raw contract and formats are not implemented yet."""

    family: str
    reason: str

    @property
    def supported_formats(self) -> tuple[str, ...]:
        """No formats until the family's own raw contract is characterised."""
        return ()

    def identify(self, model: onnx.ModelProto) -> bool:
        """Never claim a graph: guessing YOLO layouts would be worse than failing."""
        return False

    def convert(self, model: onnx.ModelProto, format_name: str, dtype: str) -> onnx.ModelProto:
        """Refuse with the family-specific reason."""
        raise NotImplementedYet(self.reason)


ADAPTERS: dict[str, RTDETRAdapter | YoloPlaceholderAdapter] = {
    "rtdetr": RTDETRAdapter(),
    "yolov9": YoloPlaceholderAdapter(
        family="yolov9",
        reason=(
            "YOLOv9 graph formatting is not implemented in v1: its raw [B,7,N] contract "
            "has not been characterised against the shipped artifact"
        ),
    ),
    "yolov10": YoloPlaceholderAdapter(
        family="yolov10",
        reason=(
            "YOLOv10 graph formatting is not implemented in v1: its native [B,N,6] and "
            "YOLOv9-compatible contracts have not been characterised here"
        ),
    ),
}


def identify_family(model: onnx.ModelProto, explicit: str = "auto") -> str:
    """Identify the graph family, honouring an explicit override.

    Args:
        model: ONNX graph.
        explicit: ``auto`` or one of ``FAMILY_CHOICES``.

    Returns:
        The family name.

    Raises:
        UsageError: The graph is already formatted, the signature is unknown, or the
            explicit family disagrees with it.
        NotImplementedYet: The explicit family is a recognised placeholder.
    """
    if explicit not in FAMILY_CHOICES:
        raise UsageError(f"unknown family {explicit!r}; choose one of {FAMILY_CHOICES}")
    formatted = looks_formatted(model)
    if formatted is not None:
        raise UsageError(
            f"graph is already formatted (single output {formatted!r}); "
            "pass the raw two-output graph to 'mdv6 format'"
        )

    detected = next((name for name, adapter in ADAPTERS.items() if adapter.identify(model)), None)
    if explicit != "auto":
        if explicit in ("yolov9", "yolov10"):
            if detected == "rtdetr":
                raise UsageError(
                    f"explicit family {explicit!r} does not match the graph signature "
                    f"({describe_signature(model)})"
                )
            adapter = ADAPTERS[explicit]
            raise NotImplementedYet(str(getattr(adapter, "reason", "not implemented")))
        if detected != explicit:
            raise UsageError(
                f"explicit family {explicit!r} does not match the graph signature "
                f"({describe_signature(model)}); detected {detected or 'unknown'}"
            )
        return explicit
    if detected is None:
        raise UsageError(
            "unrecognised graph family; format expects a raw two-output graph "
            f"({describe_signature(model)}). Known families: {', '.join(ADAPTERS)}. "
            "Use --family only when the family is supported."
        )
    return detected


def expected_output(format_name: str) -> tuple[str, list[int]]:
    """Return the output tensor name and shape for a format."""
    if format_name not in OUTPUT_SHAPES:
        raise UsageError(f"unknown format {format_name!r}; choose one of {FORMATS}")
    return format_name, OUTPUT_SHAPES[format_name]
