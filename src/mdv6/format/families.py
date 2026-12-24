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
    _rename_output,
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
    sides: tuple[int, ...] = (320, 448, 640)

    def identify(self, model: onnx.ModelProto) -> bool:
        """Match exactly two raw outputs with the RT-DETR query/class dimensions."""
        outputs = [(value.name, _dims(value)) for value in model.graph.output]
        if outputs != [("pred_logits", [1, 300, 3]), ("pred_boxes", [1, 300, 4])]:
            return False
        inputs = [(value.name, _dims(value)) for value in model.graph.input]
        return (
            len(inputs) == 1
            and inputs[0][1][0] == 1
            and inputs[0][1][1] == 3
            and inputs[0][1][2] == inputs[0][1][3]
            and inputs[0][1][2] in self.sides
        )

    def convert(
        self,
        model: onnx.ModelProto,
        format_name: str,
        dtype: str,
        *,
        input_size: int | None = None,
    ) -> onnx.ModelProto:
        """Merge the det converter, plus the v9 layout converter when requested."""
        if format_name not in self.supported_formats:
            raise UsageError(
                f"rtdetr supports formats {self.supported_formats}, not {format_name!r}"
            )
        if input_size is None:
            dims = _dims(model.graph.input[0])
            side: int = dims[2] if dims[1] == 3 else dims[1]  # type: ignore[assignment]
            input_size = int(side)
        det = merge_det(model, dtype, input_size=input_size)
        return det if format_name == "det" else append_v9_converter(det, dtype)


@dataclass
class YOLOv10Adapter:
    """YOLOv10-C: the export already emits the native ``det`` graph.

    Raw contract is a single ``[1, 300, 6]`` float output from either a
    uint8 ``[1, S, S, 3]`` or float32 ``[1, 3, S, S]`` input. Only ``v9``
    needs work: append the det -> ``[1, 7, 300]`` converter. ``det`` is
    a no-op and is rejected rather than silently re-emitted.
    """

    family: str = "yolov10"
    supported_formats: tuple[str, ...] = ("v9",)
    sides: tuple[int, ...] = (320, 448, 640)

    def identify(self, model: onnx.ModelProto) -> bool:
        """Match one det output from a supported uint8/float input."""
        outputs = [(value.name, _dims(value)) for value in model.graph.output]
        if len(outputs) != 1 or outputs[0][1] != [1, 300, 6]:
            return False
        if model.graph.output[0].type.tensor_type.elem_type not in (
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.FLOAT16,
        ):
            return False
        inputs = [(value.name, _dims(value)) for value in model.graph.input]
        if len(inputs) != 1:
            return False
        dims = inputs[0][1]
        elem = model.graph.input[0].type.tensor_type.elem_type
        if elem == onnx.TensorProto.UINT8:
            return dims[0] == 1 and dims[3] == 3 and dims[1] == dims[2] and dims[1] in self.sides
        if elem == onnx.TensorProto.FLOAT:
            return dims[0] == 1 and dims[1] == 3 and dims[2] == dims[3] and dims[2] in self.sides
        return False

    def convert(
        self,
        model: onnx.ModelProto,
        format_name: str,
        dtype: str,
        *,
        input_size: int | None = None,
    ) -> onnx.ModelProto:
        """Append the v9 converter to a det graph."""
        if format_name == "det":
            raise UsageError("yolov10 graphs are already det; only 'v9' needs conversion")
        if format_name not in self.supported_formats:
            raise UsageError(
                f"yolov10 supports formats {self.supported_formats}, not {format_name!r}"
            )
        _rename_output(model, "det")
        return append_v9_converter(model, dtype)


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

    def convert(
        self,
        model: onnx.ModelProto,
        format_name: str,
        dtype: str,
        *,
        input_size: int | None = None,
    ) -> onnx.ModelProto:
        """Refuse with the family-specific reason."""
        raise NotImplementedYet(self.reason)


ADAPTERS: dict[str, RTDETRAdapter | YOLOv10Adapter | YoloPlaceholderAdapter] = {
    "rtdetr": RTDETRAdapter(),
    "yolov9": YoloPlaceholderAdapter(
        family="yolov9",
        reason=(
            "YOLOv9 graph formatting is not implemented in v1: its raw [B,7,N] contract "
            "has not been characterised against the shipped artifact"
        ),
    ),
    "yolov10": YOLOv10Adapter(),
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
        if explicit == "yolov9":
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
