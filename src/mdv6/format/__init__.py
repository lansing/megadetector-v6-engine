"""Output-format and input-wrap stage: raw ONNX -> ``det``/``v9``/``raw``.

The family adapter registry lives here so adding YOLOv9/v10 support later changes one
registry, not the command. Stage 6 implements only the RT-DETR adapter; the input
preprocessor is family-agnostic.
"""

from __future__ import annotations

from mdv6.format.check import check_format
from mdv6.format.converters import (
    FORMAT_CHOICES,
    FORMATS,
    OUTPUT_NAMES,
    OUTPUT_SHAPES,
    RAW_OUTPUTS,
    DetToV9Converter,
    YOLOCompatibleOutputConverter,
    append_v9_converter,
    export_converter,
    merge_det,
)
from mdv6.format.families import (
    ADAPTERS,
    FAMILY_CHOICES,
    RTDETRAdapter,
    YoloPlaceholderAdapter,
    describe_signature,
    identify_family,
)
from mdv6.format.input import INPUT_NAME, InputTransform, prepend
from mdv6.format.pipeline import FORMAT_VERSION, FormatResult, default_output, format_graph

__all__ = [
    "ADAPTERS",
    "FAMILY_CHOICES",
    "FORMATS",
    "FORMAT_CHOICES",
    "FORMAT_VERSION",
    "INPUT_NAME",
    "OUTPUT_NAMES",
    "OUTPUT_SHAPES",
    "RAW_OUTPUTS",
    "DetToV9Converter",
    "FormatResult",
    "InputTransform",
    "RTDETRAdapter",
    "YOLOCompatibleOutputConverter",
    "YoloPlaceholderAdapter",
    "append_v9_converter",
    "check_format",
    "default_output",
    "describe_signature",
    "export_converter",
    "format_graph",
    "identify_family",
    "merge_det",
    "prepend",
]
