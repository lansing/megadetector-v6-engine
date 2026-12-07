"""Output-format stage: raw ONNX -> ``det`` or ``v9``.

The family adapter registry lives here so adding YOLOv9/v10 support later changes one
registry, not the command. Stage 6 implements only the RT-DETR adapter.
"""

from __future__ import annotations

from mdv6.format.check import check_format
from mdv6.format.converters import (
    FORMATS,
    OUTPUT_NAMES,
    OUTPUT_SHAPES,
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
from mdv6.format.pipeline import FORMAT_VERSION, FormatResult, default_output, format_graph

__all__ = [
    "ADAPTERS",
    "FAMILY_CHOICES",
    "FORMATS",
    "FORMAT_VERSION",
    "OUTPUT_NAMES",
    "OUTPUT_SHAPES",
    "DetToV9Converter",
    "FormatResult",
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
]
