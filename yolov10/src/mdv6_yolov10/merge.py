"""Prefix-preserving ONNX graph merge.

Ported from ``PytorchWildlife_Export/model_exporters/util.py`` (reference
exporter, written by the same author). The shipped YOLOv10 graphs depend on
the ``Preprocessor/`` and ``YOLO/`` node prefixes produced here, so the merge
is reproduced exactly rather than reimplemented from ``onnx.compose``.
"""

from __future__ import annotations

from pathlib import Path

import onnx


def merge_onnx_models(
    first: str | Path | onnx.ModelProto,
    second: str | Path | onnx.ModelProto,
    *,
    prefix1: str,
    prefix2: str,
) -> onnx.ModelProto:
    """Merge ``second`` after ``first``, prefixing nodes and tensors.

    Each model must have exactly one graph input and one graph output; the
    single output of ``first`` feeds the single input of ``second``.

    Args:
        first: Preprocessing graph (path or loaded model).
        second: Detector graph (path or loaded model).
        prefix1: Prefix applied to ``first``.
        prefix2: Prefix applied to ``second``.

    Returns:
        The merged model proto.
    """
    first_model = onnx.load(str(first)) if isinstance(first, (str, Path)) else first
    second_model = onnx.load(str(second)) if isinstance(second, (str, Path)) else second
    first_output = first_model.graph.output[0].name
    second_input = second_model.graph.input[0].name
    return onnx.compose.merge_models(
        first_model,
        second_model,
        io_map=[(first_output, second_input)],
        prefix1=prefix1,
        prefix2=prefix2,
    )
