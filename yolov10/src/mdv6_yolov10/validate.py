"""Structural validation for YOLOv10-C FP32 export graphs.

The contract checked here is the one the promoted gfx803 packers rely on:
a single uint8 NHWC input, a single float32 ``[1, 300, 6]`` output, opset 18,
and self-contained raw float32/int64 initializers. Learned weights may vary;
structure may not. This is a contract gate, not a numerical parity check.
"""

from __future__ import annotations

from typing import Any

import onnx
from mdv6.errors import VerificationError

from mdv6_yolov10.exporter import DEFAULT_MAX_DET, DEFAULT_OPSET

# Initializer dtypes seen in qualified exports: float32 weights/biases and
# int64 index/shape constants. Anything else (float16, uint8, ...) means a
# different export preset than the one the packers were built against.
_ALLOWED_INITIALIZER_DTYPES = {onnx.TensorProto.FLOAT, onnx.TensorProto.INT64}


def validate_yolov10_graph(
    model: onnx.ModelProto, *, side: int, input_mode: str = "uint8-nhwc"
) -> dict[str, Any]:
    """Validate ``model`` against the YOLOv10-C FP32 preset for ``side``.

    Args:
        model: A loaded ONNX model, loaded with external data disabled.
        side: Square input side the graph was exported for.
        input_mode: ``uint8-nhwc`` (uint8 ``[1, S, S, 3]``) or ``fp32-nchw``
            (float32 ``[1, 3, S, S]``).

    Returns:
        A summary dict with input/output signatures and counts, for logging
        and sidecars.

    Raises:
        VerificationError: The graph does not match the preset.
    """
    # External data first: the checker reports it generically, but callers
    # need the specific reason this preset is self-contained-only.
    for tensor in model.graph.initializer:
        if tensor.data_location != onnx.TensorProto.DEFAULT:
            raise VerificationError(
                f"initializer {tensor.name!r} uses external data; expected self-contained raw data"
            )
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise VerificationError(f"ONNX checker rejected the graph: {exc}") from exc

    opsets = [(imp.domain, imp.version) for imp in model.opset_import]
    if not _is_opset_18(opsets):
        raise VerificationError(
            f"opset imports {opsets} do not match expected opset {DEFAULT_OPSET}"
        )

    graph = model.graph
    if len(graph.input) != 1:
        raise VerificationError(f"expected exactly 1 graph input, got {len(graph.input)}")
    if input_mode == "uint8-nhwc":
        _check_io(graph.input[0], onnx.TensorProto.UINT8, [1, side, side, 3], "input")
    elif input_mode == "fp32-nchw":
        _check_io(graph.input[0], onnx.TensorProto.FLOAT, [1, 3, side, side], "input")
    else:
        raise VerificationError(f"unsupported input mode {input_mode!r}")
    if len(graph.output) != 1:
        raise VerificationError(f"expected exactly 1 graph output, got {len(graph.output)}")
    _check_io(graph.output[0], onnx.TensorProto.FLOAT, [1, DEFAULT_MAX_DET, 6], "output")

    if not graph.initializer:
        raise VerificationError("graph has no initializers")
    has_float32 = False
    for tensor in graph.initializer:
        if not tensor.raw_data:
            raise VerificationError(
                f"initializer {tensor.name!r} has no raw_data; expected raw float32/int64 weights"
            )
        if tensor.data_type not in _ALLOWED_INITIALIZER_DTYPES:
            raise VerificationError(
                f"initializer {tensor.name!r} has dtype "
                f"{onnx.TensorProto.DataType.Name(tensor.data_type)}; expected float32 or int64"
            )
        has_float32 = has_float32 or tensor.data_type == onnx.TensorProto.FLOAT
    if not has_float32:
        raise VerificationError("graph has no float32 initializers")

    input_dtype = "uint8" if input_mode == "uint8-nhwc" else "float32"
    input_shape = [1, side, side, 3] if input_mode == "uint8-nhwc" else [1, 3, side, side]
    return {
        "input": {
            "name": graph.input[0].name,
            "dtype": input_dtype,
            "shape": input_shape,
            "mode": input_mode,
        },
        "output": {
            "name": graph.output[0].name,
            "dtype": "float32",
            "shape": [1, DEFAULT_MAX_DET, 6],
        },
        "opset": DEFAULT_OPSET,
        "node_count": len(graph.node),
        "initializer_count": len(graph.initializer),
    }


def _is_opset_18(opsets: list[tuple[str, int]]) -> bool:
    """Accept one or two identical default-domain opset 18 declarations.

    ``onnx.compose.merge_models`` emits the declaration twice; a single
    declaration is the same graph. Conflicting or non-default domains are not.
    """
    if not opsets or any(domain != "" or version != DEFAULT_OPSET for domain, version in opsets):
        return False
    return len(opsets) in (1, 2)


def _check_io(
    value: onnx.ValueInfoProto,
    elem_type: int,
    expected_shape: list[int],
    label: str,
) -> None:
    """Check one graph input/output for exact dtype and static shape."""
    tensor = value.type.tensor_type
    if tensor.elem_type != elem_type:
        raise VerificationError(
            f"{label} {value.name!r} has dtype "
            f"{onnx.TensorProto.DataType.Name(tensor.elem_type)}, expected "
            f"{onnx.TensorProto.DataType.Name(elem_type)}"
        )
    shape: list[int | str] = [
        dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in tensor.shape.dim
    ]
    if shape != expected_shape:
        raise VerificationError(
            f"{label} {value.name!r} has shape {shape}, expected {expected_shape}"
        )
