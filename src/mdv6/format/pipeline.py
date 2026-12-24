"""Format stage: raw ONNX -> ``det``/``v9``/``raw`` with a provenance sidecar.

The converter is merged after quantization (never inside the int8 region), and the graph
family is identified structurally before any conversion. See ``families.py`` for the
adapter registry.

Input preprocessing (``--input-uint8`` / ``--input-nhwc``) is prepended here, after the
output converter, so it wraps the finished graph and stays outside the int8 region. See
``input.py`` for the ordering rules.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.fetch import sha256_file
from mdv6.format.check import check_format
from mdv6.format.converters import FORMAT_CHOICES, dtype_name, input_dtype_name, looks_formatted
from mdv6.format.families import ADAPTERS, identify_family
from mdv6.format.input import InputTransform, nchw_dims, prepend
from mdv6.registry import model_keys

FORMAT_VERSION = "mdv6-format/2"


@dataclass
class FormatResult:
    """Result of one format conversion."""

    output: Path
    sidecar: Path
    family: str
    format_name: str
    dtype: str
    nodes: int
    quantize: int
    dequantize: int
    input_dtype: str
    input_shape: list[int] = field(default_factory=list)
    transform: InputTransform = field(default_factory=InputTransform)


def infer_model(path: Path) -> str | None:
    """Infer the registry key from an artifact filename."""
    for key in model_keys():
        if key in path.name:
            return key
    return None


def default_output(
    input_path: Path, format_name: str, transform: InputTransform | None = None
) -> Path:
    """Default formatted filename.

    ``..._int8_raw.onnx`` becomes ``..._int8_det.onnx`` (or ``_v9``); a ``raw`` format
    keeps ``_raw`` and only appends the input-transform suffix. Examples:
    ``..._int8_v9_uint8_nhwc.onnx``, ``..._int8_raw_uint8_nhwc.onnx``.
    """
    transform = transform or InputTransform()
    stem = input_path.stem
    if format_name != "raw" and stem.endswith("_raw"):
        stem = stem[: -len("_raw")]
    suffix = "" if format_name == "raw" else f"_{format_name}"
    return input_path.with_name(f"{stem}{suffix}{transform.suffix}.onnx")


def format_graph(
    input_path: Path,
    format_name: str,
    *,
    output: Path | None = None,
    family: str = "auto",
    transform: InputTransform | None = None,
    progress: Callable[[str], None] | None = None,
) -> FormatResult:
    """Convert a raw graph to ``det``/``v9`` (or wrap its input as ``raw``).

    Args:
        input_path: Raw fp32/fp16 or raw quantized ONNX graph.
        format_name: ``det``, ``v9`` or ``raw`` (input transforms only).
        output: Destination; defaults to ``<stem>_<format><transform>.onnx``.
        family: ``auto`` or an explicit supported family.
        transform: Optional in-graph input preprocessing.
        progress: Optional line reporter.

    Returns:
        A :class:`FormatResult`.

    Raises:
        UsageError: Unknown/already-formatted/unsupported graph, or a no-op request.
        VerificationError: The formatted graph fails its structural gate.
    """
    say = progress or (lambda _: None)
    transform = transform or InputTransform()
    if format_name not in FORMAT_CHOICES:
        raise UsageError(f"unknown format {format_name!r}; choose one of {FORMAT_CHOICES}")
    if format_name == "raw" and not transform.enabled:
        raise UsageError(
            "format raw would change nothing; pass --input-uint8 and/or --input-nhwc, "
            "or a det/v9 format"
        )
    if not input_path.exists():
        raise UsageError(f"ONNX graph not found: {input_path}")
    model = onnx.load(str(input_path))
    formatted = looks_formatted(model)
    if formatted is not None:
        raise UsageError(
            f"{input_path.name} is already formatted (output {formatted!r}); "
            "format expects the raw two-output graph"
        )

    family_name = identify_family(model, family)
    if family_name == "yolov10" and transform.enabled:
        raise UsageError(
            "yolov10 graphs already carry their input preset (uint8-nhwc or fp32-nchw); "
            "input transforms apply to raw float graphs only"
        )
    if len(model.graph.input) != 1:
        raise UsageError(f"expected one graph input, found {len(model.graph.input)}")
    raw_input = model.graph.input[0]
    base_dims = nchw_dims(raw_input)
    if family_name == "yolov10":
        # The yolov10 contract is defined by its det output; the input may
        # already be uint8 NHWC or float32 NCHW.
        try:
            dtype = dtype_name(model.graph.output[0].type.tensor_type.elem_type)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
    else:
        elem_type = raw_input.type.tensor_type.elem_type
        if elem_type == onnx.TensorProto.UINT8:
            raise UsageError(
                f"{input_path.name} already has a uint8 input; the canonical graph to wrap "
                "is the float32 export from 'mdv6 export' or the raw graph from 'mdv6 quantize'"
            )
        try:
            dtype = dtype_name(elem_type)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc

    q_before = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq_before = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    steps = transform.describe()
    say(
        f"family: {family_name}; format: {format_name}; dtype: {dtype}"
        + (f"; input: {', '.join(steps)}" if steps else "")
    )

    if format_name == "raw":
        converted = model
    else:
        adapter = ADAPTERS[family_name]
        if format_name not in adapter.supported_formats:
            raise UsageError(
                f"{family_name} supports formats {adapter.supported_formats}, not {format_name!r}"
            )
        # The det converter rescales normalized boxes by the input side;
        # derive it from the raw input (uint8 NHWC: dims[1], float NCHW:
        # dims[2]).
        elem_type = raw_input.type.tensor_type.elem_type
        input_size = base_dims[1] if elem_type == onnx.TensorProto.UINT8 else base_dims[2]
        converted = adapter.convert(model, format_name, dtype, input_size=input_size)
    converted = prepend(converted, transform, compute_dtype=dtype)

    problems = check_format(
        converted,
        format_name=format_name,
        dtype=dtype,
        family=family_name,
        model_key=infer_model(input_path),
        quantized=q_before > 0,
        q_before=q_before,
        dq_before=dq_before,
        transform=transform,
        base_dims=base_dims,
    )
    if problems:
        raise VerificationError("format gate failed:\n  " + "\n  ".join(problems))

    target = output or default_output(input_path, format_name, transform)
    if target.resolve() == input_path.resolve():
        raise UsageError("output path must differ from the input graph")
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(target))

    nodes = len(converted.graph.node)
    q = sum(1 for node in converted.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in converted.graph.node if node.op_type == "DequantizeLinear")
    graph_input = converted.graph.input[0]
    input_shape = [dim.dim_value for dim in graph_input.type.tensor_type.shape.dim]
    # Report the actual input of the converted graph, not the converter
    # dtype: yolov10 disables input transforms, so its input stays
    # whatever the export used (uint8 NHWC or float32 NCHW).
    try:
        input_dtype = input_dtype_name(graph_input.type.tensor_type.elem_type)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    sidecar = target.with_name(target.name + ".json")
    payload = {
        "format": FORMAT_VERSION,
        "family": family_name,
        "output_format": format_name,
        "dtype": dtype,
        "input": {"file": input_path.name, "sha256": sha256_file(input_path)},
        "graph_input": {
            "name": graph_input.name,
            "dtype": input_dtype,
            "shape": input_shape,
        },
        "input_transform": {
            "uint8": transform.uint8,
            "nhwc": transform.nhwc,
            "normalise": transform.normalise,
            "steps": steps,
        },
        "output": {
            "file": target.name,
            "sha256": sha256_file(target),
            "size_bytes": target.stat().st_size,
        },
        "counts": {"nodes": nodes, "quantize": q, "dequantize": dq},
        "converter": {
            "name": _converter_name(format_name),
            "version": FORMAT_VERSION,
            "dtype": dtype,
        },
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sidecar.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    say(f"wrote {target} ({nodes} nodes, {q} Q, {dq} DQ)")
    return FormatResult(
        output=target,
        sidecar=sidecar,
        family=family_name,
        format_name=format_name,
        dtype=dtype,
        nodes=nodes,
        quantize=q,
        dequantize=dq,
        input_dtype=input_dtype,
        input_shape=input_shape,
        transform=transform,
    )


def _converter_name(format_name: str) -> str:
    if format_name == "det":
        return "OutputConverter"
    if format_name == "v9":
        return "OutputConverter+OutputV9"
    return "none"
