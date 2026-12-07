"""Format stage: raw ONNX -> ``det`` or ``v9`` with a provenance sidecar.

The converter is merged after quantization (never inside the int8 region), and the graph
family is identified structurally before any conversion. See ``families.py`` for the
adapter registry.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import onnx

from mdv6.errors import UsageError, VerificationError
from mdv6.fetch import sha256_file
from mdv6.format.check import check_format
from mdv6.format.converters import dtype_name, looks_formatted
from mdv6.format.families import ADAPTERS, identify_family
from mdv6.registry import model_keys

FORMAT_VERSION = "mdv6-format/1"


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


def infer_model(path: Path) -> str | None:
    """Infer the registry key from an artifact filename."""
    for key in model_keys():
        if key in path.name:
            return key
    return None


def default_output(input_path: Path, format_name: str) -> Path:
    """Default formatted filename, e.g. ``..._int8_raw.onnx`` -> ``..._int8_det.onnx``."""
    stem = input_path.stem
    if stem.endswith("_raw"):
        stem = stem[: -len("_raw")]
    return input_path.with_name(f"{stem}_{format_name}.onnx")


def format_graph(
    input_path: Path,
    format_name: str,
    *,
    output: Path | None = None,
    family: str = "auto",
    progress: Callable[[str], None] | None = None,
) -> FormatResult:
    """Convert a raw graph to ``det`` or ``v9`` and write ``output`` plus its sidecar.

    Args:
        input_path: Raw fp32/fp16 or raw quantized ONNX graph.
        format_name: ``det`` or ``v9``.
        output: Destination; defaults to ``<stem>_<format>.onnx`` (``_raw`` stripped).
        family: ``auto`` or an explicit supported family.
        progress: Optional line reporter.

    Returns:
        A :class:`FormatResult`.

    Raises:
        UsageError: Unknown/already-formatted/unsupported graph.
        VerificationError: The formatted graph fails its structural gate.
    """
    say = progress or (lambda _: None)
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
    adapter = ADAPTERS[family_name]
    if format_name not in adapter.supported_formats:
        raise UsageError(
            f"{family_name} supports formats {adapter.supported_formats}, not {format_name!r}"
        )
    dtype = dtype_name(model.graph.input[0].type.tensor_type.elem_type)
    q_before = sum(1 for node in model.graph.node if node.op_type == "QuantizeLinear")
    dq_before = sum(1 for node in model.graph.node if node.op_type == "DequantizeLinear")
    say(f"family: {family_name}; format: {format_name}; dtype: {dtype}")

    converted = adapter.convert(model, format_name, dtype)
    problems = check_format(
        converted,
        format_name=format_name,
        dtype=dtype,
        model_key=infer_model(input_path),
        quantized=q_before > 0,
        q_before=q_before,
        dq_before=dq_before,
    )
    if problems:
        raise VerificationError("format gate failed:\n  " + "\n  ".join(problems))

    target = output or default_output(input_path, format_name)
    if target.resolve() == input_path.resolve():
        raise UsageError("output path must differ from the input graph")
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(target))

    nodes = len(converted.graph.node)
    q = sum(1 for node in converted.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in converted.graph.node if node.op_type == "DequantizeLinear")
    sidecar = target.with_name(target.name + ".json")
    payload = {
        "format": FORMAT_VERSION,
        "family": family_name,
        "output_format": format_name,
        "dtype": dtype,
        "input": {"file": input_path.name, "sha256": sha256_file(input_path)},
        "output": {
            "file": target.name,
            "sha256": sha256_file(target),
            "size_bytes": target.stat().st_size,
        },
        "counts": {"nodes": nodes, "quantize": q, "dequantize": dq},
        "converter": {
            "name": "OutputConverter" if format_name == "det" else "OutputConverter+OutputV9",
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
    )
