"""ONNX graph contract: capture, compare, assert.

The contract is the structural fingerprint of a reference graph: input/output names,
dtypes and shapes, opset, and the (node name -> op type) mapping. Node *bytes* and
attribute ordering are not compared; torch versions may change serialisation details,
but a rename or a dropped/added node must fail loudly. This is the gate that stops a
model rewrite from silently detaching path-based quantization selection or the
committed scale tables.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnx

from mdv6.errors import VerificationError

ELEMENT_TYPES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
}

MAX_DIFF_EXAMPLES = 8
CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts"


def contract_path(model_key: str) -> Path:
    """Return the committed FP32 contract file for a registry model key."""
    return CONTRACTS_DIR / f"{model_key}_fp32.json"


def tensor_signature(value_info: onnx.ValueInfoProto) -> dict[str, Any]:
    """Return name, dtype and shape of a graph input/output."""
    tensor = value_info.type.tensor_type
    dims: list[int | str] = []
    for dim in tensor.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
    return {
        "name": value_info.name,
        "dtype": ELEMENT_TYPES.get(tensor.elem_type, f"unknown({tensor.elem_type})"),
        "shape": dims,
    }


def capture(model: onnx.ModelProto) -> dict[str, Any]:
    """Capture the structural contract of a loaded ONNX model."""
    graph = model.graph
    nodes = sorted((node.name, node.op_type) for node in graph.node)
    ops: dict[str, int] = {}
    for _, op_type in nodes:
        ops[op_type] = ops.get(op_type, 0) + 1
    return {
        "opset": [{"domain": imp.domain, "version": imp.version} for imp in model.opset_import],
        "input": [tensor_signature(value) for value in graph.input],
        "output": [tensor_signature(value) for value in graph.output],
        "node_count": len(nodes),
        "initializer_count": len(graph.initializer),
        "ops": dict(sorted(ops.items())),
        "nodes": [[name, op] for name, op in nodes],
    }


def capture_file(path: Path) -> dict[str, Any]:
    """Load an ONNX file and capture its contract."""
    return capture(onnx.load(str(path)))


def to_json(contract: dict[str, Any]) -> str:
    """Serialise a contract deterministically (one node per line for readable diffs)."""
    head = {key: value for key, value in contract.items() if key != "nodes"}
    body = json.dumps(head, indent=1)
    nodes = ",\n  ".join(json.dumps(entry) for entry in contract["nodes"])
    return body[:-2] + ',\n "nodes": [\n  ' + nodes + "\n ]\n}\n"


def load_contract(path: Path) -> dict[str, Any]:
    """Read a committed contract JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        contract: dict[str, Any] = json.load(handle)
    return contract


def compare(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Return human-readable differences between two contracts (empty == equal)."""
    problems: list[str] = []

    if actual["opset"] != expected["opset"]:
        problems.append(f"opset: got {actual['opset']}, expected {expected['opset']}")
    for side in ("input", "output"):
        if actual[side] != expected[side]:
            problems.append(f"{side}: got {actual[side]}, expected {expected[side]}")

    actual_nodes = {name: op for name, op in actual["nodes"]}
    expected_nodes = {name: op for name, op in expected["nodes"]}
    missing = sorted(set(expected_nodes) - set(actual_nodes))
    extra = sorted(set(actual_nodes) - set(expected_nodes))
    changed = sorted(
        name
        for name in set(actual_nodes) & set(expected_nodes)
        if actual_nodes[name] != expected_nodes[name]
    )
    if missing:
        problems.append(f"{len(missing)} expected node(s) missing: {_examples(missing)}")
    if extra:
        problems.append(f"{len(extra)} unexpected node(s): {_examples(extra)}")
    if changed:
        examples = ", ".join(
            f"{name} ({actual_nodes[name]} != {expected_nodes[name]})"
            for name in changed[:MAX_DIFF_EXAMPLES]
        )
        problems.append(f"{len(changed)} node op mismatch(es): {examples}")

    if not problems and actual["node_count"] != expected["node_count"]:
        problems.append(
            f"node count: got {actual['node_count']}, expected {expected['node_count']}"
        )
    return problems


def assert_contract(model: onnx.ModelProto, expected_path: Path) -> dict[str, Any]:
    """Capture ``model`` and assert it matches the committed contract.

    Args:
        model: The freshly exported graph.
        expected_path: Committed contract JSON.

    Returns:
        The captured contract (for logging / writing a sidecar).

    Raises:
        VerificationError: Any structural difference.
    """
    actual = capture(model)
    expected = load_contract(expected_path)
    problems = compare(actual, expected)
    if problems:
        detail = "\n  ".join(problems)
        raise VerificationError(
            f"graph contract mismatch against {expected_path.name}:\n  {detail}"
        )
    return actual


def _examples(items: list[str]) -> str:
    shown = items[:MAX_DIFF_EXAMPLES]
    suffix = "" if len(items) <= MAX_DIFF_EXAMPLES else ", ..."
    return ", ".join(shown) + suffix
