"""Committed scale artifacts: build, save/load, compare.

One JSON file per (model, scheme). It holds everything that determines the quantized
graph's numbers — activation scales, weight scales, zero point, grid, and the identity
of the calibration set — so the bundled artifact is the source of truth and
``--scales recompute`` is a *reproduction*, not an approximation.

The file is the layer-1/2 contract: recomputing from the committed calibration set must
produce a bit-identical JSON. A drift is a bug in the calibrator or an unpinned
dependency, never an acceptable tolerance.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnx.numpy_helper as onh
from onnx import TensorProto

from mdv6.calib import CalibEntry
from mdv6.fetch import sha256_file
from mdv6.quant.calibrate import ActivationStats
from mdv6.quant.scheme import QuantScheme
from mdv6.quant.select import select_nodes

FORMAT = "mdv6-scales/1"
SCALES_DIR = Path(__file__).resolve().parent.parent / "scales"


def artifact_path(model_key: str, scheme_name: str) -> Path:
    """Committed scales path for a model/scheme pair."""
    return SCALES_DIR / f"{model_key}_{scheme_name}_int8.json"


def weight_scale_map(
    model: onnx.ModelProto, scheme: QuantScheme
) -> tuple[dict[str, float], set[str]]:
    """Per-tensor weight scales for every selected node's float weight initializer.

    Returns:
        ``(scales, skipped)``; an all-zero weight is marked skipped rather than given a
        meaningless scale.
    """
    init_map = {init.name: init for init in model.graph.initializer}
    init_names = set(init_map)
    targets = select_nodes(model, scheme)
    scales: dict[str, float] = {}
    skipped: set[str] = set()
    for node in targets.values():
        for index, name in enumerate(node.input):
            if not name or name not in init_names:
                continue
            if init_map[name].data_type != TensorProto.FLOAT:
                continue
            array = onh.to_array(init_map[name]).astype(np.float32)
            if array.ndim == 1 or (node.op_type == "Conv" and index >= 2):
                continue
            max_abs = float(np.max(np.abs(array))) if array.size else 0.0
            if max_abs <= 0 or not np.isfinite(max_abs):
                skipped.add(name)
                continue
            # The scale is computed in float64 and stored as float32. The quantizer must
            # round weight codes on the float64 grid: float32 division moves a code by
            # one on tensors whose scaled value lands exactly on .5 (6 of 57 conv
            # weights in the reference H_c graph).
            scales[name] = max_abs / scheme.levels
    return scales, skipped


def activation_scale_map(
    stats: Mapping[str, ActivationStats], scheme: QuantScheme
) -> tuple[dict[str, float], set[str]]:
    """Turn calibration maxima into symmetric scales; zero/non-finite tensors are skipped."""
    scales: dict[str, float] = {}
    skipped: set[str] = set()
    for name, stat in stats.items():
        if stat.max_abs <= 0 or not np.isfinite(stat.max_abs) or stat.nonfinite > 0:
            skipped.add(name)
            continue
        scales[name] = scheme.scale_for(stat.max_abs)
    return scales, skipped


def build_artifact(
    *,
    model_key: str,
    scheme: QuantScheme,
    base_onnx: Path,
    activation: Mapping[str, float],
    weight: Mapping[str, float],
    skipped_activation: Iterable[str],
    skipped_weight: Iterable[str],
    calibration: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the JSON object (deterministic key order on save)."""
    return {
        "format": FORMAT,
        "model": model_key,
        "scheme": scheme.name,
        "grid": {
            "bits": scheme.bits,
            "zero_point": scheme.zero_point,
            "activation": scheme.q_dtype,
            "weight": scheme.q_dtype,
            "activation_layout": "per_tensor",
            "weight_layout": scheme.weight_layout,
            "calibrator": scheme.calibrator,
        },
        "base": {"file": base_onnx.name, "sha256": sha256_file(base_onnx)},
        "calibration": dict(calibration),
        "activation": dict(sorted(activation.items())),
        "weight": dict(sorted(weight.items())),
        "skipped": {
            "activation": sorted(skipped_activation),
            "weight": sorted(skipped_weight),
        },
    }


def save(path: Path, artifact: Mapping[str, Any]) -> None:
    """Write a scales artifact with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(artifact, indent=1, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def load(path: Path) -> dict[str, Any]:
    """Read a scales artifact.

    Raises:
        ValueError: The file is not a recognised artifact.
    """
    with path.open("rb") as handle:
        payload: dict[str, Any] = json.load(handle)
    artifact = payload
    if artifact.get("format") != FORMAT:
        raise ValueError(f"{path}: unsupported scales format {artifact.get('format')!r}")
    return artifact


def assert_matches_base(artifact: Mapping[str, Any], base_onnx: Path, model_key: str) -> None:
    """Check the artifact was built for this base graph.

    Raises:
        ValueError: Model key or base SHA256 differ, i.e. the scales do not apply.
    """
    if artifact["model"] != model_key:
        raise ValueError(f"scales are for {artifact['model']!r}, not {model_key!r}")
    actual = sha256_file(base_onnx)
    expected = artifact["base"]["sha256"]
    if actual != expected:
        raise ValueError(
            "scales were derived for a different base graph: "
            f"artifact expects sha256 {expected[:16]}…, graph is {actual[:16]}…"
        )


def relative_deviation(
    reference: Mapping[str, float], candidate: Mapping[str, float]
) -> list[tuple[str, float]]:
    """Per-tensor relative scale deviation, largest first.

    Tensors present in only one side are omitted; callers report the coverage separately.
    """
    rows: list[tuple[str, float]] = []
    for name in sorted(set(reference) & set(candidate)):
        ref = float(reference[name])
        cand = float(candidate[name])
        if ref == 0:
            continue
        rows.append((name, abs(cand - ref) / ref))
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def calibration_identity(
    *,
    kind: str,
    manifest_path: Path | None,
    entries: Sequence[CalibEntry],
) -> dict[str, Any]:
    """Describe the calibration set for provenance and equality checks."""
    identity: dict[str, Any] = {
        "kind": kind,
        "images": [{"lila_path": entry.lila_path, "sha256": entry.sha256} for entry in entries],
    }
    if manifest_path is not None:
        identity["manifest"] = manifest_path.name
        identity["manifest_sha256"] = sha256_file(manifest_path)
    return identity
