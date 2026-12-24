"""Quantization pipeline: scales -> QDQ -> raw-graph structural gate.

Kept out of ``cli.py`` so the same steps are callable from tests and scripts. The three
scale sources are:

``bundled``   the committed artifact; the default, offline, byte-stable path;
``recompute`` calibrate from the committed manifest and require bit-identical output;
``custom``    calibrate from ``--calib-dir``; deviation from bundled is printed and the
              result is labelled non-bundled in its sidecar.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnx

from mdv6 import paths
from mdv6.calib import CalibEntry, load_manifest
from mdv6.errors import UsageError, VerificationError
from mdv6.fetch import sha256_file
from mdv6.quant.calibrate import collect_stats, summarise
from mdv6.quant.check import check_raw_structure
from mdv6.quant.qdq import apply_qdq, plan_pairs
from mdv6.quant.scales import (
    activation_scale_map,
    artifact_path,
    assert_matches_base,
    build_artifact,
    calibration_identity,
    load,
    relative_deviation,
    save,
    weight_scale_map,
)
from mdv6.quant.scheme import QuantScheme

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COMMITTED_KIND = "committed-set"


@dataclass
class QuantizeResult:
    """What the pipeline produced, for printing and sidecars."""

    output: Path
    sidecar: Path
    nodes: int
    quantize: int
    dequantize: int
    scales_kind: str
    activation_edges: int
    weights: int
    calibration: dict[str, Any]
    deviations: list[tuple[str, float]] = field(default_factory=list)

    @property
    def max_deviation(self) -> float:
        """Largest per-tensor relative deviation from bundled scales (custom mode)."""
        return max((value for _, value in self.deviations), default=0.0)


def cached_calibration_paths(cache_dir: Path | None, entries: Sequence[CalibEntry]) -> list[Path]:
    """Resolve manifest entries against the calibration cache.

    Raises:
        FileNotFoundError: The cache is cold; callers turn this into a clear message.
    """
    root = paths.calib_dir(cache_dir)
    return [root / entry.cache_path for entry in entries]


def local_calibration_paths(directory: Path) -> list[Path]:
    """Sorted images from a user-supplied calibration directory.

    Raises:
        ValueError: The directory holds no supported images.
    """
    images = sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"no images with suffixes {sorted(IMAGE_SUFFIXES)} in {directory}")
    return images


def recompute_scales(
    base_model: onnx.ModelProto,
    scheme: QuantScheme,
    model_key: str,
    base_path: Path,
    images: Sequence[Path],
    *,
    kind: str,
    manifest_path: Path | None,
    entries: Sequence[CalibEntry],
    input_size: int = 640,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate and build a scales artifact in memory.

    Returns:
        ``(artifact, summary)``.
    """
    edges = plan_pairs(base_model, scheme)
    stats = collect_stats(base_model, edges, images, input_size=input_size)
    activation, skipped_a = activation_scale_map(stats, scheme)
    weight, skipped_w = weight_scale_map(base_model, scheme)
    artifact = build_artifact(
        model_key=model_key,
        scheme=scheme,
        base_onnx=base_path,
        activation=activation,
        weight=weight,
        skipped_activation=skipped_a,
        skipped_weight=skipped_w,
        calibration=calibration_identity(kind=kind, manifest_path=manifest_path, entries=entries),
    )
    return artifact, summarise(stats)


def _load_bundled(model_key: str, scheme: QuantScheme, base_path: Path) -> dict[str, Any]:
    path = artifact_path(model_key, scheme.name)
    if not path.exists():
        raise UsageError(
            f"no bundled scales at {path}; run 'mdv6 quantize --scales recompute' with a "
            "warm calibration cache to derive them"
        )
    artifact = load(path)
    assert_matches_base(artifact, base_path, model_key)
    if artifact["scheme"] != scheme.name:
        raise ValueError(
            f"bundled scales are for scheme {artifact['scheme']!r}, not {scheme.name!r}"
        )
    return artifact


def quantize(
    *,
    model_key: str,
    scheme: QuantScheme,
    base_path: Path,
    output: Path,
    scales: str = "bundled",
    calib_dir: Path | None = None,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    input_size: int = 640,
) -> QuantizeResult:
    """Run the full quantize stage and write ``output`` plus its sidecar.

    Args:
        model_key: Registry key (``rtdetr-c`` / ``rtdetr-e``).
        scheme: Quantization design.
        base_path: Raw fp32 ONNX export.
        output: Destination ONNX file.
        scales: ``bundled``, ``recompute`` or ``custom`` (implied by ``calib_dir``).
        calib_dir: User image directory for custom scales.
        cache_dir: Calibration cache override.
        progress: Optional line reporter.
        input_size: Square side of the base graph; calibration images and
            the structure gate use this resolution.

    Returns:
        A :class:`QuantizeResult`.

    Raises:
        FileNotFoundError: Bundled scales or calibration images are missing.
        ValueError: Scales do not match the base graph, or the structure gate fails.
        VerificationError: Recompute does not reproduce the bundled scales exactly.
    """
    say = progress or (lambda _: None)
    base_model = onnx.load(str(base_path))
    base_sha = sha256_file(base_path)

    mode = "custom" if calib_dir is not None else scales
    # The 640 bundled artifact is the reproducibility reference: any
    # integrity error (bad base SHA, wrong model/scheme, malformed JSON)
    # is fatal, never a silent fallback to recalibration. Only other
    # sides, which have no bundled reference, may recompute freely.
    if input_size == 640 or mode == "bundled":
        bundled = _load_bundled(model_key, scheme, base_path)
    else:
        try:
            bundled = _load_bundled(model_key, scheme, base_path)
        except (UsageError, ValueError):
            bundled = None
            say("no bundled scales for this base; recomputing")

    if mode == "bundled":
        assert bundled is not None
        artifact = bundled
        calibration = dict(artifact["calibration"])
    else:
        entries: Sequence[CalibEntry] = []
        if calib_dir is not None:
            images = local_calibration_paths(calib_dir)
            kind = "custom-dir"
            manifest_path = None
        else:
            entries = load_manifest()
            manifest_path = None
            images = cached_calibration_paths(cache_dir, entries)
            missing = [str(path) for path in images if not path.exists()]
            if missing:
                raise UsageError(
                    f"calibration cache is cold: {len(missing)} of {len(images)} images missing "
                    f"(first: {missing[0]}). Run 'mdv6 fetch-calib' first."
                )
            kind = COMMITTED_KIND
        say(f"calibrating {len(images)} image(s) over {len(plan_pairs(base_model, scheme))} edges")
        artifact, summary = recompute_scales(
            base_model,
            scheme,
            model_key,
            base_path,
            images,
            kind=kind,
            manifest_path=manifest_path,
            entries=entries,
            input_size=input_size,
        )
        say(
            f"calibration: {summary['observed']} tensors observed, "
            f"{len(summary['skipped'])} skipped, "
            f"{summary['nonfinite_tensors']} with non-finite values"
        )
        calibration = dict(artifact["calibration"])
        if mode == "recompute" and bundled is not None:
            if json.dumps(artifact, sort_keys=True) != json.dumps(bundled, sort_keys=True):
                raise VerificationError(
                    "recomputed scales differ from the bundled artifact; this is a bug in "
                    "the calibrator or a dependency drift, not an acceptable tolerance"
                )
            say("recomputed scales are identical to the bundled artifact")

    activation = artifact["activation"]
    weight = artifact["weight"]
    skipped_weights = set(artifact["skipped"]["weight"])

    quantized = apply_qdq(
        base_model,
        scheme,
        activation,
        weight,
        skipped_weights,
    )
    problems = check_raw_structure(quantized, model_key, scheme, input_size=input_size)
    if problems:
        raise VerificationError("structural gate failed:\n  " + "\n  ".join(problems))

    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(quantized, str(output))
    nodes = len(quantized.graph.node)
    q = sum(1 for node in quantized.graph.node if node.op_type == "QuantizeLinear")
    dq = sum(1 for node in quantized.graph.node if node.op_type == "DequantizeLinear")

    # Deviation is only meaningful when a bundled reference was actually
    # compared; otherwise it stays unknown rather than claiming 0.0.
    deviations: list[tuple[str, float]] = []
    compared = bundled is not None and mode != "bundled"
    if compared and bundled is not None:
        deviations = relative_deviation(bundled["activation"], artifact["activation"])

    sidecar = output.with_name(output.name + ".json")
    sidecar_obj = {
        "format": "mdv6-quantized/1",
        "model": model_key,
        "scheme": scheme.name,
        "base": {"file": base_path.name, "sha256": base_sha},
        "output": {"file": output.name, "sha256": sha256_file(output)},
        "graph": "raw",
        "counts": {"nodes": nodes, "quantize": q, "dequantize": dq},
        "inputs": [value.name for value in quantized.graph.input],
        "outputs": [value.name for value in quantized.graph.output],
        "scales": {
            "kind": mode,
            "artifact": artifact_path(model_key, scheme.name).name,
            "input_size": input_size,
            "activation_edges": len(activation),
            "weights": len(weight),
            "bundled_identical": True if mode == "bundled" or compared else None,
            "max_relative_deviation": (
                max((value for _, value in deviations), default=0.0) if compared else None
            ),
        },
        "calibration": calibration,
        "structure_gate": "pass",
    }
    sidecar.write_text(json.dumps(sidecar_obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    return QuantizeResult(
        output=output,
        sidecar=sidecar,
        nodes=nodes,
        quantize=q,
        dequantize=dq,
        scales_kind=mode,
        activation_edges=len(activation),
        weights=len(weight),
        calibration=calibration,
        deviations=deviations,
    )


def build_bundled_scales(
    *,
    model_key: str,
    scheme: QuantScheme,
    base_path: Path,
    cache_dir: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Derive and write the committed scales artifact from the calibration cache.

    Used by the one-time authoring step; ``quantize --scales recompute`` asserts the
    result equals what this wrote.
    """
    base_model = onnx.load(str(base_path))
    entries = load_manifest()
    images = cached_calibration_paths(cache_dir, entries)
    missing = [str(path) for path in images if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"calibration cache is cold: {len(missing)} of {len(images)} images missing"
        )
    artifact, _ = recompute_scales(
        base_model,
        scheme,
        model_key,
        base_path,
        images,
        kind=COMMITTED_KIND,
        manifest_path=None,
        entries=entries,
    )
    target = (out_dir or artifact_path(model_key, scheme.name).parent) / (
        f"{model_key}_{scheme.name}_int8.json"
    )
    save(target, artifact)
    return target
