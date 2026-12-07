"""Engine metadata sidecars.

An engine without a valid sidecar is not a distributable artifact: it cannot be
attributed to a GPU, a TensorRT version or an ONNX graph, and a 5090 engine must never be
mistaken for a portable file. Sidecar is written atomically before the build is reported
successful, and every reader verifies the recorded hashes.

Convention: ``<engine>.json`` next to ``<engine>``, layer info at
``<engine>.layers.json`` and the trtexec transcript at ``<engine>.build.log``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mdv6.errors import UsageError, VerificationError
from mdv6.fetch import sha256_file
from mdv6.trt.runtime import host_gpu_info

ENGINE_FORMAT = "mdv6-engine/1"


def sidecar_path(engine: Path) -> Path:
    """Return ``<engine>.json``."""
    return engine.with_name(engine.name + ".json")


def layers_path(engine: Path) -> Path:
    """Return ``<engine>.layers.json``."""
    return engine.with_name(engine.name + ".layers.json")


def log_path(engine: Path) -> Path:
    """Return ``<engine>.build.log``."""
    return engine.with_name(engine.name + ".build.log")


def write_sidecar(
    engine: Path,
    *,
    onnx: Path,
    model: str | None,
    precision: str,
    build: dict[str, Any],
    host: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> Path:
    """Write the sidecar JSON next to ``engine`` and return its path.

    Args:
        engine: Built engine file.
        onnx: ONNX graph the engine was parsed from.
        model: Registry key, when it can be inferred.
        precision: ``int8`` or ``fp16``.
        build: Build facts (flags, tool, image, versions, timings).
        host: GPU/host facts; collected from ``nvidia-smi`` when omitted.
        profile: Optional latency block written after a timing run.
    """
    host = host or host_gpu_info()
    payload: dict[str, Any] = {
        "format": ENGINE_FORMAT,
        "model": model,
        "precision": precision,
        "engine": {
            "file": engine.name,
            "sha256": sha256_file(engine),
            "size_bytes": engine.stat().st_size,
        },
        "onnx": {"file": onnx.name, "sha256": sha256_file(onnx)},
        "host": host,
        "build": build,
        "profile": profile,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    target = sidecar_path(engine)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def read_sidecar(engine: Path) -> dict[str, Any]:
    """Read a sidecar without validating it.

    Raises:
        VerificationError: Missing or malformed sidecar.
    """
    path = sidecar_path(engine)
    if not path.exists():
        raise VerificationError(
            f"engine has no sidecar: {path}; engines without provenance are not valid artifacts"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerificationError(f"malformed engine sidecar {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != ENGINE_FORMAT:
        raise VerificationError(
            f"unsupported engine sidecar format in {path}; expected {ENGINE_FORMAT}"
        )
    return payload


def load_sidecar(engine: Path) -> dict[str, Any]:
    """Alias for :func:`read_sidecar` used by callers that expect a validating read."""
    return read_sidecar(engine)


def verify_engine(engine: Path) -> tuple[dict[str, Any], list[str]]:
    """Validate the engine against its sidecar and return ``(sidecar, warnings)``.

    Raises:
        VerificationError: Missing engine/sidecar, hash or size mismatch, or a sidecar
            for a different file.
    """
    if not engine.exists():
        raise VerificationError(f"engine not found: {engine}")
    payload = read_sidecar(engine)
    recorded = payload.get("engine", {})
    actual_sha = sha256_file(engine)
    if recorded.get("sha256") != actual_sha:
        raise VerificationError(
            f"engine hash mismatch: sidecar says {recorded.get('sha256')}, file is {actual_sha}"
        )
    if recorded.get("size_bytes") != engine.stat().st_size:
        raise VerificationError(
            f"engine size mismatch: sidecar says {recorded.get('size_bytes')}, "
            f"file is {engine.stat().st_size}"
        )

    warnings: list[str] = []
    host = payload.get("host", {})
    try:
        current = host_gpu_info()
    except UsageError:  # pragma: no cover - nvidia-smi missing on CPU-only hosts
        current = {}
    if current and host.get("gpu_name") != current.get("gpu_name"):
        warnings.append(
            f"engine was built for {host.get('gpu_name')} (SM {host.get('sm')}), "
            f"this host has {current.get('gpu_name')} (SM {current.get('sm')}); "
            "engines are per-GPU, not portable"
        )
    return payload, warnings


def require_sidecar(engine: Path) -> dict[str, Any]:
    """Return the sidecar, raising a usage error when it is absent.

    Used by commands that read metadata rather than run the engine.
    """
    path = sidecar_path(engine)
    if not path.exists():
        raise UsageError(
            f"no sidecar for {engine}: expected {path}. Rebuild the engine with 'mdv6 engine'."
        )
    return read_sidecar(engine)


def set_profile(engine: Path, profile: dict[str, object]) -> None:
    """Attach a timing block to an existing sidecar, preserving build provenance."""
    payload = read_sidecar(engine)
    payload["profile"] = profile
    target = sidecar_path(engine)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
