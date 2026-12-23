"""Running ``trtexec`` locally or inside the pinned container.

``trtexec`` is a CUDA binary; the engine it produces is tied to the GPU and the
TensorRT build that made it. Two consequences shape this module:

* the container tag is part of the output, so it is recorded in the sidecar and
  changing it is a decision, not a detail;
* paths inside the container are not the host paths, so callers pass an explicit
  host-to-container mount map and build argument lists in container space.

Local ``trtexec`` is used when it is on ``PATH``; otherwise Docker is required. The
container is the reproducible path and the one the reference engines were built with.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mdv6.errors import Mdv6Error, UsageError

DEFAULT_IMAGE = "nvcr.io/nvidia/tensorrt:26.01-py3"
TRTEXEC = "trtexec"
BUILD_TIMEOUT_S = 3600
PROFILE_TIMEOUT_S = 900


class EngineError(Mdv6Error):
    """TensorRT refused the build, or produced an unusable artifact."""


@dataclass
class RunResult:
    """A captured trtexec invocation."""

    command: list[str]
    text: str
    wall_seconds: float
    container_image: str | None = None
    device: int | None = None
    mount_pairs: list[str] = field(default_factory=list)


def local_trtexec() -> str | None:
    """Return the host ``trtexec`` path when one is installed."""
    return shutil.which(TRTEXEC)


def docker_available() -> bool:
    """True when a working Docker daemon is reachable."""
    return (
        shutil.which("docker") is not None
        and subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def docker_image_present(image: str) -> bool:
    """True when the image is already pulled."""
    return (
        subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def ensure_docker_image(image: str, progress: Callable[[str], None] | None = None) -> None:
    """Pull the pinned image when it is missing.

    Raises:
        UsageError: Docker is unavailable.
        EngineError: The pull failed.
    """
    say = progress or (lambda _: None)
    if not docker_available():
        raise UsageError(
            "Docker with the NVIDIA container toolkit is required to run trtexec "
            "(install docker, or put trtexec on PATH)"
        )
    if docker_image_present(image):
        return
    say(f"pulling {image} (first run only; several GB)")
    completed = subprocess.run(
        ["docker", "pull", image],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        tail = "\n".join(completed.stdout.strip().splitlines()[-8:])
        raise EngineError(f"docker pull {image} failed:\n{tail}")


def run_trtexec(
    args: Sequence[str],
    *,
    mounts: Sequence[tuple[Path, str]] | None = None,
    docker: bool | None = None,
    image: str = DEFAULT_IMAGE,
    device: int | None = None,
    timeout: int = BUILD_TIMEOUT_S,
    progress: Callable[[str], None] | None = None,
) -> RunResult:
    """Run ``trtexec`` with ``args``, in the container unless asked otherwise.

    Args:
        args: Container/host-space trtexec arguments, e.g. ``--onnx=/input/g.onnx``.
        mounts: ``(host directory, container path)`` pairs; append ``:ro`` to the
            container path for a read-only mount. A list, not a mapping, because the
            same host directory can be mounted twice (input read-only and output).
        docker: ``True`` forces the container, ``False`` forces a local binary,
            ``None`` prefers a local binary and falls back to Docker.
        image: Pinned TensorRT image.
        device: CUDA device index (``--gpus device=N``); all GPUs when ``None``.
        timeout: Seconds before the invocation is abandoned.
        progress: Optional line reporter.

    Raises:
        UsageError: No runner is available, or local trtexec was forced without one.
        EngineError: trtexec exited non-zero or timed out.
    """
    say = progress or (lambda _: None)
    use_docker = docker if docker is not None else local_trtexec() is None
    command: list[str]
    mount_pairs: list[str] = []
    container_image: str | None = None
    if use_docker:
        ensure_docker_image(image, progress)
        command = [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all" if device is None else f"device={device}",
        ]
        for host, target in mounts or []:
            read_only = target.endswith(":ro")
            target_path = target[:-3] if read_only else target
            command += ["-v", f"{Path(host).resolve()}:{target_path}{':ro' if read_only else ''}"]
            mount_pairs.append(f"{Path(host).resolve()} -> {target_path}")
        command += ["--entrypoint", TRTEXEC, image, *args]
        container_image = image
    else:
        binary = local_trtexec()
        if binary is None:
            raise UsageError("trtexec is not on PATH; use Docker or install TensorRT")
        command = [binary, *args]

    say("running: " + " ".join(command))
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EngineError(f"trtexec timed out after {timeout}s: {' '.join(args[:3])}") from exc
    wall = time.monotonic() - started
    text = completed.stdout or ""
    if completed.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-12:])
        raise EngineError(f"trtexec failed (exit {completed.returncode}):\n{tail}")
    return RunResult(
        command=command,
        text=text,
        wall_seconds=wall,
        container_image=container_image,
        device=device,
        mount_pairs=mount_pairs,
    )


def host_gpu_info(device: int | None = None) -> dict[str, Any]:
    """Collect the identifying facts about the GPU that will own the engine."""
    query = "name,compute_cap,driver_version,memory.total"
    command = ["nvidia-smi", f"--id={device}" if device is not None else "--id=0"]
    command += [f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise UsageError("nvidia-smi is not installed; a GPU and driver are required") from None
    if completed.returncode != 0:
        raise EngineError(
            "nvidia-smi failed; a GPU and driver are required: "
            + completed.stderr.strip().splitlines()[-1]
        )
    name, compute_cap, driver, memory = [part.strip() for part in completed.stdout.split(",")]
    major, minor = compute_cap.split(".")
    return {
        "gpu_name": name,
        "compute_capability": compute_cap,
        "sm": int(major) * 10 + int(minor),
        "driver_version": driver,
        "memory_mib": int(memory),
    }


def host_id() -> dict[str, object]:
    """Stable machine identity for sidecars (never used to gate anything)."""
    return {
        "hostname": os.uname().nodename,
        "machine": os.uname().machine,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def parse_versions(text: str) -> dict[str, str]:
    """Extract TensorRT and CUDA versions from trtexec output."""
    versions: dict[str, str] = {}
    lowered = text.lower()
    for line in text.splitlines():
        stripped = line.strip()
        if "tensorrt version" in stripped.lower():
            versions["trt"] = stripped.lower().split("tensorrt version", 1)[1].strip(" :")
        if "[trt] version" in lowered and "trt" not in versions:
            # ``[I] [TRT] Version: 10.14.1`` in some builds
            versions["trt"] = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
        if "TensorRT v" in stripped and "trt_build" not in versions:
            marker = stripped.split("TensorRT v", 1)[1].split("]", 1)[0].strip()
            if marker.isdigit():
                versions["trt_build"] = marker
        if stripped.startswith("[I] CUDA version:"):
            versions["cuda"] = stripped.split(":", 1)[1].strip()
    return versions


def image_digest(image: str) -> str | None:
    """Repo digest of a pulled image, when Docker can report one."""
    completed = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{json .RepoDigests}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    try:
        digests = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None
    return digests[0] if digests else None
