"""Latency measurement for TensorRT engines.

Two decisions are baked in, both learned the hard way elsewhere:

* the metric is **GPU Compute Time median**, not trtexec's ``Latency`` line (host
  enqueue overhead is not what a batched inference server pays);
* a number is an aggregate of **five blocks**, alternating order when more than one
  engine is measured, so a single warm-up or a background process cannot be mistaken
  for a result. CoV across blocks is reported with the median.

Engines are measured from the saved file (``--loadEngine``), never from a build process,
so the timing run is identical for a newly built engine and a reference engine.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mdv6.trt.runtime import (
    DEFAULT_IMAGE,
    EngineError,
    run_trtexec,
)

COMPUTE_RE = re.compile(
    r"GPU Compute Time: min = (?P<min>[\d.]+) ms, max = (?P<max>[\d.]+) ms, "
    r"mean = (?P<mean>[\d.]+) ms, median = (?P<median>[\d.]+) ms"
)


@dataclass
class Timing:
    """Median latency of one engine over its measurement blocks."""

    metric: str
    iterations: int
    warmup_ms: int
    block_medians_ms: list[float] = field(default_factory=list)
    block_min_ms: list[float] = field(default_factory=list)
    block_max_ms: list[float] = field(default_factory=list)

    @property
    def median_ms(self) -> float:
        """Median of the per-block medians."""
        return statistics.median(self.block_medians_ms)

    @property
    def min_ms(self) -> float:
        """Smallest per-block median."""
        return min(self.block_medians_ms)

    @property
    def max_ms(self) -> float:
        """Largest per-block median."""
        return max(self.block_medians_ms)

    @property
    def mean_ms(self) -> float:
        """Mean of the per-block medians."""
        return statistics.fmean(self.block_medians_ms)

    @property
    def cov(self) -> float:
        """Coefficient of variation across blocks (population standard deviation)."""
        if len(self.block_medians_ms) < 2:
            return 0.0
        return statistics.pstdev(self.block_medians_ms) / self.mean_ms

    def as_dict(self, blocks: int) -> dict[str, object]:
        """JSON form for the engine sidecar."""
        return {
            "metric": self.metric,
            "iterations": self.iterations,
            "warmup_ms": self.warmup_ms,
            "blocks": blocks,
            "block_medians_ms": [round(value, 6) for value in self.block_medians_ms],
            "block_min_ms": [round(value, 6) for value in self.block_min_ms],
            "block_max_ms": [round(value, 6) for value in self.block_max_ms],
            "median_ms": round(self.median_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "max_ms": round(self.max_ms, 6),
            "cov": round(self.cov, 6),
        }


def parse_gpu_compute_time(text: str) -> dict[str, float]:
    """Parse the last ``GPU Compute Time`` line of a trtexec transcript.

    Raises:
        EngineError: The line is absent (the engine did not run).
    """
    matches = list(COMPUTE_RE.finditer(text))
    if not matches:
        raise EngineError("trtexec output has no 'GPU Compute Time' line; cannot report a latency")
    match = matches[-1]
    return {name: float(value) for name, value in match.groupdict().items()}


def _one_block(
    engine: Path,
    *,
    container_dir: str,
    iterations: int,
    warmup_ms: int,
    docker: bool | None,
    image: str,
    device: int | None,
) -> tuple[dict[str, float], str]:
    """Time one engine in a fresh trtexec process."""
    result = run_trtexec(
        [
            f"--loadEngine={container_dir}/{engine.name}",
            f"--iterations={iterations}",
            f"--warmUp={warmup_ms}",
            "--useSpinWait",
        ],
        mounts=[(engine.parent, container_dir)],
        docker=docker,
        image=image,
        device=device,
        timeout=900,
    )
    return parse_gpu_compute_time(result.text), result.text


def time_engines(
    engines: Sequence[Path],
    *,
    blocks: int = 5,
    iterations: int = 1000,
    warmup_ms: int = 1000,
    docker: bool | None = None,
    image: str = DEFAULT_IMAGE,
    device: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[Path, Timing]:
    """Measure one or more engines over alternating blocks.

    Args:
        engines: Engine files, measured in the same session.
        blocks: Number of blocks (5 in the reference protocol).
        iterations: Minimum iterations per block.
        warmup_ms: trtexec warm-up duration in milliseconds.
        docker: See :func:`mdv6.trt.runtime.run_trtexec`.
        image: Pinned TensorRT image.
        device: CUDA device index.
        progress: Optional line reporter.

    Returns:
        Mapping from engine path to :class:`Timing`.

    Raises:
        EngineError: An engine produced no timing line.
        ValueError: No engines, or duplicate filenames that would collide in a mount.
    """
    say = progress or (lambda _: None)
    if blocks < 1:
        raise ValueError("blocks must be at least 1")
    if not engines:
        raise ValueError("no engines to time")
    names = [engine.name for engine in engines]
    if len(set(names)) != len(names):
        raise ValueError("engines must have distinct filenames for container mounts")

    container_dirs: dict[Path, str] = {}
    for index, engine in enumerate(engines):
        container_dirs.setdefault(engine.parent, f"/engines{index}")

    timings = {
        engine: Timing(metric="GPU Compute Time median", iterations=iterations, warmup_ms=warmup_ms)
        for engine in engines
    }
    for block in range(blocks):
        order = list(engines) if block % 2 == 0 else list(reversed(engines))
        for engine in order:
            stats, _ = _one_block(
                engine,
                container_dir=container_dirs[engine.parent],
                iterations=iterations,
                warmup_ms=warmup_ms,
                docker=docker,
                image=image,
                device=device,
            )
            timing = timings[engine]
            timing.block_medians_ms.append(stats["median"])
            timing.block_min_ms.append(stats["min"])
            timing.block_max_ms.append(stats["max"])
            say(f"block {block + 1}/{blocks}: {engine.name} median {stats['median']:.6f} ms")
    return timings
