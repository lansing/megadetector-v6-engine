"""Fetch and verify model checkpoints.

Resolution order, all local: the cache is the only state.

1. ``<cache>/checkpoints/<filename>`` exists and hashes correctly → no-op.
2. It exists but does not hash correctly → re-download (never trust a corrupt cache).
3. It does not exist → download to ``<filename>.part``, verify, then ``os.replace``.

A download is only ever exposed under its final name once its SHA256 matches the
registry pin, so an interrupted run can never leave a half-file that looks valid.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TextIO

from mdv6 import paths
from mdv6.calib import CalibEntry
from mdv6.errors import DownloadError, VerificationError
from mdv6.registry import ModelSpec

CHUNK_BYTES = 1 << 20  # 1 MiB
PROGRESS_INTERVAL_S = 1.0
USER_AGENT = "mdv6/0.1 (+https://github.com/OWNER/megadetector-v6-engine)"


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Outcome of a checkpoint fetch."""

    path: Path
    sha256: str
    size_bytes: int
    downloaded: bool


def sha256_file(path: Path) -> str:
    """Return the hex SHA256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_checkpoint(
    spec: ModelSpec,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    url: str | None = None,
    stream: TextIO = sys.stderr,
) -> FetchResult:
    """Download ``spec`` into the checkpoint cache, verifying its SHA256.

    Args:
        spec: Registry entry to fetch.
        cache_dir: Cache root override, for tests and containers.
        force: Re-download even if a valid cached copy exists.
        url: Download URL override (mirrors, tests). Defaults to ``spec.url``.
        stream: Text stream for progress output.

    Returns:
        The verified cache path and whether bytes were transferred.

    Raises:
        DownloadError: The remote artifact could not be retrieved.
        VerificationError: The downloaded bytes do not match the pinned hash/size.
    """
    if not spec.sha256:
        raise VerificationError(
            f"model {spec.key!r} has no pinned SHA256; refusing to trust a download"
        )

    directory = paths.ensure_dir(paths.checkpoints_dir(cache_dir))
    destination = directory / spec.filename

    if destination.exists() and not force:
        if _matches(destination, spec):
            return FetchResult(
                path=destination,
                sha256=spec.sha256,
                size_bytes=destination.stat().st_size,
                downloaded=False,
            )
        _report(f"cached {destination.name} is corrupt or stale; re-downloading", stream)

    _report(
        f"fetching {spec.display_name}: {spec.size_mib:.1f} MiB from {url or spec.url}",
        stream,
    )
    download_file(
        url or spec.url,
        destination,
        expected_sha256=spec.sha256,
        expected_size=spec.size_bytes,
        stream=stream,
    )
    return FetchResult(
        path=destination,
        sha256=spec.sha256,
        size_bytes=destination.stat().st_size,
        downloaded=True,
    )


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str,
    expected_size: int | None = None,
    timeout: float = 120.0,
    retries: int = 3,
    stream: TextIO = sys.stderr,
    progress: bool = True,
) -> Path:
    """Download ``url`` to ``destination`` atomically, verifying size and SHA256.

    Args:
        url: Source URL; ``file://`` works and is used by the tests.
        destination: Final path. The file appears here only after verification.
        expected_sha256: Required hex SHA256 of the payload.
        expected_size: Optional expected length in bytes.
        timeout: Per-read socket timeout in seconds.
        retries: Number of attempts for transient network failures.
        stream: Text stream for progress output.
        progress: Render periodic progress lines (off for the 100 small image fetches).

    Returns:
        ``destination``.

    Raises:
        DownloadError: Network failure after all retries.
        VerificationError: Payload mismatch; the temporary file is removed.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        if part.exists():
            part.unlink()
        try:
            digest, size = _stream_to_part(url, part, expected_size, timeout, stream, progress)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            _report(f"attempt {attempt}/{retries} failed: {exc}", stream)
            if attempt < retries:
                time.sleep(2.0 * attempt)
            continue

        if expected_size is not None and size != expected_size:
            part.unlink(missing_ok=True)
            raise VerificationError(
                f"size mismatch for {url}: expected {expected_size} bytes, got {size}"
            )
        if digest != expected_sha256:
            part.unlink(missing_ok=True)
            raise VerificationError(
                f"SHA256 mismatch for {url}:\n  expected {expected_sha256}\n  got      {digest}"
            )
        part.replace(destination)
        return destination

    raise DownloadError(f"download failed after {retries} attempts: {url}: {last_error}")


def _stream_to_part(
    url: str,
    part: Path,
    expected_size: int | None,
    timeout: float,
    stream: TextIO,
    progress: bool,
) -> tuple[str, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    started = time.monotonic()
    last_report = started

    with urllib.request.urlopen(request, timeout=timeout) as response:
        total = _content_length(response, expected_size)
        with part.open("wb") as handle:
            while chunk := response.read(CHUNK_BYTES):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                now = time.monotonic()
                if progress and now - last_report >= PROGRESS_INTERVAL_S:
                    _progress(size, total, started, stream)
                    last_report = now
    if progress:
        _progress(size, total, started, stream)
    return digest.hexdigest(), size


def _content_length(response: BinaryIO, fallback: int | None) -> int | None:
    header = getattr(response, "headers", None)
    if header is not None:
        raw = header.get("Content-Length")
        if raw is not None and raw.isdigit():
            return int(raw)
    return fallback


def _progress(size: int, total: int | None, started: float, stream: TextIO) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    rate = size / elapsed / (1024 * 1024)
    if total:
        text = (
            f"  {size / 1024 / 1024:7.1f}/{total / 1024 / 1024:.1f} MiB "
            f"({100 * size / total:5.1f}%) {rate:5.1f} MiB/s"
        )
    else:
        text = f"  {size / 1024 / 1024:7.1f} MiB {rate:5.1f} MiB/s"
    _report(text, stream, end="\r")


def fetch_calibration_image(
    entry: CalibEntry,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    stream: TextIO = sys.stderr,
) -> Path:
    """Download one calibration image through the mirror fallback, verifying its SHA256.

    Args:
        entry: Manifest entry with provider path and pinned hash.
        cache_dir: Cache root override.
        force: Re-download even on a warm cache.
        stream: Progress stream.

    Returns:
        The verified cache path.

    Raises:
        DownloadError: Every mirror failed.
        VerificationError: A mirror served bytes that do not match the pinned hash.
    """
    directory = paths.ensure_dir(paths.calib_dir(cache_dir))
    destination = directory / entry.cache_path
    if destination.exists() and not force:
        if sha256_file(destination) == entry.sha256:
            return destination
        _report(f"cached {entry.lila_path} is corrupt; re-downloading", stream)

    failures: list[str] = []
    for mirror, url in entry.urls():
        try:
            return download_file(
                url,
                destination,
                expected_sha256=entry.sha256,
                timeout=60.0,
                retries=1,
                stream=stream,
                progress=False,
            )
        except DownloadError as exc:
            failures.append(f"{mirror}: {exc}")
        except VerificationError as exc:
            raise VerificationError(f"{entry.lila_path}: {exc}") from exc
    raise DownloadError(f"all mirrors failed for {entry.lila_path}: " + "; ".join(failures))


def _matches(path: Path, spec: ModelSpec) -> bool:
    if not path.exists() or path.stat().st_size != spec.size_bytes:
        return False
    return sha256_file(path) == spec.sha256


def _report(text: str, stream: TextIO, end: str = "\n") -> None:
    print(text, file=stream, end=end, flush=True)
