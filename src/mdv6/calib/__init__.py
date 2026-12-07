"""Committed calibration manifest: 200 open-licensed LILA images, no image bytes.

The manifest is the reproducibility anchor for layer 2: each entry names the provider
path, its SHA256, the provider and the licence. Users fetch individual blobs from the
public mirrors; no archive, no folder listing, no images in git.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mdv6.errors import VerificationError

MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
FORMAT = "mdv6-calib/1"

# Mirror order is part of the reliability contract (production plan §6). Paths are
# relative to each base: WCS archive members are `animals/NNNN/NNNN.jpg` and
# `humans/NNNN/NNNN.jpg`.
MIRRORS: tuple[tuple[str, str], ...] = (
    ("azure", "https://lilawildlife.blob.core.windows.net/lila-wildlife/wcs-unzipped"),
    ("gcp", "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped"),
    (
        "aws",
        "https://data.source.coop/agentmorris/lila-wildlife/wcs-unzipped",
    ),
)


@dataclass(frozen=True, slots=True)
class CalibEntry:
    """One calibration image, identified by provider path and hash."""

    lila_path: str
    sha256: str
    provider: str
    licence: str

    def urls(self) -> list[tuple[str, str]]:
        """Candidate full URLs in mirror order, paired with their mirror name."""
        return [(name, f"{base}/{self.lila_path}") for name, base in MIRRORS]

    @property
    def cache_path(self) -> Path:
        """Relative path inside the calibration cache."""
        return Path(self.lila_path)


def load_manifest(path: Path | None = None) -> list[CalibEntry]:
    """Load and validate the calibrated manifest.

    Raises:
        FileNotFoundError: The manifest is missing.
        VerificationError: The manifest is malformed.
    """
    manifest_path = path or MANIFEST_PATH
    with manifest_path.open("rb") as handle:
        payload: dict[str, Any] = json.load(handle)
    if payload.get("format") != FORMAT:
        raise VerificationError(
            f"{manifest_path}: unsupported manifest format {payload.get('format')!r}"
        )
    entries: list[CalibEntry] = []
    for index, item in enumerate(payload.get("images", [])):
        try:
            entry = CalibEntry(
                lila_path=item["lila_path"],
                sha256=item["sha256"],
                provider=item["provider"],
                licence=item["licence"],
            )
        except (KeyError, TypeError) as exc:
            raise VerificationError(f"{manifest_path}: entry {index} is malformed: {exc}") from exc
        if len(entry.sha256) != 64:
            raise VerificationError(f"{manifest_path}: entry {index} has a bad SHA256")
        if entry.lila_path.startswith("/") or ".." in Path(entry.lila_path).parts:
            raise VerificationError(f"{manifest_path}: entry {index} has an unsafe path")
        entries.append(entry)
    if not entries:
        raise VerificationError(f"{manifest_path}: no images listed")
    return entries


def manifest_summary(path: Path | None = None) -> dict[str, Any]:
    """Metadata block for scales artifacts and sidecars."""
    manifest_path = path or MANIFEST_PATH
    with manifest_path.open("rb") as handle:
        payload: dict[str, Any] = json.load(handle)
    dataset: dict[str, Any] = payload.get("dataset", {})
    return dataset
