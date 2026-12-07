#!/usr/bin/env python3
"""Author the calibration manifest (one-time, build-time tool).

Downloads the WCS class-level annotation JSON (the only bulk fetch, 2.7 MB), lists the
blob folders that actually exist on the public mirror, takes a deterministic stratified
sample of those provider paths, fetches exactly those images, hashes them, and writes
``src/mdv6/calib/manifest.json``. Image bytes land in the normal calibration cache;
nothing is committed except paths and hashes.

Selection (fixed, and recorded in the manifest):

* 100 animal — 50 night frames, 60 small images, 50 large images;
* 40 empty — 10 night frames, 30 day frames.

The shipped set grew from 100 to 200 when the first engine accuracy run failed the
production gate: 100 frames set several `max_abs` ranges from single outliers, and the
engine lost 0.028 AP50 against the reference. Doubling the sample made the ranges stable
and the engine passed; the 100-image manifest and its scales are superseded, not
silently tolerated.

Why not the plan's 70/10/5/15: LILA WCS states that images containing humans are
excluded from the data files, and vehicle images are absent from the unzipped mirror
(all 20 sampled motorcycle paths returned 404). Only animal and empty blobs exist, so
the human and vehicle quotas were reallocated rather than fabricated. The deviation is
recorded in the manifest and the production log.

Diversity controls: one frame per sequence, at most 6 images per country, small files
preferred. WCS annotations carry no bounding boxes, so "small/large animal" uses image
area as the available proxy; that limitation is recorded rather than papered over.

    uv run python scripts/make_calib_manifest.py
    uv run python scripts/make_calib_manifest.py --force   # re-download the sample
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import random
import re
import sys
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mdv6 import paths
from mdv6.calib import FORMAT, MIRRORS
from mdv6.fetch import sha256_file

ANNOTATION_URL = "https://storage.googleapis.com/public-datasets-lila/wcs/wcs_camera_traps.json.zip"
LIST_URL = (
    "https://lilawildlife.blob.core.windows.net/lila-wildlife"
    "?restype=container&comp=list&prefix=wcs-unzipped/animals/{folder:04d}/"
)
SEED = 20261207
MAX_PER_COUNTRY = 6
USER_AGENT = "mdv6-calib-authoring/0.1"
DEFAULT_FOLDERS = (0, 39)
DATASET = {
    "name": "WCS Camera Traps",
    "provider": "LILA / Wildlife Conservation Society",
    "url": "https://lila.science/datasets/wcscameratraps",
    "licence": "CDLA-Permissive-1.0",
    "annotation_snapshot": "wcs_camera_traps.json.zip",
    "mirror": "wcs-unzipped (Azure, CDF/Public, per-file)",
    "selection": (
        "100 animal (50 night, 60 small, 50 large) / 40 empty (10 night, 30 day); "
        "deterministic seed 20261207; one frame per sequence, max 6 per country, "
        "small files preferred; only blobs confirmed present on the public mirror"
    ),
    "size_rationale": (
        "200 frames, not 100: a 100-frame sample made max_abs ranges outlier-sensitive "
        "and the int8 engine scored 0.787 AP50 against a 0.8149 reference; 200 frames "
        "scored 0.8203 and passed the gate"
    ),
    "deviation": (
        "The planned 10 human and 5 vehicle frames cannot be sourced under the "
        "no-bulk-download model: LILA WCS excludes images containing humans from the data "
        "files, and vehicle images are absent from the unzipped mirror (20/20 sampled "
        "motorcycle paths returned 404). The frames were reallocated to animal (+10) and "
        "empty (+5). Human/vehicle detection heads are outside the quantized region, so the "
        "effect is on shared backbone ranges only."
    ),
}


@dataclass(frozen=True)
class Candidate:
    """One image considered for the sample."""

    path: str
    country: str
    sequence: str
    area: int
    hour: int

    @property
    def night(self) -> bool:
        """Night-ish frame by timestamp hour (camera-local clock)."""
        return self.hour < 6 or self.hour >= 18


def stream_download(url: str, destination: Path, timeout: float = 120.0) -> Path:
    """Download ``url`` to ``destination`` atomically, without a pinned hash."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout) as response,
            part.open("wb") as handle,
        ):
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)
    return destination


def fetch_annotations(cache_dir: Path) -> Path:
    """Download and unzip the annotation JSON, returning the JSON path."""
    annotation_dir = paths.ensure_dir(cache_dir / "annotations")
    target = annotation_dir / "wcs_camera_traps.json"
    if target.exists():
        return target
    archive = annotation_dir / "wcs_camera_traps.json.zip"
    if not archive.exists():
        stream_download(ANNOTATION_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(".json")]
        if len(names) != 1:
            raise SystemExit(f"unexpected annotation archive contents: {bundle.namelist()}")
        bundle.extract(names[0], annotation_dir)
        target = annotation_dir / names[0]
    return target


def list_blobs(folder: int) -> list[str]:
    """List the blob names that exist in one `animals/NNNN/` folder."""
    marker: str | None = None
    names: list[str] = []
    while True:
        url = LIST_URL.format(folder=folder) + (f"&marker={marker}" if marker else "")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8", "replace")
        names.extend(
            name[len("wcs-unzipped/") :] for name in re.findall(r"<Name>([^<]+)</Name>", body)
        )
        next_marker = re.search(r"<NextMarker>([^<]+)</NextMarker>", body)
        if not next_marker:
            break
        marker = next_marker.group(1)
    return names


def existing_paths(folders: Iterable[int]) -> set[str]:
    """Blob paths that exist in the requested folders."""
    available: set[str] = set()
    for folder in folders:
        found = list_blobs(folder)
        print(f"  folder {folder:04d}: {len(found)} blobs", flush=True)
        available.update(found)
    return available


def build_candidates(annotations: Path, available: set[str]) -> dict[str, list[Candidate]]:
    """Classify the annotated images that exist on the mirror into strata."""
    payload: dict[str, Any] = json.loads(annotations.read_text())
    categories = {item["id"]: item["name"] for item in payload["categories"]}
    images = {item["id"]: item for item in payload["images"]}
    per_image: dict[str, set[str]] = collections.defaultdict(set)
    for annotation in payload["annotations"]:
        per_image[annotation["image_id"]].add(categories[annotation["category_id"]])

    strata: dict[str, list[Candidate]] = {"animal": [], "empty": []}
    for image_id, image in images.items():
        path = image["file_name"]
        if path not in available or Path(path).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        names = per_image.get(image_id)
        if not names:
            continue
        if names == {"empty"}:
            stratum = "empty"
        elif "human" in names or "motorcycle" in names:
            continue  # not distributed by the WCS data files
        else:
            stratum = "animal"
        raw_stamp = image.get("datetime")
        try:
            stamp = dt.datetime.strptime(str(raw_stamp), "%Y-%m-%d %H:%M:%S.%f")
        except (TypeError, ValueError):
            stamp = dt.datetime(2000, 1, 1, 12)
        raw_sequence = image.get("seq_id")
        sequence = str(raw_sequence) if raw_sequence not in (None, "", "unknown") else str(image_id)
        strata[stratum].append(
            Candidate(
                path=path,
                country=str(image.get("country_code") or "unknown"),
                sequence=sequence,
                area=int(image.get("width") or 0) * int(image.get("height") or 0),
                hour=stamp.hour,
            )
        )
    return strata


def take(
    pool: Iterable[Candidate],
    wanted: int,
    *,
    seen_sequences: set[str],
    country_counts: collections.Counter[str],
    rng: random.Random,
    largest: bool = False,
) -> list[Candidate]:
    """Pick ``wanted`` candidates preferring small (or large) files and country spread."""
    items = list(pool)
    rng.shuffle(items)  # deterministic tie-breaker; the area sort dominates
    items.sort(key=lambda item: (item.area, item.path), reverse=largest)
    picked: list[Candidate] = []
    for relax_country in (False, True):
        for item in items:
            if len(picked) >= wanted:
                return picked
            if any(item.path == other.path for other in picked):
                continue
            if item.sequence in seen_sequences:
                continue
            if not relax_country and country_counts[item.country] >= MAX_PER_COUNTRY:
                continue
            seen_sequences.add(item.sequence)
            country_counts[item.country] += 1
            picked.append(item)
    return picked


def select(
    strata: dict[str, list[Candidate]],
    multiplier: int = 1,
    excluded: set[str] | None = None,
) -> list[tuple[str, Candidate]]:
    """Return the deterministic sample with its stratum labels.

    ``multiplier`` scales every quota; the shipped manifest uses 1 (100 images).
    Larger sets are an authoring experiment, not the committed default.
    """
    rng = random.Random(SEED)
    chosen: list[tuple[str, Candidate]] = []
    seen_sequences: set[str] = set()
    country_counts: collections.Counter[str] = collections.Counter()

    def add(stratum: str, pool: Iterable[Candidate], wanted: int, largest: bool = False) -> None:
        picked = take(
            pool,
            wanted,
            seen_sequences=seen_sequences,
            country_counts=country_counts,
            rng=rng,
            largest=largest,
        )
        if len(picked) < wanted:
            raise SystemExit(f"stratum {stratum}: only {len(picked)} of {wanted} candidates")
        chosen.extend((stratum, item) for item in picked)

    excluded = excluded or set()

    def usable(items: Iterable[Candidate]) -> Iterable[Candidate]:
        return (item for item in items if item.path not in excluded)

    animals = strata["animal"]
    add("animal-night", usable(item for item in animals if item.night), 25 * multiplier)
    add("animal-small", usable(item for item in animals if not item.night), 30 * multiplier)
    add(
        "animal-large",
        usable(item for item in animals if not item.night),
        25 * multiplier,
        largest=True,
    )

    empties = strata["empty"]
    add("empty-night", usable(item for item in empties if item.night), 5 * multiplier)
    add("empty-day", usable(item for item in empties if not item.night), 15 * multiplier)

    if len({item.path for _, item in chosen}) != len(chosen):
        raise SystemExit("selection produced duplicate paths")
    return chosen


def fetch_image(path: str, cache_dir: Path, force: bool) -> tuple[Path, str]:
    """Fetch one image through the mirror order and return ``(path, sha256)``."""
    destination = paths.calib_dir(cache_dir) / path
    if destination.exists() and not force:
        return destination, sha256_file(destination)
    failures: list[str] = []
    for mirror, base in MIRRORS:
        try:
            stream_download(f"{base}/{path}", destination)
        except Exception as exc:
            failures.append(f"{mirror}: {type(exc).__name__}: {exc}")
            continue
        return destination, sha256_file(destination)
    raise SystemExit(f"all mirrors failed for {path}: {'; '.join(failures)}")


def main() -> int:
    """Author the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("src/mdv6/calib/manifest.json"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--folders",
        default=f"{DEFAULT_FOLDERS[0]}-{DEFAULT_FOLDERS[1]}",
        help="inclusive folder range to list, e.g. 0-39",
    )
    parser.add_argument(
        "--multiplier",
        type=int,
        default=2,
        help="scale every stratum quota; 2 = the shipped 200-image set, 1 = the superseded 100",
    )
    parser.add_argument("--force", action="store_true", help="re-download images")
    args = parser.parse_args()

    start, _, end = args.folders.partition("-")
    folders = range(int(start), int(end or start) + 1)

    cache_dir = args.cache_dir or paths.cache_root()
    annotation = fetch_annotations(cache_dir)
    print("listing blobs on the mirror...", flush=True)
    available = existing_paths(folders)
    print(f"existing blobs in range: {len(available)}", flush=True)
    strata = build_candidates(annotation, available)
    print(
        "candidates:",
        {name: len(items) for name, items in strata.items()},
        flush=True,
    )
    excluded: set[str] = set()
    for attempt in range(1, 4):
        chosen = select(strata, multiplier=args.multiplier, excluded=excluded)
        print(
            f"attempt {attempt}: selected {dict(collections.Counter(s for s, _ in chosen))}",
            flush=True,
        )
        entries = []
        total_bytes = 0
        unreadable = False
        for index, (stratum, candidate) in enumerate(chosen, start=1):
            cached, sha = fetch_image(candidate.path, cache_dir, args.force)
            try:
                with Image.open(cached) as image:
                    image.verify()
            except Exception as exc:
                print(
                    f"skipping unreadable blob {candidate.path} ({type(exc).__name__}); "
                    "reselection will substitute it",
                    flush=True,
                )
                cached.unlink(missing_ok=True)
                excluded.add(candidate.path)
                unreadable = True
                break
            size = cached.stat().st_size
            total_bytes += size
            entries.append(
                {
                    "lila_path": candidate.path,
                    "sha256": sha,
                    "provider": "LILA WCS Camera Traps",
                    "licence": "CDLA-Permissive-1.0",
                    "stratum": stratum,
                }
            )
            print(
                f"[{index:3d}/{len(chosen)}] {stratum:<13} {candidate.path} {size // 1024} KiB",
                flush=True,
            )
        if not unreadable:
            manifest = {"format": FORMAT, "dataset": DATASET, "images": entries}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            print(f"wrote {args.out}: {len(entries)} images, {total_bytes / 1024 / 1024:.1f} MiB")
            return 0
    raise SystemExit("could not assemble a readable sample after three reselections")


if __name__ == "__main__":
    sys.exit(main())
