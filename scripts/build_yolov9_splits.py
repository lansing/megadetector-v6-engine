#!/usr/bin/env python3
"""Reconstruct / freeze YOLOv9-C evaluation splits from the old `_raw` tree.

Private experiment (see docs/private/yolov9-int8.md). Does not download,
copy, or mutate the old checkout at ~/Code/pytorch-wildlife-onnx.

Recovery strategy (validated against data_readme.md per-source counts):

* cct, serengeti: location_id recovered exactly (cached annotation JSON /
  filename). Split counts reproduce data_readme.md exactly.
* island_conservation: location_id recovered exactly from the upstream
  annotation JSON (downloaded once into --out, hash recorded), matched by
  file_name stem. Filename parsing was ambiguous for Dominican camera
  numbers (cam10101agosto = camara10 day 01, or camara101 day 01) and is
  not used.
* wcs: true location recovered from the cached annotation JSON by image uuid.
  Only 184 of 773 true locations appear in the original assignments: the
  original builder's location patch for annotated WCS images silently failed
  (int() on a uuid fragment), so annotated WCS fell through to an image-level
  random split. Exact original membership is therefore not recoverable and
  the original split was not location-grouped for WCS. Locations present in
  the assignments keep their split; the other 589 locations get a new
  location-grouped split with the builder's own new-location logic
  (sorted locations, random.Random(42).shuffle, 80/10/10).
* coco: no location_id exists. Original order was fiftyone iteration order,
  unrecoverable. New documented split: filenames sorted, seed-42 shuffle,
  80/10/10 (same fractions/seed as dataset_builder._split_records).

Outputs (under --out, default artifacts/yolov9-int8/splits/):
  manifest.jsonl   one row per image: stem, source, location_id, split,
                   image/label sha256, dims, n_boxes, classes, empty
  summary.json     counts vs data_readme.md targets, hashes of inputs
  {split}.txt      image paths (absolute, pointing into _raw) for eval scripts
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

OLD_ROOT = Path.home() / "Code" / "pytorch-wildlife-onnx"
RAW = OLD_ROOT / "data" / "md_ft" / "_raw"
ASSIGNMENTS = OLD_ROOT / "data" / "md_ft" / "location_assignments.json"
WCS_ANNOT = OLD_ROOT / "cache" / "wcs" / "wcs_20200403_bboxes.json"
CCT_ANNOT = OLD_ROOT / "cache" / "cct" / "caltech_bboxes_20200316.json"

# data_readme.md targets (2026-03-14 build)
README_TARGETS = {
    "train": {"images": 2900, "animal": 3058, "person": 1540, "vehicle": 947, "empty": 478},
    "val": {"images": 325, "animal": 410, "person": 212, "vehicle": 115, "empty": 53},
    "test": {"images": 405, "animal": 415, "person": 158, "vehicle": 168, "empty": 59},
}
README_PER_SOURCE = {  # (train, val, test)
    "wcs": (802, 93, 96),
    "cct": (646, 65, 139),
    "ss": (690, 62, 98),
    "ict": (409, 54, 29),
    "coco": (353, 51, 43),
}


def sha256(path: Path) -> str:
    """Hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_location_assignments(new_locs: set[str], seed: int = 42) -> dict[str, str]:
    """dataset_builder new-location logic: sorted, shuffled, 80/10/10."""
    locs = sorted(new_locs)
    random.Random(seed).shuffle(locs)
    n_train, n_val = int(len(locs) * 0.80), int(len(locs) * 0.10)
    return {
        loc: "train" if i < n_train else "val" if i < n_train + n_val else "test"
        for i, loc in enumerate(locs)
    }


def main() -> int:
    """Rebuild location-grouped train/val/test splits and manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("artifacts/yolov9-int8/splits"))
    args = parser.parse_args()

    from PIL import Image

    assignments = json.loads(ASSIGNMENTS.read_text())["assignments"]
    ict_ann = args.out / "ict_ann" / "island_conservation_camera_traps_1.02.json"
    if not ict_ann.exists():
        raise SystemExit(
            f"ICT annotation JSON missing: {ict_ann} (download the "
            "island_conservation_camera_traps_1.02.zip from LILA first)"
        )
    ict_loc = {
        Path(i["file_name"]).stem: str(i.get("location"))
        for i in json.loads(ict_ann.read_text())["images"]
    }
    wcs_loc = {i["id"]: str(i.get("location")) for i in json.loads(WCS_ANNOT.read_text())["images"]}
    cct_loc = {i["id"]: str(i.get("location")) for i in json.loads(CCT_ANNOT.read_text())["images"]}

    # First pass: resolve every image's location_id.
    resolved: list[tuple[str, Path, Path, str]] = []  # (source, image, label, location_id)
    for source, subdir in [
        ("wcs", "wcs"),
        ("cct", "cct"),
        ("ss", "serengeti"),
        ("ict", "island_conservation"),
        ("coco", "coco"),
    ]:
        for img in sorted((RAW / subdir / "images").glob("*.jpg")):
            label = RAW / subdir / "labels" / (img.stem + ".txt")
            if source == "wcs":
                uuid = img.stem.removeprefix("wcs_").rsplit("_", 1)[0]
                loc = f"wcs:{wcs_loc[uuid]}"
            elif source == "cct":
                loc = f"cct:{cct_loc[img.stem.removeprefix('cct_')]}"
            elif source == "ss":
                m = re.match(r"ss_S\d+_([A-Z]\d+)_", img.name)
                assert m, img.name
                loc = f"ss:{m.group(1)}"
            elif source == "ict":
                loc = f"ict:{ict_loc[img.stem.removeprefix('ict_')]}"
            else:
                loc = ""
            resolved.append((source, img, label, loc))

    # Split assignment: known locations keep theirs; new ones get a fresh
    # location-grouped split. COCO (no location) gets its own seeded split.
    new_locs = {loc for _, _, _, loc in resolved if loc and loc not in assignments}
    fresh = new_location_assignments(new_locs)
    print(
        f"locations: {len(assignments)} original, {len(new_locs)} new -> "
        f"{collections.Counter(fresh.values())}"
    )

    coco_sorted = sorted(img for src, img, _, loc in resolved if src == "coco")
    coco_shuffled = list(coco_sorted)
    random.Random(42).shuffle(coco_shuffled)
    n_train, n_val = int(len(coco_shuffled) * 0.80), int(len(coco_shuffled) * 0.10)
    coco_split = {
        img: "train" if i < n_train else "val" if i < n_train + n_val else "test"
        for i, img in enumerate(coco_shuffled)
    }

    rows = []
    seen_image_hashes: dict[str, str] = {}
    duplicate_groups: dict[str, list[str]] = collections.defaultdict(list)
    for source, img, label, loc in resolved:
        if source == "coco":
            split = coco_split[img]
        elif loc in assignments:
            split = assignments[loc]
        else:
            split = fresh[loc]
        with Image.open(img) as im:
            width, height = im.size
            im.verify()
        # Validate label (explicit empty file = 0 rows, not missing).
        classes: list[int] = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise SystemExit(f"malformed label line {label}:{line!r}")
            cls = int(parts[0])
            if cls not in (0, 1, 2):
                raise SystemExit(f"bad class {cls} in {label}")
            if (
                not all(0.0 <= float(v) <= 1.0 for v in parts[1:])
                or float(parts[3]) <= 0
                or float(parts[4]) <= 0
            ):
                raise SystemExit(f"out-of-range box in {label}: {line!r}")
            classes.append(cls)
        ih = sha256(img)
        if ih in seen_image_hashes:
            # Identical bytes (consecutive burst frames). Allowed only if the
            # duplicate lands in the same split as the first occurrence.
            duplicate_groups[ih].append(str(img))
        else:
            seen_image_hashes[ih] = str(img)
        rows.append(
            {
                "stem": img.stem,
                "source": source,
                "location_id": loc or None,
                "split": split,
                "image_path": str(img),
                "label_path": str(label),
                "image_sha256": ih,
                "label_sha256": sha256(label),
                "width": width,
                "height": height,
                "n_boxes": len(classes),
                "classes": sorted(set(classes)),
                "empty": len(classes) == 0,
            }
        )

    # Duplicate-content check: duplicates must share one split.
    dup_report = []
    for ih, paths in duplicate_groups.items():
        splits = {r["split"] for r in rows if r["image_sha256"] == ih}
        assert len(splits) == 1, f"duplicate content across splits: {paths} -> {splits}"
        dup_report.append(
            {"sha256": ih, "paths": [seen_image_hashes[ih], *paths], "split": splits.pop()}
        )
    print(f"duplicate image content groups: {len(dup_report)} (all within one split)")

    # Location leakage check (location sources only).
    by_loc: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        if r["location_id"]:
            by_loc[r["location_id"]].add(r["split"])
    leaked = {k: v for k, v in by_loc.items() if len(v) > 1}
    assert not leaked, f"location leakage: {leaked}"

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    for split in ("train", "val", "test"):
        (args.out / f"{split}.txt").write_text(
            "".join(r["image_path"] + "\n" for r in rows if r["split"] == split)
        )

    summary: dict = {
        "inputs": {
            "raw_root": str(RAW),
            "assignments_sha256": sha256(ASSIGNMENTS),
            "wcs_annotations_sha256": sha256(WCS_ANNOT),
            "cct_annotations_sha256": sha256(CCT_ANNOT),
            "ict_annotations_sha256": sha256(ict_ann),
            "new_location_assignments": fresh,
            "coco_split": "sorted filenames, seed 42, 80/10/10",
            "duplicate_content_groups": dup_report,
        },
        "splits": {},
    }
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        summary["splits"][split] = {
            "images": len(sub),
            "locations": len({r["location_id"] for r in sub if r["location_id"]}),
            "empty_images": sum(r["empty"] for r in sub),
            "per_source": dict(sorted(collections.Counter(r["source"] for r in sub).items())),
            "target": README_TARGETS[split],
        }
    # Box counts need label re-read (classes are distinct-only in manifest).
    box_counts: dict[str, dict[int, int]] = {
        s: collections.Counter() for s in ("train", "val", "test")
    }
    for r in rows:
        for line in Path(r["label_path"]).read_text().splitlines():
            if line.split():
                box_counts[r["split"]][int(line.split()[0])] += 1
    for split, counts in box_counts.items():
        summary["splits"][split].update(animal=counts[0], person=counts[1], vehicle=counts[2])
    summary["readme_per_source"] = {
        k: {"train": v[0], "val": v[1], "test": v[2]} for k, v in README_PER_SOURCE.items()
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    for split in ("train", "val", "test"):
        s = summary["splits"][split]
        print(
            f"{split}: {s['images']} images (target {s['target']['images']}), "
            f"animal {s['animal']}/{s['target']['animal']}, "
            f"person {s['person']}/{s['target']['person']}, "
            f"vehicle {s['vehicle']}/{s['target']['vehicle']}, "
            f"empty {s['empty_images']}/{s['target']['empty']}, "
            f"locs {s['locations']}, per-source {s['per_source']}"
        )
    print(f"manifest: {args.out / 'manifest.jsonl'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
