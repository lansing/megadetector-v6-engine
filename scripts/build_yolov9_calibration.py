#!/usr/bin/env python3
"""Build the seeded 256-image INT8 calibration set from the frozen train split.

Plan (docs/private/yolov9-int8.md): train only, no augmentation, stratified
by source / class presence / empty / day-night / object size, letterbox
preprocessing is applied by the calibration reader (not here). Day/night has
no metadata in the old tree, so it is proxied by mean image luminance
(< 50/255 => night, typical of IR camera-trap frames). Object size uses the
smallest GT box area relative to the frame (< 2% => small).

Allocation is proportional to stratum size with largest-remainder rounding
to exactly ``--n`` images; each non-empty stratum keeps at least one image
when its population allows. Selection within a stratum is a seed-42 shuffle
of sorted stems. Writes ``calib256.txt`` (one absolute path per line) and
``calib256.json`` (selection + strata + policy) under --out.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SMALL_AREA_FRACTION = 0.02
NIGHT_LUMINANCE = 50.0


def _stratum(row: dict, label_path: Path, image_path: Path) -> tuple:
    """(source, empty, night, size, class_signature) for one manifest row."""
    classes: list[int] = []
    areas: list[float] = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if parts:
            classes.append(int(parts[0]))
            areas.append(float(parts[3]) * float(parts[4]))
    with Image.open(image_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    night = bool(gray.mean() < NIGHT_LUMINANCE)
    if not classes:
        return (row["source"], True, night, "empty", "empty")
    size = "small" if min(areas) < SMALL_AREA_FRACTION else "large"
    signature = "".join(str(c) for c in sorted(set(classes)))
    return (row["source"], False, night, size, signature)


def main() -> int:
    """Select the stratified 256-image train calibration set."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/yolov9-int8/splits/manifest.jsonl")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/yolov9-int8/calib"))
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise SystemExit("no train rows in manifest")

    strata: dict[tuple, list[dict]] = defaultdict(list)
    for row in train:
        strata[_stratum(row, row["label_path"], row["image_path"])].append(row)
    for members in strata.values():
        members.sort(key=lambda r: r["stem"])

    # Proportional allocation, largest remainder, >=1 per stratum.
    total = len(train)
    raw = {key: len(m) / total * args.n for key, m in strata.items()}
    alloc = {key: max(1, int(v)) for key, v in raw.items()}
    remainder = sorted(strata, key=lambda k: (-(raw[k] - int(raw[k])), k))
    while sum(alloc.values()) > args.n:
        for key in reversed(remainder):
            if alloc[key] > 1 and sum(alloc.values()) <= args.n:
                break
            if alloc[key] > 1:
                alloc[key] -= 1
        else:
            break
    while sum(alloc.values()) < args.n:
        for key in remainder:
            if alloc[key] < len(strata[key]):
                alloc[key] += 1
            if sum(alloc.values()) >= args.n:
                break

    rng = random.Random(args.seed)
    chosen: list[dict] = []
    for key in sorted(strata):
        members = list(strata[key])
        rng.shuffle(members)
        chosen.extend(members[: alloc[key]])
    chosen.sort(key=lambda r: r["stem"])
    if len(chosen) != args.n:
        raise SystemExit(f"selection has {len(chosen)} images, expected {args.n}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"calib{args.n}.txt").write_text("".join(r["image_path"] + "\n" for r in chosen))
    report = {
        "n": args.n,
        "seed": args.seed,
        "policy": "train-only; letterbox in reader (pad 114, bilinear); "
        "no augmentation; strata (source, empty, night-by-luminance<50, "
        "size=min-box-area<2%, class signature); proportional "
        "largest-remainder, >=1 per stratum; seed shuffle within stratum",
        "strata": {
            str(k): {"population": len(v), "selected": alloc[k]}
            for k, v in sorted(strata.items(), key=lambda kv: str(kv[0]))
        },
        "selected_by_source": dict(sorted(Counter(r["source"] for r in chosen).items())),
        "selected_by_stem": [r["stem"] for r in chosen],
    }
    (args.out / f"calib{args.n}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {args.out / f'calib{args.n}.txt'}: {len(chosen)} images")
    print("by source:", report["selected_by_source"])
    print(f"{len(strata)} strata")
    return 0


if __name__ == "__main__":
    sys.exit(main())
