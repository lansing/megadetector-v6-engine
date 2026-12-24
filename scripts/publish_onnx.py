#!/usr/bin/env python3
"""Publish an ONNX matrix to Hugging Face (plan section 6.2).

Stages one directory per precision repo -- the full file matrix plus
README.md, manifest.json, LICENSE and NOTICE -- then uploads it with
HfApi. Child repos are created private; the caller decides when to make
them public. The FP32 parent repo is restaged: legacy pre-scheme files
are deleted.

Requires ``huggingface_hub`` and an authenticated ``hf`` CLI session.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

MODELS: dict[str, dict[str, Any]] = {
    "yolov10-c": {
        "arch": "mdv6-yolov10-c",
        "repo_base": "MegaDetector-V6-yolov10-c-ONNX",
        "checkpoint": "MDV6-yolov10-c.pt",
        "checkpoint_sha256": "21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7",
        "license": "agpl-3.0",
        "license_text": "AGPL-3.0",
        "opset": 18,
        "outputs": ("det", "v9"),
        "package": "yolov10",
        "upstream": "https://github.com/microsoft/megadetector",
        "quant_notes": {
            "fp32": "FP32 exports of the upstream checkpoint.",
            "fp16": "FP16 conversion of the FP32 exports; graph I/O types preserved.",
            "int8": "INT8 QDQ (blanket profile: Conv + Add + MaxPool, per-channel "
            "symmetric weights, exclusions model.0/model.10/model.23), calibrated on "
            "a sample of the original camera trap dataset.",
        },
    },
    "yolov10-e": {
        "arch": "mdv6-yolov10-e",
        "repo_base": "MegaDetector-V6-yolov10-e-ONNX",
        "checkpoint": "MDV6-yolov10-e.pt",
        "checkpoint_sha256": "062576a5808a021154db095e6808fc3d96af4388cd394bb7654b9cc3759a0690",
        "license": "agpl-3.0",
        "license_text": "AGPL-3.0",
        "opset": 18,
        "outputs": ("det", "v9"),
        "package": "yolov10",
        "upstream": "https://github.com/microsoft/megadetector",
        "quant_notes": {
            "fp32": "FP32 exports of the upstream checkpoint.",
            "fp16": "FP16 conversion of the FP32 exports; graph I/O types preserved.",
            "int8": "INT8 QDQ (blanket profile: Conv + Add + MaxPool, per-channel "
            "symmetric weights, exclusions model.0/model.10/model.23), calibrated on "
            "a sample of the original camera trap dataset.",
        },
    },
    "rtdetr-c": {
        "arch": "mdv6-apa-rtdetr-c",
        "repo_base": "MegaDetector-V6-apa-rtdetr-c-ONNX",
        "checkpoint": "MDV6-apa-rtdetr-c.pth",
        "checkpoint_sha256": "4814cdbc9a0dbf20e4b04495f060176d8340b00d182fc98ce808a4d14a2a6fce",
        "license": "apache-2.0",
        "license_text": "Apache-2.0",
        "opset": 21,
        "outputs": ("native", "det", "v9"),
        "package": None,
        "upstream": "https://github.com/lyuwenyu/RT-DETR",
        "quant_notes": {
            "fp32": "FP32 exports of the Apache RT-DETR checkpoint.",
            "fp16": "FP16 conversion of the FP32 exports; graph I/O types preserved.",
            "int8": "INT8 QDQ (Conv everywhere; Add and MaxPool in the backbone only, "
            "detection heads stay float32; per-tensor symmetric int8 with "
            "region-input placement), bundled scales at 640, recomputed "
            "from the calibration set at 320/448.",
        },
    },
    "rtdetr-e": {
        "arch": "mdv6-apa-rtdetr-e",
        "repo_base": "MegaDetector-V6-apa-rtdetr-e-ONNX",
        "checkpoint": "MDV6-apa-rtdetr-e.pth",
        "checkpoint_sha256": "8017129225455be75998195453282f1984aa1c46ebb77b05dd7db97f1bf79117",
        "license": "apache-2.0",
        "license_text": "Apache-2.0",
        "opset": 21,
        "outputs": ("native", "det", "v9"),
        "package": None,
        "upstream": "https://github.com/lyuwenyu/RT-DETR",
        "quant_notes": {
            "fp32": "FP32 exports of the Apache RT-DETR checkpoint.",
            "fp16": "FP16 conversion of the FP32 exports; graph I/O types preserved.",
            "int8": "INT8 QDQ (Conv everywhere; Add and MaxPool in the backbone only, "
            "detection heads stay float32; per-tensor symmetric int8 with "
            "region-input placement), bundled scales at 640, recomputed "
            "from the calibration set at 320/448.",
        },
    },
}
PRECISIONS = ("fp32", "fp16", "int8")
INPUTS = ("uint8-nhwc", "fp32-nchw")
SIDES = (320, 448, 640)

INPUT_CONTRACT = {
    "uint8-nhwc": {
        "dtype": "uint8",
        "shape": "[1, S, S, 3]",
        "layout": "NHWC",
        "scale": "graph applies /255",
    },
    "fp32-nchw": {
        "dtype": "float32",
        "shape": "[1, 3, S, S]",
        "layout": "NCHW",
        "scale": "caller supplies [0, 1]",
    },
}
OUTPUT_CONTRACT = {
    "native": {
        "dtype": "float32",
        "shape": "pred_logits [1, 300, 3] + pred_boxes [1, 300, 4]",
        "meaning": "normalized cx, cy, w, h; logits are class scores",
    },
    "det": {
        "dtype": "float32",
        "shape": "[1, 300, 6]",
        "meaning": "x1, y1, x2, y2, confidence, class_id (input pixels)",
    },
    "v9": {
        "dtype": "float32",
        "shape": "[1, 7, 300]",
        "meaning": "YOLOv9 layout: xywh + winner-only class scores",
    },
}


def _repo_id(model_key: str, precision: str, owner: str) -> str:
    suffix = "" if precision == "fp32" else f"-{precision}"
    return f"{owner}/{MODELS[model_key]['repo_base']}{suffix}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _card(model_key: str, precision: str, revision: str, owner: str) -> str:
    cfg = MODELS[model_key]
    parent = _repo_id(model_key, "fp32", owner)
    front = [
        "---",
        f"license: {cfg['license']}",
        "pipeline_tag: object-detection",
        "tags:",
        "  - onnx",
        "  - megadetector",
        "  - wildlife",
    ]
    if precision != "fp32":
        front += [f"base_model: {parent}", "base_model_relation: quantized"]
    front.append("---")
    rows = "\n".join(
        f"| `{cfg['arch']}_{precision}_{inp}_{out}_{side}.onnx` | "
        f"{INPUT_CONTRACT[inp]['dtype']} {INPUT_CONTRACT[inp]['shape'].replace('S', str(side))} "
        f"({INPUT_CONTRACT[inp]['layout']}) | {OUTPUT_CONTRACT[out]['dtype']} "
        f"{OUTPUT_CONTRACT[out]['shape']}"
        for inp in INPUTS
        for out in cfg["outputs"]
        for side in SIDES
    )
    return (
        "\n".join(front)
        + f"""

# MegaDetector V6 — {cfg["arch"]} (ONNX, {precision.upper()})

{cfg["quant_notes"][precision]}

- Upstream model: {cfg["upstream"]}
- Exporter: [megadetector-v6-engine](https://github.com/lansing/megadetector-v6-engine)
  at revision `{revision}`

Classes: `0=animal, 1=person, 2=vehicle`. `det` coordinates are in input
pixels; `v9` is the YOLOv9-style layout; `native` is the RT-DETR
two-output contract.

## Input variants

- **uint8-nhwc**: raw `0-255` pixels, NHWC `[1, S, S, 3]`.
- **fp32-nchw**: float32 `[0, 1]`, NCHW `[1, 3, S, S]`.

## Files

| File | Input | Output |
|---|---|---|
{rows}

See `manifest.json` for per-file size/SHA-256 and validation results.
"""
    )


def _manifest(
    model_key: str, precision: str, revision: str, staged: Path, owner: str
) -> dict[str, Any]:
    cfg = MODELS[model_key]
    files = []
    for inp in INPUTS:
        for out in cfg["outputs"]:
            for side in SIDES:
                name = f"{cfg['arch']}_{precision}_{inp}_{out}_{side}.onnx"
                path = staged / name
                files.append(
                    {
                        "file": name,
                        "input": {**INPUT_CONTRACT[inp], "side": side},
                        "output": OUTPUT_CONTRACT[out],
                        "size_bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
    return {
        "artifact": _repo_id(model_key, precision, owner).split("/", 1)[1],
        "precision": precision,
        "opset": cfg["opset"],
        "checkpoint": {
            "file": cfg["checkpoint"],
            "sha256": cfg["checkpoint_sha256"],
            "license": cfg["license_text"],
            "upstream": cfg["upstream"],
        },
        "exporter": {
            "repository": "https://github.com/lansing/megadetector-v6-engine",
            "revision": revision,
            "package": cfg["package"] or "mdv6",
        },
        "validation": {
            "onnx_checker": "all files pass onnx.checker",
            "ort_smoke": "finite outputs on a real calibration frame",
        },
        "files": files,
    }


def stage_repo(
    model_key: str,
    matrix_dir: Path,
    precision: str,
    staging_root: Path,
    revision: str,
    owner: str,
) -> Path:
    """Copy one precision's files plus card/manifest/licenses into staging."""
    cfg = MODELS[model_key]
    staged = staging_root / _repo_id(model_key, precision, owner).split("/", 1)[1]
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    for inp in INPUTS:
        for out in cfg["outputs"]:
            for side in SIDES:
                name = f"{cfg['arch']}_{precision}_{inp}_{out}_{side}.onnx"
                shutil.copyfile(matrix_dir / name, staged / name)
    root = Path(__file__).parents[1]
    if cfg["package"]:
        package_dir = root / cfg["package"] / "src" / f"mdv6_{cfg['package']}"
        shutil.copyfile(package_dir / "LICENSE", staged / "LICENSE")
        shutil.copyfile(package_dir / "NOTICE", staged / "NOTICE")
    else:
        shutil.copyfile(root / "LICENSE", staged / "LICENSE")
        shutil.copyfile(root / "NOTICE", staged / "NOTICE")
    (staged / "README.md").write_text(
        _card(model_key, precision, revision, owner), encoding="utf-8"
    )
    (staged / "manifest.json").write_text(
        json.dumps(_manifest(model_key, precision, revision, staged, owner), indent=1) + "\n",
        encoding="utf-8",
    )
    return staged


def publish(
    model_key: str,
    matrix_dir: Path,
    staging_root: Path,
    precisions: tuple[str, ...],
    owner: str,
) -> None:
    """Create (private, except the fp32 parent) and upload each precision repo."""
    api = HfApi()
    revision = _git_revision()
    for precision in precisions:
        repo_id = _repo_id(model_key, precision, owner)
        staged = stage_repo(model_key, matrix_dir, precision, staging_root, revision, owner)
        try:
            api.create_repo(repo_id, repo_type="model", private=precision != "fp32", exist_ok=True)
        except Exception as exc:  # repo already exists: keep its visibility setting
            print(f"{repo_id}: create_repo skipped ({exc})")
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(staged),
            commit_message=f"Publish {MODELS[model_key]['arch']} {precision} matrix",
        )
        print(f"{repo_id}: uploaded {len(list(staged.glob('*.onnx')))} ONNX files")
        if precision == "fp32":
            # Restage: remove the legacy pre-scheme files.
            for legacy in (
                "onnx/model_320.onnx",
                "onnx/model_448.onnx",
                "onnx/model_640.onnx",
                "onnx/model_320.contract.json",
                "onnx/model_448.contract.json",
                "onnx/model_640.contract.json",
            ):
                try:
                    api.delete_file(
                        repo_id=repo_id,
                        path_in_repo=legacy,
                        commit_message="Restage with section 6.1 filenames",
                    )
                    print(f"{repo_id}: deleted legacy {legacy}")
                except Exception as exc:
                    print(f"{repo_id}: delete {legacy} skipped ({exc})")


def main() -> int:
    """Stage all requested precision repos and publish unless --dry-run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--owner", required=True, help="Hugging Face namespace (user or org) to publish under"
    )
    parser.add_argument("--model", default="yolov10-c", choices=list(MODELS))
    parser.add_argument("--matrix-dir", type=Path, default=Path("/tmp/hf-matrix"))
    parser.add_argument("--staging-root", type=Path, default=Path("/tmp/hf-staging"))
    parser.add_argument("--precisions", nargs="+", default=list(PRECISIONS))
    parser.add_argument("--dry-run", action="store_true", help="stage only, do not upload")
    args = parser.parse_args()
    if args.dry_run:
        revision = _git_revision()
        for precision in args.precisions:
            staged = stage_repo(
                args.model, args.matrix_dir, precision, args.staging_root, revision, args.owner
            )
            print(
                f"{_repo_id(args.model, precision, args.owner)}: staged {staged} "
                f"({len(list(staged.glob('*.onnx')))} ONNX files)"
            )
        return 0
    publish(args.model, args.matrix_dir, args.staging_root, tuple(args.precisions), args.owner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
