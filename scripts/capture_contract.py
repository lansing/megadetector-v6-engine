#!/usr/bin/env python3
"""Capture a graph contract from a reference ONNX file.

One-time authoring tool: the committed contracts in ``src/mdv6/contracts/`` were
produced from the prototype's reference FP32 exports with this script. It is not part
of the pipeline — ``mdv6 export`` asserts against the contracts, it never rewrites
them.

    uv run python scripts/capture_contract.py \
        --onnx ~/reference/MDV6-apa-rtdetr-c_float32_base.onnx \
        --model-key rtdetr-c --out src/mdv6/contracts/rtdetr-c_fp32.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mdv6.export.contract import capture_file, to_json
from mdv6.fetch import sha256_file


def main() -> int:
    """Capture, annotate with provenance, and write the contract JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--model-key", required=True, choices=["rtdetr-c", "rtdetr-e"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    contract = capture_file(args.onnx)
    contract["source"] = {
        "file": args.onnx.name,
        "sha256": sha256_file(args.onnx),
        "nodes": contract["node_count"],
    }
    out = args.out or (Path("src/mdv6/contracts") / f"{args.model_key}_fp32.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_json(contract), encoding="utf-8")
    print(
        f"wrote {out}: {contract['node_count']} nodes, opset "
        f"{contract['opset'][0]['version']}, sha256 {contract['source']['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
