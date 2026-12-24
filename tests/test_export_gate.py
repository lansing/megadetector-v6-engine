"""The real export gate: rewrite -> ONNX -> committed contract, and numeric parity.

These tests need the ``torch`` extra and a cached checkpoint, so they are skipped in
the CPU CI job (which installs neither). Locally they are the stage-2 acceptance gate:
if the model rewrite drifts from upstream naming, this is where it fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mdv6 import paths
from mdv6.export.contract import assert_contract, contract_path
from mdv6.export.torch2onnx import export_onnx
from mdv6.models.rtdetr import build_deployed_model
from mdv6.registry import get_spec

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

EXPECTED_NODES = {"rtdetr-c": 772, "rtdetr-e": 1655}


def checkpoint_for(model_key: str) -> Path:
    spec = get_spec(model_key)
    checkpoint = paths.checkpoints_dir() / spec.filename
    if not checkpoint.exists():
        pytest.skip(f"checkpoint not cached: {checkpoint}")
    return checkpoint


@pytest.mark.acceptance
@pytest.mark.parametrize("model_key", sorted(EXPECTED_NODES))
def test_exported_graph_matches_committed_contract(model_key: str, tmp_path: Path) -> None:
    model = build_deployed_model(model_key, checkpoint_for(model_key))
    output = tmp_path / f"{model_key}_fp32_base.onnx"
    export_onnx(model, output)
    contract = assert_contract(onnx.load(str(output)), contract_path(model_key))
    assert contract["node_count"] == EXPECTED_NODES[model_key]


@pytest.mark.acceptance
def test_numeric_parity_on_a_fixed_random_input(tmp_path: Path) -> None:
    """Raw outputs must agree to 1e-4; detection-set parity is the script's job."""
    model = build_deployed_model("rtdetr-c", checkpoint_for("rtdetr-c"))
    output = tmp_path / "rtdetr-c_fp32_base.onnx"
    export_onnx(model, output)

    rng = np.random.default_rng(20261207)
    pixels = rng.random((1, 3, 640, 640), dtype=np.float32)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    logits_o, boxes_o = session.run(None, {input_name: pixels})

    with torch.no_grad():
        result = model(torch.from_numpy(pixels))
    logits_t = result["pred_logits"].numpy()
    boxes_t = result["pred_boxes"].numpy()

    assert np.max(np.abs(logits_t - logits_o)) < 1e-4
    assert np.max(np.abs(boxes_t - boxes_o)) < 1e-4
