"""Native-v9 decode / NMS / letterbox tests for the INT8 qualification harness."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from yolov9_native import (
    class_aware_nms,
    decode_native,
    letterbox,
    unletterbox,
)


def make_raw(rows: list[list[float]]) -> np.ndarray:
    """rows of [cx, cy, w, h, c0, c1, c2] -> [1, 7, N]."""
    return np.array(rows, dtype=np.float32).T[None, ...]


def test_decode_best_class_no_objectness():
    out = decode_native(make_raw([[100, 100, 40, 20, 0.2, 0.9, 0.3]]))
    assert out["cls"].tolist() == [1]
    assert out["scores"].tolist() == pytest.approx([0.9])
    np.testing.assert_allclose(out["boxes"], [[80, 90, 120, 110]])


def test_decode_conf_filter_and_empty():
    out = decode_native(make_raw([[10, 10, 4, 4, 0.0005, 0.0, 0.0]]))
    assert len(out["boxes"]) == 0
    out = decode_native(np.zeros((1, 7, 0), dtype=np.float32))
    assert len(out["boxes"]) == 0


def test_nms_same_class_suppresses_different_class_kept():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    classes = np.array([0, 0, 1])
    kept = class_aware_nms(boxes, scores, classes, iou_threshold=0.45)
    assert kept.tolist() == [0, 2]


def test_nms_deterministic_ties_by_index():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    kept = class_aware_nms(boxes, np.array([0.5, 0.5]), np.array([0, 0]), 0.45)
    assert kept.tolist() == [0]


def test_decode_caps_after_nms():
    rows = [[10 + i * 20, 10, 10, 10, 0.9 - i * 0.001, 0.0, 0.0] for i in range(400)]
    out = decode_native(make_raw(rows), max_det=300)
    assert len(out["boxes"]) == 300
    assert out["scores"][0] >= out["scores"][-1]


def test_letterbox_roundtrip(tmp_path: Path):
    path = tmp_path / "frame.jpg"
    Image.fromarray(np.full((100, 200, 3), 128, dtype=np.uint8)).save(path)  # h=100, w=200
    pixels, gain, pad_left, pad_top = letterbox(path, 640)
    assert pixels.shape == (1, 3, 640, 640)
    assert gain == pytest.approx(3.2)
    assert (pad_left, pad_top) == (0, 160)
    boxes = unletterbox(
        np.array([[0, 160, 640, 480]], dtype=np.float32), 200, 100, gain, pad_left, pad_top
    )
    np.testing.assert_allclose(boxes, [[0, 0, 200, 100]])
    # Pad pixels are 114/255; content is 128/255.
    assert pixels[0, 0, 0, 0] == pytest.approx(114 / 255)
    assert pixels[0, 0, 320, 320] == pytest.approx(128 / 255)


def test_decode_rejects_wrong_shape():
    with pytest.raises(SystemExit):
        decode_native(np.zeros((1, 300, 6), dtype=np.float32))
