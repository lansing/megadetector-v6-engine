"""Post-processing and detection matching used by the parity check."""

from __future__ import annotations

import numpy as np
import pytest

from mdv6.parity import (
    Detection,
    iou,
    match_detections,
    postprocess,
    sigmoid,
)


def logits_with(scores: list[tuple[int, int, float]], num_queries: int = 300) -> np.ndarray:
    """Build ``[1, num_queries, 3]`` logits with the given (query, class, score) entries."""
    logits = np.full((1, num_queries, 3), -20.0, dtype=np.float32)
    for query, class_id, value in scores:
        logits[0, query, class_id] = value
    return logits


def boxes_for(
    query: int, cxcywh: tuple[float, float, float, float], num_queries: int = 300
) -> np.ndarray:
    """Build ``[1, num_queries, 4]`` boxes with one populated row."""
    boxes = np.zeros((1, num_queries, 4), dtype=np.float32)
    boxes[0, query] = cxcywh
    return boxes


def test_sigmoid_matches_reference_values() -> None:
    values = sigmoid(np.array([0.0, 1.0, -1.0], dtype=np.float32))
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(0.7310586)
    assert values[2] == pytest.approx(0.26894143)


def test_postprocess_converts_cxcywh_to_xyxy_pixels() -> None:
    logits = logits_with([(0, 0, 10.0)])
    boxes = boxes_for(0, (0.5, 0.5, 0.25, 0.5))
    detections = postprocess(logits, boxes)
    assert len(detections) == 1
    det = detections[0]
    assert det.class_id == 0
    assert det.class_name == "animal"
    assert det.confidence == pytest.approx(sigmoid(np.array([10.0]))[0], rel=1e-6)
    # cx=320, cy=320, w=160, h=320 -> x1=240, y1=160, x2=400, y2=480
    assert det.box == pytest.approx((240.0, 160.0, 400.0, 480.0))


def test_postprocess_respects_confidence_threshold() -> None:
    logits = logits_with([(0, 0, -10.0)], num_queries=1)
    boxes = boxes_for(0, (0.5, 0.5, 0.1, 0.1), num_queries=1)
    assert postprocess(logits, boxes, confidence=0.25) == []
    assert len(postprocess(logits, boxes, num_queries=1, confidence=0.0)) == 1


def test_postprocess_is_sorted_by_confidence() -> None:
    logits = logits_with([(0, 0, 1.0), (1, 1, 5.0), (2, 2, 3.0)])
    boxes = boxes_for(0, (0.2, 0.2, 0.1, 0.1))
    detections = postprocess(logits, boxes)
    assert [det.class_id for det in detections] == [1, 2, 0]


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (10, 10, 20, 20)) == pytest.approx(0.0)
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_identical_detection_sets_match() -> None:
    det = Detection(0, 0.9, (10.0, 10.0, 20.0, 20.0))
    unmatched, matched, conf_delta, min_iou = match_detections([det], [det])
    assert (unmatched, matched) == (0, 1)
    assert conf_delta == 0.0
    assert min_iou == pytest.approx(1.0)


def test_class_mismatch_is_not_matched() -> None:
    a = Detection(0, 0.9, (10.0, 10.0, 20.0, 20.0))
    b = Detection(1, 0.9, (10.0, 10.0, 20.0, 20.0))
    unmatched, matched, _, _ = match_detections([a], [b])
    assert (unmatched, matched) == (2, 0)


def test_shifted_box_is_not_matched() -> None:
    a = Detection(0, 0.9, (10.0, 10.0, 20.0, 20.0))
    b = Detection(0, 0.9, (10.0, 10.0, 25.0, 25.0))
    unmatched, matched, _, _ = match_detections([a], [b])
    assert (unmatched, matched) == (2, 0)


def test_extra_detection_counts_as_unmatched() -> None:
    a = Detection(0, 0.9, (10.0, 10.0, 20.0, 20.0))
    b = Detection(0, 0.9, (10.0, 10.0, 20.0, 20.0))
    c = Detection(2, 0.8, (100.0, 100.0, 110.0, 110.0))
    unmatched, matched, _, _ = match_detections([a], [b, c])
    assert (unmatched, matched) == (1, 1)
