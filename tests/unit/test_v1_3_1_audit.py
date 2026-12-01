"""V1.3.1 audit tests: detection mAP, size strata and overlapping target assignment."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.training.metrics import (
    Detection,
    GroundTruth,
    evaluate_detections,
    iou_matrix,
    size_bucket,
)


class TestIou:
    def test_identical_and_disjoint(self):
        boxes = np.array([[0, 0, 10, 10]], dtype=np.float64)
        assert iou_matrix(boxes, boxes)[0, 0] == pytest.approx(1.0)
        assert iou_matrix(boxes, np.array([[20, 20, 30, 30]]))[0, 0] == 0.0

    def test_half_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float64)
        b = np.array([[5, 0, 15, 10]], dtype=np.float64)
        assert iou_matrix(a, b)[0, 0] == pytest.approx(1 / 3)

    def test_empty_is_safe(self):
        assert iou_matrix(np.zeros((0, 4)), np.zeros((1, 4))).shape == (0, 1)


class TestMap:
    def test_perfect_predictions(self):
        gt = [[GroundTruth((0, 0, 40, 40), 0), GroundTruth((60, 0, 100, 40), 0)]]
        preds = [[Detection((0, 0, 40, 40), 0.9, 0), Detection((60, 0, 100, 40), 0.8, 0)]]
        result = evaluate_detections(preds, gt)
        assert result.map50 == pytest.approx(1.0)
        assert result.map50_95 == pytest.approx(1.0)
        assert result.precision == 1.0 and result.recall == 1.0

    def test_extra_false_positive_reduces_precision(self):
        gt = [[GroundTruth((0, 0, 40, 40), 0)]]
        preds = [[Detection((0, 0, 40, 40), 0.9, 0), Detection((200, 200, 240, 240), 0.8, 0)]]
        result = evaluate_detections(preds, gt)
        assert result.map50 == pytest.approx(1.0)
        assert result.precision == pytest.approx(0.5)

    def test_class_mismatch_is_a_miss(self):
        gt = [[GroundTruth((0, 0, 40, 40), 0)]]
        preds = [[Detection((0, 0, 40, 40), 0.9, 2)]]
        result = evaluate_detections(preds, gt)
        assert result.true_positives == 0
        assert result.false_negatives == 1

    def test_low_score_predictions_are_ignored_at_operating_point(self):
        gt = [[GroundTruth((0, 0, 40, 40), 0)]]
        preds = [[Detection((0, 0, 40, 40), 0.05, 0)]]
        result = evaluate_detections(preds, gt, score_threshold=0.25)
        assert result.true_positives == 0

    def test_iou_075_boundary(self):
        gt = [[GroundTruth((0, 0, 100, 100), 0)]]
        # IoU ~0.68: matches at .5 but not at .75, reducing mAP50-95.
        preds = [[Detection((0, 0, 100, 80), 0.9, 0)]]
        result = evaluate_detections(preds, gt)
        assert result.map50 == pytest.approx(1.0)
        assert result.map50_95 < 1.0

    def test_class_with_gt_but_no_predictions_scores_zero(self):
        gt = [[GroundTruth((0, 0, 40, 40), 0), GroundTruth((100, 0, 140, 40), 1)]]
        preds = [[Detection((0, 0, 40, 40), 0.9, 0)]]
        result = evaluate_detections(preds, gt)
        assert result.map50 == pytest.approx(0.5)
        assert result.per_class[1]["ap50"] == 0.0

    def test_size_stratified_recall(self):
        small = (0, 0, 20, 20)
        large = (100, 100, 300, 300)
        gt = [[GroundTruth(small, 0), GroundTruth(large, 0)]]
        preds = [[Detection(small, 0.9, 0)]]
        result = evaluate_detections(preds, gt)
        assert result.recall_by_size["small"] == pytest.approx(1.0)
        assert result.recall_by_size["large"] == pytest.approx(0.0)
        assert result.ground_truth_by_size == {"small": 1, "medium": 0, "large": 1}

    def test_size_bucket_thresholds(self):
        assert size_bucket((0, 0, 10, 10)) == "small"
        assert size_bucket((0, 0, 50, 50)) == "medium"
        assert size_bucket((0, 0, 120, 120)) == "large"


@pytest.mark.training
class TestAssignment:
    def test_overlapping_objects_collide_and_smallest_wins(self):
        torch = pytest.importorskip("torch")
        from qorgau.training.assignment import assign_targets

        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 40.0, 40.0]])
        labels = torch.tensor([0, 0])
        _obj, ltrb, _cls, positive, stats = assign_targets(boxes, labels, 26, 26, 16, 4)
        assert int(positive.sum()) == 1
        assert stats["collisions"] == 1 and stats["dropped"] == 1
        # Small box (20,20,40,40) centre (30,30) in cell (1,1), ltrb in stride units.
        assert ltrb[0, 1, 1].item() == pytest.approx((24.0 - 20.0) / 16.0)
        assert ltrb[2, 1, 1].item() == pytest.approx((40.0 - 24.0) / 16.0)

    def test_non_overlapping_objects_are_all_assigned(self):
        torch = pytest.importorskip("torch")
        from qorgau.training.assignment import assign_targets

        boxes = torch.tensor([[10.0, 10.0, 40.0, 40.0], [200.0, 200.0, 240.0, 240.0]])
        labels = torch.tensor([0, 2])
        _obj, _ltrb, classes, positive, stats = assign_targets(boxes, labels, 26, 26, 16, 4)
        assert int(positive.sum()) == 2
        assert stats["collisions"] == 0
        assert classes[0, 1, 1].item() == pytest.approx(1.0)
        assert classes[2, 13, 13].item() == pytest.approx(1.0)

    def test_out_of_grid_objects_are_dropped_safely(self):
        torch = pytest.importorskip("torch")
        from qorgau.training.assignment import assign_targets

        boxes = torch.tensor([[500.0, 500.0, 540.0, 540.0]])
        labels = torch.tensor([0])
        _obj, _ltrb, _cls, positive, stats = assign_targets(boxes, labels, 26, 26, 16, 4)
        assert int(positive.sum()) == 0
        assert stats["assigned"] == 0
