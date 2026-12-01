"""Detection evaluation: COCO-style AP, precision/recall and size-stratified recall.

Pure NumPy so it can run on CPU during training validation without pycocotools. The
matching rule and interpolation are explicit and unit-tested; this module is the only
source of model-selection metrics (training loss is never used for checkpoint choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Detection",
    "GroundTruth",
    "evaluate_detections",
    "iou_matrix",
    "size_bucket",
]


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    class_id: int


@dataclass(frozen=True)
class GroundTruth:
    box: tuple[float, float, float, float]
    class_id: int


@dataclass
class EvaluationResult:
    map50: float
    map50_95: float
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    per_class: dict[int, dict[str, float]] = field(default_factory=dict)
    recall_by_size: dict[str, float] = field(default_factory=dict)
    ground_truth_by_size: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "map50": round(self.map50, 6),
            "map50_95": round(self.map50_95, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "per_class": self.per_class,
            "recall_by_size": self.recall_by_size,
            "ground_truth_by_size": self.ground_truth_by_size,
        }


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def size_bucket(box: tuple[float, float, float, float]) -> str:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def _per_class_curve(
    predictions: list[Detection], ground_truth: list[GroundTruth], iou_threshold: float
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return (scores, tp_flags, n_gt, n_fp) for one class at one IoU threshold."""
    gt_boxes = np.asarray([gt.box for gt in ground_truth], dtype=np.float64).reshape(-1, 4)
    used = np.zeros(len(ground_truth), dtype=bool)
    ordered = sorted(predictions, key=lambda item: item.score, reverse=True)
    scores, flags, false_positives = [], [], 0
    for prediction in ordered:
        scores.append(prediction.score)
        if len(ground_truth) == 0:
            flags.append(0)
            false_positives += 1
            continue
        ious = iou_matrix(np.asarray([prediction.box], dtype=np.float64), gt_boxes)[0]
        best = int(np.argmax(ious)) if ious.size else -1
        if best >= 0 and ious[best] >= iou_threshold and not used[best]:
            used[best] = True
            flags.append(1)
        else:
            flags.append(0)
            false_positives += 1
    return np.asarray(scores), np.asarray(flags), int(used.sum()), false_positives


def _ap(scores: np.ndarray, flags: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or len(flags) == 0:
        return float("nan")
    tp = np.cumsum(flags)
    fp = np.cumsum(1 - flags)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    # COCO-style 101-point interpolation.
    grid = np.linspace(0.0, 1.0, 101)
    interpolated = np.zeros_like(grid)
    for index, point in enumerate(grid):
        candidates = precision[recall >= point]
        interpolated[index] = candidates.max() if candidates.size else 0.0
    return float(interpolated.mean())


def evaluate_detections(
    predictions: list[list[Detection]],
    ground_truth: list[list[GroundTruth]],
    *,
    score_threshold: float = 0.25,
    num_classes: int = 4,
    iou_thresholds: tuple[float, ...] = tuple(np.arange(0.5, 1.0, 0.05)),
) -> EvaluationResult:
    """Evaluate event-level detections. Lists must be aligned per image."""
    if len(predictions) != len(ground_truth):
        raise ValueError("predictions and ground truth must have the same image count")
    per_class: dict[int, dict[str, float]] = {}
    aps50, aps_all = [], []
    tp_total = fp_total = fn_total = 0
    size_tp = {"small": 0, "medium": 0, "large": 0}
    size_counts = {"small": 0, "medium": 0, "large": 0}
    for class_id in range(num_classes):
        gt_class: list[list[GroundTruth]] = [
            [gt for gt in image_gt if gt.class_id == class_id] for image_gt in ground_truth
        ]
        pred_class: list[list[Detection]] = [
            [
                pred
                for pred in image_pred
                if pred.class_id == class_id and pred.score >= score_threshold
            ]
            for image_pred in predictions
        ]
        n_gt = sum(len(items) for items in gt_class)
        if n_gt == 0 and not any(pred_class):
            continue
        class_tp = class_fp = 0
        for preds, gts in zip(pred_class, gt_class, strict=True):
            _scores, flags, _matched, fp = _per_class_curve(preds, gts, 0.5)
            class_tp += int(flags.sum()) if len(flags) else 0
            class_fp += fp
        class_fn = max(0, n_gt - class_tp)
        tp_total += class_tp
        fp_total += class_fp
        fn_total += class_fn

        aps = []
        for threshold in iou_thresholds:
            scores_cat: list[np.ndarray] = []
            flags_cat: list[np.ndarray] = []
            for preds, gts in zip(pred_class, gt_class, strict=True):
                scores, flags, _matched, _fp = _per_class_curve(preds, gts, float(threshold))
                if len(scores):
                    scores_cat.append(scores)
                    flags_cat.append(flags)
            if not scores_cat:
                # A class with ground truth but no predictions scores AP=0 at this
                # IoU; omitting it would inflate mAP by averaging only predicted
                # classes.
                aps.append(0.0)
                continue
            scores = np.concatenate(scores_cat)
            flags = np.concatenate(flags_cat)
            order = np.argsort(scores)[::-1]
            aps.append(_ap(scores[order], flags[order], n_gt))
        if not aps:
            aps = [0.0] * len(iou_thresholds)
        ap50 = float(aps[0])  # iou_thresholds starts at 0.5
        aps_all.extend(aps)
        aps50.append(ap50)
        per_class[class_id] = {
            "ap50": round(ap50, 6),
            "ap": round(float(np.mean(aps)), 6),
            "n_gt": n_gt,
            "tp": class_tp,
            "fp": class_fp,
            "fn": class_fn,
        }

        # Size-stratified recall at IoU .5, restricted to predictions above the
        # operating threshold. GT boxes are stratified; each GT may match once.
        for bucket in ("small", "medium", "large"):
            bucket_total = sum(
                1 for items in gt_class for gt in items if size_bucket(gt.box) == bucket
            )
            size_counts[bucket] += bucket_total
            if bucket_total == 0:
                continue
            matched = 0
            for preds, gts in zip(pred_class, gt_class, strict=True):
                index = [i for i, gt in enumerate(gts) if size_bucket(gt.box) == bucket]
                if not index:
                    continue
                if not preds:
                    continue
                ious = iou_matrix(
                    np.asarray([pred.box for pred in preds], dtype=np.float64),
                    np.asarray([gts[i].box for i in index], dtype=np.float64),
                )
                used: set[int] = set()
                for row in np.argsort([pred.score for pred in preds])[::-1]:
                    for col in np.argsort(ious[row])[::-1]:
                        if ious[row, col] >= 0.5 and int(col) not in used:
                            used.add(int(col))
                            break
                matched += len(used)
            size_tp[bucket] += matched
    map50 = float(np.mean(aps50)) if aps50 else 0.0
    map50_95 = float(np.mean(aps_all)) if aps_all else 0.0
    precision = tp_total / max(1, tp_total + fp_total)
    recall = tp_total / max(1, tp_total + fn_total)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    recall_by_size = {
        bucket: round(size_tp[bucket] / max(1, size_counts[bucket]), 6)
        for bucket in ("small", "medium", "large")
    }
    return EvaluationResult(
        map50=map50,
        map50_95=map50_95,
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=tp_total,
        false_positives=fp_total,
        false_negatives=fn_total,
        per_class=per_class,
        recall_by_size=recall_by_size,
        ground_truth_by_size=size_counts,
    )
