"""Detection, event and scene-level uncertainty reporting."""

from __future__ import annotations

import contextlib
import io
import math
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from qorgau.training.metrics import iou_matrix
from qorgau.vision.assignment import linear_sum_assignment


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def counts(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _ignored(payload: dict) -> list[dict]:
    return [
        {**region, "category_id": category["id"]}
        for region in payload["ignored_regions"]
        for category in payload["categories"]
    ]


def _group(rows: list[dict]) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        result[row["image_id"]].append(row)
    return result


def _boxes(rows: list[dict]) -> np.ndarray:
    array = np.asarray([row["bbox"] for row in rows], dtype=np.float64).reshape(-1, 4)
    array[:, 2:] += array[:, :2]
    return array


def _error_analysis(payload: dict, predictions: list[dict], threshold: float) -> dict:
    ground_truth = _group(payload["annotations"])
    ignored = _group(payload["ignored_regions"])
    per_image = _group([row for row in predictions if row["score"] >= threshold])
    per_class = {}
    errors = []
    occlusion: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for category in payload["categories"]:
        cid = category["id"]
        tp = fp = fn = 0
        for image in payload["images"]:
            iid = image["id"]
            truth = [row for row in ground_truth[iid] if row["category_id"] == cid]
            preds = [row for row in per_image[iid] if row["category_id"] == cid]
            preds = sorted(preds, key=lambda row: -row["score"])[:100]
            overlaps = iou_matrix(_boxes(preds), _boxes(truth))
            pred_boxes = _boxes(preds)
            crowd_boxes = _boxes(ignored[iid])
            inter = np.maximum(
                0,
                np.minimum(pred_boxes[:, None, 2:], crowd_boxes[:, 2:])
                - np.maximum(pred_boxes[:, None, :2], crowd_boxes[:, :2]),
            ).prod(axis=2)
            crowd = inter / np.array([row["bbox"][2] * row["bbox"][3] for row in preds])[:, None]
            used = set()
            for index, row in enumerate(preds):
                matches = [
                    col
                    for col in np.argsort(-overlaps[index], kind="stable")
                    if overlaps[index, col] >= 0.5 and col not in used
                ]
                if matches:
                    used.add(matches[0])
                    tp += 1
                elif not np.any(crowd[index] >= 0.5):
                    fp += 1
                    errors.append({"type": "fp", **row})
            for index, row in enumerate(truth):
                bucket = occlusion[row.get("occlusion") or "unknown"]
                bucket[0] += 1
                bucket[1] += int(index in used)
                if index not in used:
                    fn += 1
                    errors.append({"type": "fn", **row})
        per_class[category["name"]] = counts(tp, fp, fn)
    return {
        "per_class": per_class,
        "errors": errors,
        "occlusion_recall": {
            key: {"support": total, "matched": matched, "recall": _ratio(matched, total)}
            for key, (total, matched) in occlusion.items()
        },
    }


def coco_ap(payload: dict, predictions: list[dict]) -> dict:
    """Use official COCO bbox evaluation, including size bins and maxDets=100."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO()
    annotations = [
        {**row, "id": index}
        for index, row in enumerate(payload["annotations"] + _ignored(payload), 1)
    ]
    truth.dataset = {**payload, "annotations": annotations}
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        result = truth.loadRes([dict(row) for row in predictions]) if predictions else COCO()
        if not predictions:
            result.dataset = {
                "images": payload["images"],
                "categories": payload["categories"],
                "annotations": [],
            }
            result.createIndex()
        evaluator = COCOeval(truth, result, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = ("ap50_95", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    return {
        name: float(value) if value >= 0 else None
        for name, value in zip(names, evaluator.stats[:6], strict=True)
    }


def _subset(
    payload: dict, predictions: list[dict], samples: list[list[dict]]
) -> tuple[dict, list[dict]]:
    by_key = {
        key: _group(rows)
        for key, rows in (
            ("annotations", payload["annotations"]),
            ("ignored_regions", payload["ignored_regions"]),
            ("predictions", predictions),
        )
    }
    result = {**payload, "images": [], "annotations": [], "ignored_regions": [], "predictions": []}
    for group in samples:
        for image in group:
            iid = len(result["images"]) + 1
            result["images"].append({**image, "id": iid})
            for key, rows in by_key.items():
                result[key].extend({**row, "image_id": iid} for row in rows[image["id"]])
    return result, result.pop("predictions")


def scene_bootstrap(
    groups: list, measure: Callable[[list], float | None], draws: int, seed: int
) -> dict:
    if draws < 0:
        raise ValueError("Bootstrap draws cannot be negative")
    lower = upper = None
    values = []
    if len(groups) > 1 and draws:
        generator = np.random.default_rng(seed)
        for _ in range(draws):
            sample = [groups[index] for index in generator.integers(len(groups), size=len(groups))]
            value = measure(sample)
            if value is not None:
                values.append(value)
        if values:
            lower, upper = map(float, np.quantile(values, (0.025, 0.975)))
    return {
        "unit": "independent_scene_component",
        "groups": len(groups),
        "draws": draws,
        "valid_draws": len(values),
        "seed": seed,
        "ci95": [lower, upper],
    }


def detection_report(
    payload: dict, predictions: list[dict], threshold: float, draws: int, seed: int
) -> dict:
    available = {row["id"]: row for row in payload["images"]}
    categories = {row["id"] for row in payload["categories"]}
    if not 0 <= threshold <= 1:
        raise ValueError("Operating threshold must be between zero and one")
    for row in predictions:
        image = available.get(row["image_id"])
        x, y, w, h = row["bbox"]
        if (
            image is None
            or row["category_id"] not in categories
            or not all(map(math.isfinite, (x, y, w, h, row["score"])))
            or min(x, y) < 0
            or min(w, h) <= 0
            or not 0 <= row["score"] <= 1
            or x + w > image["width"] + 1e-5
            or y + h > image["height"] + 1e-5
        ):
            raise ValueError("Prediction has invalid image, category, coordinates or score")
    scenes: dict[str, list[dict]] = defaultdict(list)
    for image in payload["images"]:
        scenes[image["group"]].append(image)
    subsets: dict[str, list[dict]] = defaultdict(list)
    for image in payload["images"]:
        for field in ("lighting", "weather"):
            if image.get(field):
                subsets[f"{field}/{image[field]}"].append(image)
    return {
        "synthetic": payload["info"]["synthetic"],
        "partition": payload["info"]["partition"],
        "detection": coco_ap(payload, predictions),
        "operating_score": threshold,
        **_error_analysis(payload, predictions, threshold),
        "labelled_subsets": {
            name: {"images": len(images), **coco_ap(*_subset(payload, predictions, [images]))}
            for name, images in sorted(subsets.items())
        },
        "ap50_95_bootstrap": scene_bootstrap(
            list(scenes.values()),
            lambda sample: coco_ap(*_subset(payload, predictions, sample))["ap50_95"],
            draws,
            seed,
        ),
    }


def event_report(scenes: list[dict], draws: int, seed: int) -> dict:
    """Score reviewed temporal intervals per scene/zone/type using one-to-one tIoU."""
    if len({scene["scene"] for scene in scenes}) != len(scenes) or not scenes:
        raise ValueError("Event evaluation requires unique annotated physical scenes")
    totals = []
    for scene in scenes:
        if scene.get("fully_annotated") is not True:
            raise ValueError("FP counts require exhaustive labels in each event evaluation scene")
        truth, predictions = scene["truth"], scene["predictions"]
        for row in truth + predictions:
            if (
                not all(math.isfinite(row[key]) for key in ("start_s", "end_s"))
                or not 0 <= row["start_s"] < row["end_s"]
                or not row["zone"]
                or not row["type"]
            ):
                raise ValueError(
                    "Event intervals require finite video seconds and zone/type labels"
                )
        score = np.zeros((len(truth), len(predictions)))
        for i, target in enumerate(truth):
            for j, candidate in enumerate(predictions):
                if (target["zone"], target["type"]) != (candidate["zone"], candidate["type"]):
                    continue
                overlap = min(target["end_s"], candidate["end_s"]) - max(
                    target["start_s"], candidate["start_s"]
                )
                span = max(target["end_s"], candidate["end_s"]) - min(
                    target["start_s"], candidate["start_s"]
                )
                if overlap / span >= 0.5:
                    score[i, j] = 1 + overlap / span / (1 + min(score.shape))
        rows, columns = linear_sum_assignment(-score)
        tp = int((score[rows, columns] > 0).sum())
        totals.append((tp, len(predictions) - tp, len(truth) - tp))

    def aggregate(sample: list) -> dict:
        return counts(*(sum(column) for column in zip(*sample, strict=True)))

    return {
        "events": aggregate(totals),
        "temporal_iou": 0.5,
        "f1_bootstrap": scene_bootstrap(
            totals, lambda sample: aggregate(sample)["f1"], draws, seed
        ),
    }
