"""TrackEval bridge for exhaustive vehicle-track frame annotations."""

from __future__ import annotations

import math

import numpy as np

from qorgau.research.evaluation import _boxes, scene_bootstrap
from qorgau.training.metrics import iou_matrix


def _sequence(sequence: dict) -> dict:
    frames = sequence["frames"]
    if not frames or sequence.get("fully_annotated") is not True:
        raise ValueError("Tracking requires exhaustive frame labels, including empty frames")
    values = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    mappings: dict[str, dict[int, int]] = {"gt_ids": {}, "tracker_ids": {}}
    previous_time = -1.0
    for frame in frames:
        time_s = frame["video_time_s"]
        if not math.isfinite(time_s) or time_s < 0 or time_s <= previous_time:
            raise ValueError("Tracking frame video_time_s must be finite and strictly increasing")
        previous_time = time_s
        gt, tracks = frame["truth"], frame["predictions"]
        ignored = frame.get("ignored_regions", [])
        for row in gt + tracks + ignored:
            if (
                len(row["bbox"]) != 4
                or not all(map(math.isfinite, row["bbox"]))
                or min(row["bbox"][2:]) <= 0
            ):
                raise ValueError("Tracking boxes must be finite positive-area COCO boxes")
        if ignored and tracks:
            pred_boxes, gt_boxes, ignored_boxes = _boxes(tracks), _boxes(gt), _boxes(ignored)
            inter = np.maximum(
                0,
                np.minimum(pred_boxes[:, None, 2:], ignored_boxes[:, 2:])
                - np.maximum(pred_boxes[:, None, :2], ignored_boxes[:, :2]),
            ).prod(axis=2)
            areas = np.array([row["bbox"][2] * row["bbox"][3] for row in tracks])
            suppressed = (inter / areas[:, None] >= 0.5).any(axis=1)
            has_gt = (iou_matrix(pred_boxes, gt_boxes) >= 0.5).any(axis=1)
            tracks = [
                row for index, row in enumerate(tracks) if not suppressed[index] or has_gt[index]
            ]
        for name, rows in (("gt_ids", gt), ("tracker_ids", tracks)):
            ids = [row["track_id"] for row in rows]
            if any(type(key) is not int or key < 0 for key in ids) or len(set(ids)) != len(ids):
                raise ValueError("Track identities must be nonnegative and unique per frame")
            mapping = mappings[name]
            values[name].append(
                np.asarray([mapping.setdefault(key, len(mapping)) for key in ids], dtype=int)
            )
        values["similarity_scores"].append(iou_matrix(_boxes(gt), _boxes(tracks)))
    return {
        **values,
        "num_timesteps": len(frames),
        "num_gt_ids": len(mappings["gt_ids"]),
        "num_tracker_ids": len(mappings["tracker_ids"]),
        "num_gt_dets": sum(map(len, values["gt_ids"])),
        "num_tracker_dets": sum(map(len, values["tracker_ids"])),
    }


def tracking_report(sequences: list[dict], draws: int, seed: int) -> dict:
    from trackeval.metrics import CLEAR, HOTA, Identity

    if not sequences or len({row["sequence"] for row in sequences}) != len(sequences):
        raise ValueError("Give each tracking sequence a unique identifier")
    if any(not row.get("scene") for row in sequences):
        raise ValueError("Tracking sequences require a physical scene identifier")
    data = [_sequence(sequence) for sequence in sequences]
    if not any(row["num_gt_dets"] for row in data):
        raise ValueError("Tracking metrics require annotated target identities")
    settings = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    metrics = {"HOTA": HOTA(), "IDF1": Identity(settings), "MOTA": CLEAR(settings)}
    evaluations = {
        key: [metric.eval_sequence(row) for row in data] for key, metric in metrics.items()
    }
    groups: dict[str, list[int]] = {}
    for index, sequence in enumerate(sequences):
        groups.setdefault(sequence["scene"], []).append(index)

    def combine(key: str, indices: list[int]) -> float | None:
        if not any(data[index]["num_gt_dets"] for index in indices):
            return None
        sample = {str(i): evaluations[key][index] for i, index in enumerate(indices)}
        return float(np.mean(metrics[key].combine_sequences(sample)[key]))

    return {
        "scope": "class-agnostic vehicles, TrackEval",
        "sequences": len(sequences),
        "tracking": {key: combine(key, list(range(len(sequences)))) for key in metrics},
        "bootstrap": {
            key: scene_bootstrap(
                list(groups.values()),
                lambda sample, name=key: combine(name, [i for group in sample for i in group]),
                draws,
                seed,
            )
            for key in metrics
        },
    }
