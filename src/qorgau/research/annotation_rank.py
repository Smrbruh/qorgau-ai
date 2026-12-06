"""Review prioritization for annotation candidates. Agreement is diagnostic."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from ..contracts import BoundingBox


def iou(left: dict, right: dict) -> float:
    return BoundingBox.from_xyxy(*left["xyxy"]).iou(BoundingBox.from_xyxy(*right["xyxy"]))


def consensus(predictions: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    """Greedy complete-link matching, at most one vote per teacher per object."""
    groups: list[list[tuple[str, dict]]] = []
    rows = sorted(
        ((name, box) for name, boxes in predictions.items() for box in boxes),
        key=lambda item: (-item[1]["score"], item[0], item[1]["xyxy"]),
    )
    duplicates = []
    for pair in combinations(rows, 2):
        (left_name, left), (right_name, right) = pair
        if left_name == right_name and left["label"] == right["label"] and iou(left, right) >= 0.45:
            duplicates.append({"teacher": left_name, "boxes": [left["xyxy"], right["xyxy"]]})
    for name, row in rows:
        matches = []
        for index, group in enumerate(groups):
            if row["label"] == group[0][1]["label"] and name not in {m for m, _ in group}:
                overlap = min(iou(row, other) for _, other in group)
                if overlap >= 0.55:
                    matches.append((overlap, -index))
        if matches:
            groups[-max(matches)[1]].append((name, row))
        else:
            groups.append([(name, row)])
    fused = []
    for group in groups:
        scores = [box["score"] for _, box in group]
        fused.append(
            {
                "label": group[0][1]["label"],
                "xyxy": [
                    sum(box["xyxy"][axis] * box["score"] for _, box in group) / sum(scores)
                    for axis in range(4)
                ],
                "score": sum(scores) / len(scores),
                "teachers": sorted(name for name, _ in group),
                "conflicts": [],
            }
        )
    for (i, left), (j, right) in combinations(enumerate(fused), 2):
        if left["label"] != right["label"] and iou(left, right) >= 0.5:
            left["conflicts"].append(j)
            right["conflicts"].append(i)
    return fused, duplicates


def distance(left: dict, right: dict) -> int:
    return (int(left["dhash"], 16) ^ int(right["dhash"], 16)).bit_count()


def rank_frames(frames: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return uncertainty and diversity queues with adjacent-frame diagnostics."""
    for frame in frames:
        frame["temporal_changes"] = None
    by_sequence: dict[tuple, list[dict]] = {}
    for frame in frames:
        metadata = frame["metadata"]
        sequence = metadata.get("sequence") or metadata.get("source")
        order = metadata.get("video_time_s")
        if order is None:
            order = metadata.get("requested_time_s")
        if sequence and order is not None:
            by_sequence.setdefault((metadata.get("camera"), sequence), []).append(frame)
    for sequence_frames in by_sequence.values():

        def timestamp(frame: dict) -> float:
            meta = frame["metadata"]
            return (
                meta.get("video_time_s")
                if meta.get("video_time_s") is not None
                else meta["requested_time_s"]
            )

        ordered = sorted(sequence_frames, key=timestamp)
        for earlier, later in zip(ordered, ordered[1:], strict=False):
            gap = timestamp(later) - timestamp(earlier)
            if earlier["ordinal"] + 1 != later["ordinal"] or not 0 < gap <= 5:
                continue
            pairs = [
                (iou(left, right), li, ri)
                for li, left in enumerate(earlier["candidate_boxes"])
                for ri, right in enumerate(later["candidate_boxes"])
                if left["label"] == right["label"] and iou(left, right) >= 0.35
            ]
            used_left, used_right = set(), set()
            for _, li, ri in sorted(pairs, reverse=True):
                if li not in used_left and ri not in used_right:
                    used_left.add(li)
                    used_right.add(ri)
            later["temporal_changes"] = (
                len(earlier["candidate_boxes"])
                + len(later["candidate_boxes"])
                - 2 * len(used_right)
            )
    for frame in frames:
        boxes = frame["candidate_boxes"]
        missing_votes = sum(len(frame["predictions"]) - len(box["teachers"]) for box in boxes)
        frame["uncertainty"] = round(
            3 * sum(bool(box["conflicts"]) for box in boxes)
            + missing_votes
            + sum(1 - box["score"] for box in boxes)
            + len(frame["box_duplicates"])
            + min(5, frame["temporal_changes"] or 0) / 2
            + (2 if not boxes else 0),
            4,
        )
    queue = sorted(frames, key=lambda frame: (-frame["uncertainty"], frame["file"]))
    selected: list[dict] = []
    seen: Counter = Counter()
    novelty = dict.fromkeys((frame["file"] for frame in frames), 64)
    remaining = queue.copy()
    while remaining:
        best = max(
            remaining,
            key=lambda item: novelty[item["file"]] / 64
            + sum(1 / (1 + seen[label]) for label in _labels(item)),
        )
        remaining.remove(best)
        selected.append(best)
        seen.update(_labels(best))
        for item in remaining:
            novelty[item["file"]] = min(novelty[item["file"]], distance(best, item))
    return queue, selected


def _labels(frame: dict) -> set[str]:
    return {box["label"] for box in frame["candidate_boxes"]}
