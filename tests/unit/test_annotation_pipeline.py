"""Deterministic coverage for annotation candidates, human review and freeze gates."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from qorgau.research.annotation import approved_coco, batch, export
from qorgau.research.annotation_privacy import redact
from qorgau.research.annotation_rank import consensus
from qorgau.research.annotation_teachers import decode_rtdetr, decode_teacher, vehicle_rows
from qorgau.research.annotation_workspace import Workspace
from qorgau.research.data import freeze
from qorgau.research.io import canonical, fingerprint, read_json
from qorgau.vision.detector import preprocess


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(payload))


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    manifest = []
    for i, role in enumerate(("train", "validation-candidate", "validation", "test")):
        name = f"frame{i}.png"
        # The reserved frame is deliberately absent from disk.
        if role == "test":
            manifest.append({"role": role})
            continue
        image = np.random.default_rng(i).integers(0, 256, (60, 100, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        path = tmp_path / "frames" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(encoded.tobytes())
        manifest.append(
            {
                "file": name,
                "role": role,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "source_license": "synthetic fixture",
                "scene": f"scene{i}",
                "camera": f"camera{i}",
                "sequence": f"sequence{i}",
                "evidence": "test-only",
                "video_time_s": float(i),
                "previously_exposed": True,
            }
        )
    write(tmp_path / "reports/pilot-frames.json", manifest)
    return Workspace(tmp_path)


class MockTeacher:
    """Test-only deterministic teacher for persistence and export tests."""

    provenance = {"name": "test", "sha256": "mock", "threshold": 0.5}

    def __init__(self):
        self.calls = 0

    def predict(self, image: np.ndarray) -> list[dict]:
        self.calls += 1
        return [{"label": "car", "xyxy": [3, 4, 35, 40], "score": 0.8}]


def test_coordinate_restore_and_vehicle_filter() -> None:
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    _, transform = preprocess(image, (416, 416), color="bgr")
    rows = np.zeros((1, 3549, 85), dtype=np.float32)
    rows[0, 0, :7] = [10, 20, 1, 1, 1, 0.95, 0]
    rows[0, 0, 7] = 0.9  # Person wins, despite a strong vehicle score.
    rows[0, 1, :5] = [10, 17, 1, 1, 0.9]
    rows[0, 1, 8] = 0.8
    boxes, scores, winners = decode_teacher(rows, "yolox-coco-raw", (416, 416), 0.15)
    pred = vehicle_rows(transform.to_source(boxes), scores, winners, 100, 60, 0.15, 0.65)
    assert [row["label"] for row in pred] == ["motorcycle"]
    assert pred[0]["score"] == pytest.approx(0.72)

    decoded = np.array([[[30, 50, 20, 10, 0.8, 0.1, 0.2, 0.3, 0.9]]])
    boxes, scores, winners = decode_teacher(decoded, "yolox-four-decoded", (416, 416), 0.15)
    assert vehicle_rows(boxes, scores, winners, 100, 60, 0.15, 0.65)[0]["xyxy"] == [20, 45, 40, 55]
    assert scores[0].tolist() == pytest.approx([0.08, 0.16, 0.24, 0.72])

    logits = np.full((1, 2, 80), -10.0)
    logits[0, 0, 5] = 10
    logits[0, 1, 7] = 9
    coords = np.array([[[0.5, 0.5, 0.4, 0.2], [0.5, 0.5, 0.4, 0.2]]])
    boxes, scores, winners = decode_rtdetr(logits, coords, 100, 60)
    pred = vehicle_rows(boxes, scores, winners, 100, 60, 0.15, 0.65)
    assert [row["label"] for row in pred] == ["bus", "truck"]
    assert pred[0]["xyxy"] == pytest.approx([30, 24, 70, 36])


def test_empty_and_invalid_outputs() -> None:
    boxes, scores, winners = decode_rtdetr(np.zeros((1, 0, 80)), np.zeros((1, 0, 4)), 100, 60)
    assert vehicle_rows(boxes, scores, winners, 100, 60, 0.15, 0.65) == []
    with pytest.raises(ValueError, match="RT-DETR"):
        decode_rtdetr(np.zeros((1, 3, 81)), np.zeros((1, 3, 4)), 100, 60)
    assert (
        vehicle_rows(
            np.array([[0, 0, np.inf, 10]]), np.ones((1, 4)), np.array([0]), 100, 60, 0.15, 0.65
        )
        == []
    )


def test_consensus_matches_distinct_teachers_and_reports_conflicts() -> None:
    base = {"label": "car", "xyxy": [2, 0, 22, 20], "score": 0.9}
    near = {**base, "xyxy": [4, 0, 24, 20], "score": 0.6}
    duplicate = {**near, "xyxy": [0, 0, 20, 20]}
    fused, duplicates = consensus({"a": [base, duplicate], "b": [near, {**base, "label": "truck"}]})
    merged = next(row for row in fused if len(row["teachers"]) == 2)
    assert merged["xyxy"] == pytest.approx([2.8, 0, 22.8, 20])
    assert merged["conflicts"]
    assert len(duplicates) == 1


def test_redaction_preserves_original_pixels() -> None:
    original = np.full((15, 20, 3), 255, dtype=np.uint8)
    derivative = redact(original, [{"kind": "face", "xyxy": [0, 0, 5, 5]}])
    assert original.min() == 255
    assert derivative[0, 0].max() == 0
    assert derivative[12, 19].min() == 255


def test_cache_exports_and_human_review_persistence(workspace: Workspace) -> None:
    preserved = "frame2.png"
    legacy = workspace.root / f"annotations/pilot-review/{preserved}.json"
    write(
        legacy,
        {
            **workspace.record(preserved),
            "privacy": "clear",
            "reviewed": True,
            "boxes": [{"label": "truck", "bbox": [5, 5, 10, 10]}],
        },
    )
    legacy_bytes = legacy.read_bytes()
    model = MockTeacher()
    report = batch(workspace, [model])
    assert report["reserved_skipped"] == 1
    assert report["eligible_candidates"] == model.calls == 2
    assert batch(workspace, [model])["teacher_latencies"]["test"]["cache_hits"] == 2
    assert model.calls == 2
    assert legacy.read_bytes() == legacy_bytes
    assert [row["file_name"] for row in approved_coco(workspace, pseudo=False)["images"]] == [
        preserved
    ]
    assert approved_coco(workspace, pseudo=True)["images"] == []

    name = "frame1.png"
    record = workspace.record(name)
    proposed = {**record, "privacy": "clear", "boxes": [{"label": "car", "bbox": [2, 3, 7, 8]}]}
    revision = fingerprint(record)
    with pytest.raises(ValueError, match="full image"):
        workspace.save(name, revision, proposed, accept=True)
    draft = workspace.save(name, revision, proposed, accept=False)
    assert Workspace(workspace.root).record(name) == draft
    assert len(approved_coco(workspace, pseudo=False)["images"]) == 1
    with pytest.raises(ValueError, match="changed"):
        workspace.save(name, revision, proposed, accept=False)
    approved = workspace.save(
        name, fingerprint(draft), {**draft, "full_image_review": True}, accept=True
    )
    assert approved["reviewed"]
    assert len(approved_coco(workspace, pseudo=False)["images"]) == 2
    with pytest.raises(ValueError, match="read-only"):
        workspace.save(preserved, fingerprint(workspace.record(preserved)), proposed, accept=False)


def test_changed_frame_and_invalid_bbox_rejected(workspace: Workspace) -> None:
    name = "frame0.png"
    current = workspace.record(name)
    with pytest.raises(ValueError, match="bounding box"):
        workspace.save(
            name,
            fingerprint(current),
            {
                **current,
                "boxes": [{"label": "car", "bbox": [1, 2, 200, 4]}],
            },
            accept=False,
        )
    (workspace.root / "frames" / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        workspace.image(name)


def test_freeze_keeps_pseudo_labels_out_of_evaluation(workspace: Workspace) -> None:
    train, validation = "frame0.png", "frame1.png"
    for name, accept in [(train, False), (validation, True)]:
        record = workspace.record(name)
        workspace.save(
            name,
            fingerprint(record),
            {
                **record,
                "privacy": "clear",
                "full_image_review": True,
            },
            accept=accept,
        )
    batch(workspace, [MockTeacher()])
    # The fixture is random pixels; pin a deterministic empty screening result.
    privacy = read_json(workspace.document("privacy-queue.json"))
    for row in privacy["frames"]:
        row["regions"] = []
    write(workspace.document("privacy-queue.json"), privacy)
    counts = export(workspace)
    assert counts["training-pseudo.coco.json"]["images"] == 1

    rights = {"reference": "fixture", "scope": "private-research", "reviewed_by": "fixture"}
    sources = []
    for name, filename, role in [
        (train, "training-pseudo.coco.json", "train"),
        (validation, "reviewed-only.coco.json", "validation"),
    ]:
        ledger = f"{role}.json"
        write(
            workspace.root / ledger, {f"frames/{name}": workspace.metadata(name) | {"role": role}}
        )
        sources.append(
            {
                "dataset": "annotation-pilot",
                "rights": rights,
                "role": role,
                "annotations": f"annotation-v3/{filename}",
                "images": "frames",
                "metadata": ledger,
            }
        )
    spec = {"version": 1, "synthetic": False, "seed": 5, "sources": sources}
    lock = freeze(workspace.root, spec, workspace.root / "freeze")
    assert not lock["test_reserved"]
    result = read_json(workspace.root / "freeze/validation.json")
    assert result["images"][0]["label_origin"] == "human_verified"
    ledger = read_json(workspace.root / "train.json")
    ledger[f"frames/{train}"]["role"] = "validation"
    write(workspace.root / "train.json", ledger)
    with pytest.raises(ValueError, match="pilot role"):
        freeze(workspace.root, spec, workspace.root / "incorrect")

    reviewed = workspace.document("reviewed-only.coco.json")
    modified = read_json(reviewed)
    modified["images"][0]["annotation_review"] = "unreviewed"
    write(reviewed, modified)
    with pytest.raises(ValueError, match="pilot role"):
        freeze(workspace.root, {**spec, "sources": sources[1:]}, workspace.root / "unreviewed")
