from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from qorgau.research.acquire import acquire
from qorgau.research.adapters import adapt, coco
from qorgau.research.data import _annotation, _components, freeze, load_partition
from qorgau.research.deploy import benchmark, evaluate, export, seal
from qorgau.research.evaluation import detection_report, event_report
from qorgau.research.experiment import Experiment, build_model, train
from qorgau.research.io import canonical, read_json, sha256
from qorgau.research.tracking import tracking_report

RIGHTS = {"scope": "synthetic", "reviewed_by": "pytest", "reference": "generated rectangles"}


def write(path: Path, payload: dict) -> None:
    path.write_bytes(canonical(payload))


def fixture(root: Path) -> tuple[dict, dict]:
    images, annotations, metadata = [], [], {}
    for index, role in enumerate(
        ("train", "train", "train", "validation", "validation", "test"), 1
    ):
        # A seeded textured background makes every fixture distinct under dHash.
        image = np.random.default_rng(index).integers(0, 256, (67, 89, 3), dtype=np.uint8)
        cv2.rectangle(image, (15, 16), (43, 40), (60, 240, 254), -1)
        name = f"{index}.png"
        assert cv2.imwrite(str(root / name), image)
        images.append({"file_name": name, "width": 89, "height": 67, "id": index})
        metadata[name] = {
            "scene": f"scene-{index}",
            "camera": f"camera-{index}",
            "role": role,
            "evidence": "synthetic source known by construction",
            "previously_exposed": False,
        }
        annotations.append(
            {"id": index, "image_id": index, "category_id": 11, "bbox": [15, 16, 28, 24]}
        )
    annotations.append(
        {"id": 99, "image_id": 1, "category_id": 11, "bbox": [0, 0, 10, 10], "ignore": 1}
    )
    write(
        root / "labels.json",
        {"images": images, "annotations": annotations, "categories": [{"id": 11, "name": "car"}]},
    )
    write(root / "metadata.json", metadata)
    return {
        "version": 1,
        "seed": 20261205,
        "synthetic": True,
        "sources": [
            {
                "dataset": "synthetic",
                "annotations": "labels.json",
                "images": ".",
                "metadata": "metadata.json",
                "rights": RIGHTS,
            }
        ],
    }, metadata


def test_freeze_hashes_and_partitions_are_deterministic(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    first = freeze(tmp_path, spec, tmp_path / "one")
    second = freeze(tmp_path, spec, tmp_path / "two")
    assert first == second and first["camera_disjoint"]
    assert first["partitions"]["train"]["ignored_regions"] == 1
    lock = tmp_path / "one" / "lock.json"
    validation = load_partition(lock, sha256(lock), "validation")
    assert [row["file_name"] for row in validation["images"]] == ["4.png", "5.png"]
    (lock.parent / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        load_partition(lock, sha256(lock), "validation")


@pytest.mark.parametrize("field", ["scene", "camera", "exact", "unknown", "sequence"])
def test_freeze_detects_leakage(tmp_path: Path, field: str) -> None:
    spec, metadata = fixture(tmp_path)
    if field == "exact":
        (tmp_path / "4.png").write_bytes((tmp_path / "1.png").read_bytes())
    elif field == "unknown":
        del metadata["1.png"]["scene"]
    elif field == "sequence":
        metadata["1.png"][field] = metadata["4.png"][field] = "same-sequence"
    else:
        metadata["4.png"][field] = metadata["1.png"][field]
    write(tmp_path / "metadata.json", metadata)
    with pytest.raises(ValueError, match="leakage"):
        freeze(tmp_path, spec, tmp_path / "bad")


def test_near_duplicates_are_transitively_grouped() -> None:
    rows = [
        {
            "dataset": "test",
            "camera": None,
            "sequence": None,
            "scene": str(i),
            "sha256": str(i),
            "dhash": f"{value:016x}",
        }
        for i, value in enumerate((0x0000, 0x000F, 0x00FF, 0xFFFF))
    ]
    assert sorted(_components(rows, 4)) == [[0, 1, 2], [3]]


def test_test_requires_an_unexposed_scene(tmp_path: Path) -> None:
    spec, metadata = fixture(tmp_path)
    metadata["6.png"]["previously_exposed"] = True
    write(tmp_path / "metadata.json", metadata)
    with pytest.raises(ValueError, match="unexposed"):
        freeze(tmp_path, spec, tmp_path / "bad")


def test_uvh_mapping_and_box_diagnostics(tmp_path: Path) -> None:
    spec, metadata = fixture(tmp_path)
    metadata["6.png"]["role"] = "train"
    write(tmp_path / "metadata.json", metadata)
    labels = read_json(tmp_path / "labels.json")
    labels["categories"] = [{"id": 11, "name": "Hatchback"}, {"id": 7, "name": "Three-wheeler"}]
    labels["annotations"] += [
        {"id": 41, "image_id": 1, "category_id": 7, "bbox": [-1, 1, 5, 5]},
        {"id": 42, "image_id": 1, "category_id": 11, "bbox": [0, 0, -1, 5]},
    ]
    write(tmp_path / "labels.json", labels)
    spec["synthetic"] = False
    spec["sources"][0]["dataset"] = "uvh26"
    spec["sources"][0]["rights"] = {**RIGHTS, "scope": "private-research"}
    freeze(tmp_path, spec, tmp_path / "freeze")
    stats = read_json(tmp_path / "freeze" / "custodian.json")["sources"][0]["diagnostics"]
    assert (stats["clipped_boxes"], stats["invalid_boxes"], stats["ignored_boxes"]) == (1, 1, 2)


def test_uvh_ignores_other_aliases_and_preserves_publisher_labels(tmp_path: Path) -> None:
    labels = tmp_path / "labels.json"
    write(
        labels,
        {
            "images": [{"id": 1, "file_name": "1.png", "width": 80, "height": 64}],
            "categories": [
                {"id": 1, "name": "Others"},
                {"id": 2, "name": "Other"},
                {"id": 3, "name": "Hatchback"},
            ],
            "annotations": [
                {"id": i, "image_id": 1, "category_id": category, "bbox": [i, 1, 5, 5]}
                for i, category in enumerate([1] * 28 + [2, 3], start=1)
            ],
        },
    )
    original = labels.read_bytes()
    (image,) = coco(tmp_path, labels, "images", uvh=True)
    stats: Counter = Counter()
    annotations = _annotation(image, 80, 64, stats)

    ignored = [row for row in annotations if row["iscrowd"]]
    assert Counter(row["source_label"] for row in ignored) == {"Others": 28, "Other": 1}
    assert all(row["category_id"] is None for row in ignored)
    assert stats["ignored_boxes"] == 29
    assert stats["class/car"] == 1
    assert labels.read_bytes() == original


def test_detrac_xml_preserves_frame_time_and_track_ids(tmp_path: Path) -> None:
    source = tmp_path / "xml"
    source.mkdir()
    (source / "MVI_1.xml").write_text(
        '<sequence name="MVI_1"><sequence_attribute weather="rainy"/>'
        '<ignored_region><box left="0" top="0" width="20" height="20"/></ignored_region>'
        '<frame num="2"><target_list><target id="9"><box left="25" top="0" width="20" height="20"/>'
        '<attribute vehicle_type="van" truncation_ratio="0.0"/></target></target_list></frame></sequence>'
    )
    (row,) = adapt(tmp_path, {"dataset": "ua-detrac", "images": "frames", "annotations": "xml"})
    assert row.path == "frames/MVI_1/img00002.jpg"
    assert (row.video_time_s, row.weather) == (0.04, "rainy")
    assert [(box.mapped, box.track_id) for box in row.boxes] == [("ignore", None), ("car", 9)]


def test_visdrone_maps_zero_score_and_ambiguous_rows(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    (tmp_path / "images" / "example.jpg").touch()
    (tmp_path / "annotations" / "example.txt").write_text(
        "1,2,20,21,1,4,0,2\n1,2,20,21,0,6,0,0\n1,2,20,21,1,7,0,1\n"
    )
    (row,) = adapt(
        tmp_path, {"dataset": "visdrone-det", "images": "images", "annotations": "annotations"}
    )
    assert [(box.mapped, box.occlusion) for box in row.boxes] == [
        ("car", "heavy"),
        ("ignore", "clear"),
        ("ignore", "partial"),
    ]


def test_kz_requires_authorization_metadata(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    spec["synthetic"] = False
    spec["sources"][0].update(dataset="qorgau-kz", rights={**RIGHTS, "scope": "private-research"})
    with pytest.raises(ValueError, match="incomplete authorized"):
        freeze(tmp_path, spec, tmp_path / "freeze")


def test_acquisition_approval_and_cache_verification(tmp_path: Path) -> None:
    existing = tmp_path / "dataset.zip"
    existing.write_bytes(b"archive")
    spec = {
        "version": 1,
        "assets": [
            {
                "url": "https://example.org/dataset.zip",
                "size_bytes": 7,
                "sha256": sha256(existing),
                "revision": "1",
                "rights_reference": "fixture",
                "file": existing.name,
            }
        ],
    }
    with pytest.raises(ValueError, match="explicit approval"):
        acquire(spec, tmp_path, False)
    assert acquire(spec, tmp_path, True) == [existing]
    existing.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        acquire(spec, tmp_path, True)


def test_uvh_resolves_publisher_basename_to_sharded_image(tmp_path: Path) -> None:
    (tmp_path / "data" / "004").mkdir(parents=True)
    (tmp_path / "data" / "004" / "42.png").touch()
    write(
        tmp_path / "UVH-26-MV-Train.json",
        {
            "images": [{"id": 1, "file_name": "42.png", "width": 10, "height": 10}],
            "categories": [{"id": 4, "name": "Hatchback"}],
            "annotations": [],
        },
    )
    (row,) = adapt(
        tmp_path, {"dataset": "uvh26", "images": "data", "annotations": "UVH-26-MV-Train.json"}
    )
    assert row.path == "data/004/42.png"


def test_resumed_acquisition_verifies_content_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import re

    import qorgau.research.acquire as downloads

    class MockResponse(io.BytesIO):
        """Test-only bounded response for an interrupted archive."""

        status = 206
        headers = {"Content-Range": "bytes 2-5/6"}

        def geturl(self) -> str:
            return "https://example.org/archive"

    def open_range(request, timeout):
        assert request.get_header("Range") == "bytes=2-"
        assert timeout == 60
        return MockResponse(b"cdef")

    monkeypatch.setattr(downloads, "urlopen", open_range)
    part = tmp_path / "archive.part"
    part.write_bytes(b"ab")
    asset = {
        "url": "https://example.org/archive",
        "revision": "v1",
        "rights_reference": "fixture",
        "size_bytes": 6,
        "sha256": hashlib.sha256(b"abcdef").hexdigest(),
        "file": "archive",
    }
    MockResponse.headers = {"Content-Range": "bytes 1-5/6"}
    with pytest.raises(ValueError, match=re.escape("Content-Range")):
        acquire({"version": 1, "assets": [asset]}, tmp_path, True)
    assert part.read_bytes() == b"ab"
    MockResponse.headers = {"Content-Range": "bytes 2-5/6"}
    (result,) = acquire({"version": 1, "assets": [asset]}, tmp_path, True)
    assert result.read_bytes() == b"abcdef" and not part.exists()


def test_detection_coco_ap_and_error_breakdown(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    spec, _ = fixture(tmp_path)
    freeze(tmp_path, spec, tmp_path / "freeze")
    payload = read_json(tmp_path / "freeze" / "validation.json")
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [15, 16, 28, 24], "score": 0.9},
        {"image_id": 2, "category_id": 1, "bbox": [1, 2, 2, 4], "score": 0.8},
    ]
    result = detection_report(payload, predictions, 0.25, 8, 2)
    assert result["detection"]["ap50_95"] == pytest.approx(51 / 101)
    assert result["detection"]["ap_medium"] is None
    assert [row["type"] for row in result["errors"]] == ["fp", "fn"]
    assert result["ap50_95_bootstrap"]["valid_draws"] == 8


def test_event_metric_counts_duplicate_predictions_once() -> None:
    interval = {"start_s": 1, "end_s": 4, "zone": "z", "type": "occupancy"}
    report = event_report(
        [
            {
                "scene": "a",
                "fully_annotated": True,
                "truth": [interval],
                "predictions": [interval, interval],
            },
        ],
        4,
        3,
    )
    assert report["events"]["precision"] == 0.5 and report["events"]["recall"] == 1.0
    assert report["f1_bootstrap"]["ci95"] == [None, None]


def test_tracking_reports_hota_idf1_and_mota() -> None:
    pytest.importorskip("trackeval")
    frames = [
        {
            "video_time_s": i / 25,
            "truth": [{"track_id": 80, "bbox": [0, 0, 20, 20]}],
            "predictions": [{"track_id": 5, "bbox": [0, 0, 20, 20]}],
        }
        for i in range(3)
    ]
    report = tracking_report(
        [
            {"sequence": "a", "scene": "a", "fully_annotated": True, "frames": frames},
            {"sequence": "b", "scene": "b", "fully_annotated": True, "frames": frames},
        ],
        4,
        3,
    )
    assert report["tracking"] == {"HOTA": 1.0, "IDF1": 1.0, "MOTA": 1.0}


def fixture_config(lock: Path) -> Experiment:
    return Experiment(
        version=1,
        architecture="yolox-nano",
        dataset_lock_sha256=sha256(lock),
        seed=7,
        size=64,
        epochs=2,
        batch_size=2,
        accumulation=2,
        learning_rate=0.0001,
        weight_decay=0.01,
        patience=2,
        ema_decay=0.99,
        device="cpu",
        amp=False,
        threads=2,
        nms_iou=0.65,
        operating_score=0.25,
    )


def test_config_rejects_unsupported_model_amp_and_digest(tmp_path: Path) -> None:
    lock = tmp_path / "lock.json"
    lock.touch()
    config = fixture_config(lock)
    with pytest.raises(ValueError, match="no validated backend"):
        replace(config, architecture="rtmdet-tiny")
    with pytest.raises(ValueError, match="AMP requires cuda"):
        replace(config, amp=True)
    with pytest.raises(ValueError, match="SHA-256"):
        replace(config, dataset_lock_sha256="unfrozen")


@pytest.mark.training
@pytest.mark.parametrize("architecture", ["yolox-tiny", "yolox-s"])
def test_yolox_alternate_forward_contract(architecture: str) -> None:
    torch = pytest.importorskip("torch")
    upstream = Path(__file__).resolve().parents[2] / "third_party" / "yolox"
    if not (upstream / "yolox").is_dir():
        pytest.skip("Initialize the pinned YOLOX submodule for GPU preflight")
    torch.set_num_threads(2)
    model = build_model(architecture, upstream).eval()
    with torch.inference_mode():
        result = model(torch.zeros((1, 3, 64, 64)))
    assert result.shape == (1, 84, 9)


@pytest.mark.training
def test_training_resume_and_export_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("pycocotools")
    upstream = Path(__file__).resolve().parents[2] / "third_party" / "yolox"
    if not (upstream / "yolox").is_dir():
        pytest.skip("Initialize the pinned YOLOX submodule for GPU preflight")
    spec, _ = fixture(tmp_path)
    freeze(tmp_path, spec, tmp_path / "freeze")
    lock = tmp_path / "freeze" / "lock.json"
    config = replace(fixture_config(lock), augmentation={"flip": 0.5, "scale": 0.1, "fog": 0.5})
    run = tmp_path / "run"
    # Development commands must still work when test media is physically inaccessible.
    withheld = tmp_path / "withheld.png"
    (tmp_path / "6.png").rename(withheld)
    held_manifest = tmp_path / "held-test.json"
    lock.with_name("test.json").rename(held_manifest)
    first = train(config, tmp_path, lock, upstream, run, epochs_this_call=1)
    assert len(first["history"]) == 1
    with pytest.raises(ValueError, match="same configuration"):
        train(replace(config, seed=9), tmp_path, lock, upstream, run, resume=True)
    resumed = train(config, tmp_path, lock, upstream, run, resume=True)
    continuous = tmp_path / "continuous"
    train(config, tmp_path, lock, upstream, continuous)
    checkpoints = [torch.load(path / "last.pt", weights_only=True) for path in (run, continuous)]
    assert len(resumed["history"]) == 2 and resumed["masked_training_images"] == 1
    for key, parameter in checkpoints[0]["model"].items():
        assert torch.equal(parameter, checkpoints[1]["model"][key])
    destination = tmp_path / "export"
    result = export(run / "last.pt", lock, tmp_path, upstream, destination, 2)
    assert result["parity"]["passed"] and len(result["parity"]["samples"]) == 2
    assert benchmark(destination, lock, tmp_path, warmup=1, limit=2)["images"] == 2
    with pytest.raises(ValueError, match="sealed selection"):
        evaluate(destination, lock, tmp_path, "test", tmp_path / "test.json", draws=0)
    receipt = tmp_path / "selection.json"
    seal(destination, lock, "synthetic verification", receipt)
    withheld.rename(tmp_path / "6.png")
    held_manifest.rename(lock.with_name("test.json"))
    report = evaluate(
        destination, lock, tmp_path, "test", tmp_path / "test.json", selection=receipt, draws=0
    )
    assert report["synthetic"] and report["partition"] == "test"


def test_engineering_freeze_guards_scientific_and_reserved_roles(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    source = spec["sources"][0]
    source["role"] = "train"
    with pytest.raises(ValueError, match="explicit train"):
        freeze(tmp_path, spec, tmp_path / "reserved", engineering=True)
    del source["metadata"]
    with pytest.raises(ValueError, match="train and validation"):
        freeze(tmp_path, spec, tmp_path / "scientific")
    result = freeze(tmp_path, spec, tmp_path / "engineering", engineering=True)
    lock = tmp_path / "engineering/lock.json"
    training = load_partition(lock, sha256(lock), "train", engineering=True)
    assert not result["independent_scene_claim_supported"] and not result["test_reserved"]
    assert set(result["partitions"]) == {"train"}
    assert all(image["scene"] is None for image in training["images"])
    with pytest.raises(ValueError, match="incompatible"):
        load_partition(lock, sha256(lock), "train")
    with pytest.raises(ValueError, match="engineering-only"):
        load_partition(lock, sha256(lock), "test", engineering=True)


@pytest.mark.training
def test_engineering_checkpoint_deadline_resume_and_export(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from qorgau.research import experiment
    from qorgau.research.deploy import export_engineering

    upstream = Path(__file__).resolve().parents[2] / "third_party/yolox"
    if not (upstream / "yolox").is_dir():
        pytest.skip("Initialize the pinned YOLOX submodule")
    spec, _ = fixture(tmp_path)
    spec["sources"][0]["role"] = "train"
    del spec["sources"][0]["metadata"]
    frozen = tmp_path / "frozen"
    freeze(tmp_path, spec, frozen, engineering=True)
    lock = frozen / "lock.json"
    config = replace(fixture_config(lock), mode="engineering", patience=1)
    run = tmp_path / "run"

    def MockClock():
        """Test-only clock that expires before the first accumulation window."""
        yield 0
        while True:
            yield 2

    with monkeypatch.context() as patch:
        patch.setattr(experiment, "monotonic", MockClock().__next__)
        stopped = train(config, tmp_path, lock, upstream, run, max_seconds=1)
    assert stopped["stop_reason"] == "time_limit" and stopped["history"] == []
    assert (run / "last.pt").is_file()
    with pytest.raises(ValueError, match="completed epoch"):
        export_engineering(run / "last.pt", lock, upstream, run / "onnx")
    summary = train(config, tmp_path, lock, upstream, run, resume=True)
    assert summary["stop_reason"] == "completed"
    assert summary["best_epoch"] is None and summary["best_ap50_95"] is None
    assert not (frozen / "validation.json").exists()
    for epoch in summary["history"]:
        assert epoch["validation"] is None and epoch["gpu_utilization_mean_pct"] is None
        assert epoch["training_images_per_s"] > 0 and epoch["effective_batch"] == 4
        assert epoch["last_effective_batch"] == 2 and epoch["lr"] > 0
    first = torch.load(run / "epoch-0001.pt", weights_only=True)
    assert len(first["history"]) == 1
    assert sha256(run / "epoch-0002.pt") == sha256(run / "last.pt")
    receipt = export_engineering(run / "last.pt", lock, upstream, run / "onnx")
    assert receipt["epoch"] == 2 and not receipt["eligible_for_evaluation"]
    assert (run / "onnx/detector.onnx").is_file()
    with pytest.raises(ValueError, match="export-engineering"):
        export(run / "last.pt", lock, tmp_path, upstream, run / "invalid", 1)
    with pytest.raises(FileNotFoundError, match="export.json"):
        seal(run / "onnx", lock, "fixture", run / "invalid-selection.json")


def test_engineering_archive_is_gated_and_matches_staged_bytes(tmp_path: Path) -> None:
    import tarfile

    from qorgau.research.engineering import HARDWARE, PROVIDER, QUOTED_RATE, pack

    root, phase = tmp_path / "media", tmp_path / "stage/profile"
    root.mkdir()
    phase.mkdir(parents=True)
    file = root / "frame.png"
    file.write_bytes(b"test-only payload")
    manifest = phase / "manifest.json"
    write(
        manifest,
        {
            "phase": "profile",
            "mode": "engineering",
            "files": [
                {"name": "data/frame.png", "bytes": file.stat().st_size, "sha256": sha256(file)}
            ],
        },
    )
    rights = tmp_path / "rights.json"
    write(rights, {"status": "pending"})
    destination = tmp_path / "profile.tar"
    with pytest.raises(ValueError, match="Record exact"):
        pack(phase, root, tmp_path / "unused", rights, destination)
    assert not destination.exists()
    write(
        rights,
        {
            "version": 1,
            "status": "authorized",
            "reference": "test only",
            "reviewed_by": "test only",
            "data_training_reference": "test only",
            "checkpoint_rights_reference": "test only",
            "operator_transfer_reference": "test only",
            "provider_quote_reference": "test only",
            "ssh_destination": "test@example.invalid",
            "remote_hostname": "test",
            "manifest_sha256": sha256(manifest),
            "max_seconds": 60,
            "provider": PROVIDER,
            "hardware": HARDWARE,
            "compute_usd_per_hour": QUOTED_RATE,
            "approved_all_in_usd": 1,
            "code_commit": "1" * 40,
        },
    )
    result = pack(phase, root, tmp_path / "unused", rights, destination)
    assert result["archive_bytes"] == destination.stat().st_size
    with tarfile.open(destination) as archive:
        assert archive.getnames() == ["data/frame.png", "manifest.json"]
        assert archive.extractfile("data/frame.png").read() == file.read_bytes()
