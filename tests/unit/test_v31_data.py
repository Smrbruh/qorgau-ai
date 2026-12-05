from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qorgau.research.augmentation import Augmentation, Sample, augment, combine, mask_ignored
from qorgau.research.data import HashBands, _components, freeze, load_partition
from qorgau.research.deploy import evaluate_baseline
from qorgau.research.io import read_json, sha256
from qorgau.research.profile import NANO_PROFILE, estimate_cost, profile_preflight
from qorgau.research.uvh import REVISION, inventory, ranked_images, uvh_plan

from .test_v3_research import fixture, fixture_config, write


def _sample() -> Sample:
    image = np.random.default_rng(7).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    return Sample(image, np.array([[2, 3, 6, 7], [3, 4, 8, 9]], dtype=float), np.array([0, -1]))


def test_flip_and_neutral_mask_transform_ignores_and_keep_positive_pixels() -> None:
    sample = _sample()
    result = augment(sample, Augmentation(flip=1), np.random.default_rng(2))
    assert result.boxes.tolist() == [[18, 3, 22, 7], [16, 4, 21, 9]]
    masked = mask_ignored(result)
    assert (masked[7, 16] == 114).all()
    assert (masked[5, 19] == sample.image[5, 24 - 19 - 1]).all()
    assert np.array_equal(result.classes, [0, -1])


def test_affine_is_seeded_clipped_and_keeps_box_classes_aligned() -> None:
    sample = _sample()
    recipe = Augmentation(scale=0.4, translate=0.5)
    seed = 19
    result = augment(sample, recipe, np.random.default_rng(seed))
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.6, 1.4)
    dx, dy = rng.uniform(-0.5, 0.5, size=2) * (24, 16)
    expected = (sample.boxes * scale + [dx, dy, dx, dy]).clip(0, [24, 16, 24, 16])
    keep = (expected[:, 2:] > expected[:, :2]).all(axis=1)
    assert np.allclose(result.boxes, expected[keep])
    assert np.array_equal(result.classes, sample.classes[keep])
    assert np.array_equal(result.image, augment(sample, recipe, np.random.default_rng(seed)).image)


@pytest.mark.parametrize(
    "recipe",
    [
        {"exposure": 0.3, "contrast": 0.2},
        {"motion_blur": 1},
        {"jpeg": 1},
        {"low_light": 1},
        {"fog": 1},
    ],
)
def test_appearance_ablation_preserves_geometry(recipe: dict) -> None:
    sample = _sample()
    result = augment(sample, Augmentation(**recipe), np.random.default_rng(2))
    assert result.image.shape == sample.image.shape and result.image.dtype == np.uint8
    assert not np.array_equal(result.image, sample.image)
    assert np.array_equal(result.boxes, sample.boxes)
    assert np.array_equal(result.classes, sample.classes)


@pytest.mark.parametrize("mosaic", [True, False])
def test_composites_transform_ignore_regions(mosaic: bool) -> None:
    source = _sample()
    samples = [source] * (4 if mosaic else 2)
    result = combine(samples, 64, mosaic=mosaic)
    assert result.image.shape == (64, 64, 3) and (result.classes == -1).sum() == len(samples)
    if mosaic:
        assert np.all(result.boxes[6:, :2] >= [32, 32])
    else:
        assert np.array_equal(result.boxes[:2], result.boxes[2:])
    assert (mask_ignored(result) == 114).any()


def test_composites_are_separate_ablation_configs() -> None:
    with pytest.raises(ValueError, match="separate ablations"):
        Augmentation(mosaic=0.5, mixup=0.5)


def test_grouping_saturates_common_band_without_quadratic_walk() -> None:
    rng = random.Random(42)
    rows = [
        {
            "dataset": "test",
            "camera": None,
            "sequence": None,
            "scene": str(i),
            "sha256": str(i),
            "dhash": f"{rng.getrandbits(52) << 12:016x}",
        }
        for i in range(100_000)
    ]
    stats = {}
    groups = _components(rows, 4, stats)
    assert len(groups) == 1 and len(groups[0]) == len(rows)
    assert stats["saturated_bands"] >= 1
    assert stats["hash_comparisons"] <= len(rows) * 5 * HashBands.limit


def test_new_policy_keeps_prior_frozen_partitions_readable(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    output = tmp_path / "frozen"
    lock = freeze(tmp_path, spec, output)
    assert lock["policy"] == "qorgau-v3-data-v2"
    manifest = output / "validation.json"
    payload = read_json(manifest)
    payload["info"]["version"] = "qorgau-v3-data-v1"
    write(manifest, payload)
    lock["policy"] = "qorgau-v3-data-v1"
    lock["partitions"]["validation"]["sha256"] = sha256(manifest)
    receipt = output / "lock.json"
    write(receipt, lock)
    assert load_partition(receipt, sha256(receipt), "validation") == payload


def test_uvh_stays_in_development_without_historical_exposure_archive(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    labels = read_json(tmp_path / "labels.json")
    labels["categories"] = [{"id": 11, "name": "Hatchback"}]
    write(tmp_path / "labels.json", labels)
    spec["synthetic"] = False
    spec["sources"][0].update(
        dataset="uvh26",
        rights={
            "scope": "private-research",
            "reference": "fixture",
            "reviewed_by": "pytest",
        },
    )
    with pytest.raises(ValueError, match="stays in development"):
        freeze(tmp_path, spec, tmp_path / "frozen")


def test_uvh_inventory_and_selective_plan(tmp_path: Path) -> None:
    train = tmp_path / "UVH-26-MV-Train.json"
    write(
        train,
        {
            "images": [
                {"id": i, "file_name": f"{i}.png", "width": 100, "height": 100} for i in (1, 2)
            ],
            "categories": [{"id": 10, "name": "Bus"}],
            "annotations": [
                {"id": i, "image_id": i, "category_id": 10, "bbox": [1, 2, 5, 6]} for i in (1, 2)
            ],
        },
    )

    def item(file: str, digest: str = "1" * 64) -> dict:
        return {
            "type": "file",
            "path": file,
            "size": 6,
            "oid": "0" * 40,
            "lfs": {"size": 6, "oid": digest},
            "xetHash": "2" * 64,
        }

    rows = [
        item(
            f"UVH-26-{split}/UVH-26-{method}-{split}.json",
            sha256(train) if (split, method) == ("Train", "MV") else "1" * 64,
        )
        for split in ("Train", "Val")
        for method in ("MV", "ST")
    ]
    rows += [
        item("UVH-26-Train/data/000/1.png"),
        item("UVH-26-Train/data/001/2.png"),
        item("UVH-26-Val/data/000/3.png"),
    ]
    index, lock = inventory(iter(reversed(rows)))
    assert len(index["images"]) == 3 and len(lock["assets"]) == 4
    idx, locked = tmp_path / "index.json", tmp_path / "annotations-lock.json"
    write(idx, index)
    write(locked, lock)
    rights = {
        "research_use": "authorized",
        "revision": REVISION,
        "reference": "test-only",
        "reviewed_by": "pytest",
        "authorized_basenames": ["2.png"],
    }
    with pytest.raises(ValueError, match="research-use grant"):
        uvh_plan(
            idx,
            sha256(idx),
            locked,
            train,
            {**rights, "research_use": "pending"},
            tmp_path / "bad",
            "D1",
            1,
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        uvh_plan(idx, "0" * 64, locked, train, rights, tmp_path / "bad", "D1", 1)
    report = uvh_plan(idx, sha256(idx), locked, train, rights, tmp_path / "d1", "D1", 1)
    assert (
        report["target"] == 2000
        and report["selected_images"] == 1
        and not report["camera_disjoint"]
    )
    subset = tmp_path / "d1" / "annotations.json"
    assert read_json(subset)["annotations"][0]["id"] == 2
    assert sha256(subset) == report["annotation_subset_sha256"]
    assert subset.stat().st_size == report["annotation_subset_bytes"]
    assert read_json(tmp_path / "d1" / "images.acquisition.json")["assets"][0]["file"].endswith(
        "/2.png"
    )


def test_tier_rank_represents_rare_classes_and_sizes_deterministically() -> None:
    payload = {
        "images": [{"id": i, "file_name": str(i), "width": 200, "height": 200} for i in range(20)],
        "categories": [{"id": i} for i in range(1, 5)],
        "annotations": [
            {
                "image_id": i,
                "category_id": 2 if i < 17 else 3,
                "bbox": [0, 0, 110 if i == 19 else 30, 110 if i == 19 else 30],
            }
            for i in range(20)
        ],
    }
    rank, _ = ranked_images(payload, 73)
    assert rank[0] == 19 and len(set(rank)) == 20
    assert len([iid for iid in rank[:3] if iid >= 17]) == 2
    assert ranked_images(payload, 73)[0] == rank


def test_preflight_rejects_missing_authorization_without_starting_training(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    freeze(tmp_path, spec, tmp_path / "freeze")
    lock = tmp_path / "freeze" / "lock.json"
    path = tmp_path / "config.json"
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"fixture")
    config = {
        **vars(fixture_config(lock)),
        **NANO_PROFILE,
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_rights_reference": "fixture",
    }
    write(path, config)
    rights = tmp_path / "rights.json"
    grant = {
        "research_use": "pending",
        "reference": "fixture",
        "reviewed_by": "pytest",
        "dataset_lock_sha256": sha256(lock),
        "checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(path),
    }
    write(rights, grant)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        profile_preflight(path, "0" * 64, lock, tmp_path, checkpoint, rights, tmp_path)
    with pytest.raises(ValueError, match="research authorization"):
        profile_preflight(path, sha256(path), lock, tmp_path, checkpoint, rights, tmp_path)
    write(rights, {**grant, "research_use": "authorized"})
    with pytest.raises(ValueError, match="real authorized development"):
        profile_preflight(path, sha256(path), lock, tmp_path, checkpoint, rights, tmp_path)


def test_cost_projection_requires_real_profile_measurements() -> None:
    receipt = {
        "synthetic": True,
        "config": NANO_PROFILE,
        "history": [{"training_images_per_s": 8.0, "validation_s": 40.0}],
    }
    with pytest.raises(ValueError, match="measured real run"):
        estimate_cost(receipt, 1000, 2, 3.0, 60, 30.0, 1.0)
    result = estimate_cost({**receipt, "synthetic": False}, 1000, 2, 3.0, 60, 30.0, 1.0)
    assert result["projected_seconds"] == 360 and result["estimated_total"] == 1.3


def test_competition_cli_import_does_not_load_research_stack() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import qorgau.cli, sys; assert not any(x in sys.modules for x in "
            "('torch','pycocotools','trackeval','qorgau.research'))",
        ],
        check=True,
    )


@pytest.mark.real_model
def test_e0_scores_historical_graphs_on_validation_only(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    repo = Path(__file__).resolve().parents[2]
    models = read_json(repo / "models" / "manifest.json")["models"]
    if not all((repo / model["file"]).is_file() for model in models):
        pytest.skip("Historical graphs must be provisioned locally")
    spec, _ = fixture(tmp_path)
    freeze(tmp_path, spec, tmp_path / "freeze")
    lock = tmp_path / "freeze" / "lock.json"
    lock.with_name("test.json").unlink()
    (tmp_path / "6.png").unlink()
    report = evaluate_baseline(
        {
            "version": 1,
            "models": [model["name"] for model in models],
            "threads": 2,
            "nms_iou": 0.65,
            "operating_score": 0.25,
        },
        repo,
        lock,
        sha256(lock),
        tmp_path,
        0,
        7,
    )
    assert len(report["models"]) == 4
    assert all(
        item["partition"] == "validation" and item["synthetic"]
        for item in report["models"].values()
    )
