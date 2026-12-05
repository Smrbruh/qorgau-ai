from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from qorgau.research.augmentation import Augmentation
from qorgau.research.data import freeze, load_partition
from qorgau.research.experiment import Experiment, training_rows
from qorgau.research.io import read_json, sha256
from qorgau.research.profile import NANO_PROFILE, verified_profile_media

from .test_v3_research import fixture, fixture_config, write


def test_freeze_checks_acquisition_and_annotation_bytes(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    lock = tmp_path / "images.acquisition.json"
    files = [tmp_path / f"{i}.png" for i in range(1, 7)]
    write(
        lock,
        {
            "version": 1,
            "assets": [
                {"file": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in files
            ],
        },
    )
    source = spec["sources"][0]
    source.update(
        acquisition_lock=lock.name,
        acquisition_lock_sha256=sha256(lock),
        annotations_sha256=sha256(tmp_path / "labels.json"),
    )
    receipt = freeze(tmp_path, spec, tmp_path / "freeze")
    assert receipt["sources"][0]["inputs"][lock.name] == sha256(lock)
    assert receipt["partitions"]["train"]["class_size_counts"]["car"]["small"] == 3
    assert receipt["partitions"]["train"]["images_with_small_objects"] == 3
    data = files[0].read_bytes()
    files[0].write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="Image SHA-256 changed"):
        freeze(tmp_path, spec, tmp_path / "modified-image")
    source["annotations_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch.*labels.json"):
        freeze(tmp_path, spec, tmp_path / "modified-labels")


def test_profile_media_matches_runner_without_entire_train_or_test(tmp_path: Path) -> None:
    spec, _ = fixture(tmp_path)
    freeze(tmp_path, spec, tmp_path / "frozen")
    lock = tmp_path / "frozen" / "lock.json"
    config = replace(fixture_config(lock), max_train_images=2)
    train = load_partition(lock, sha256(lock), "train")
    validation = load_partition(lock, sha256(lock), "validation")
    selected = training_rows(train, config)
    omitted = {row["file_name"] for row in train["images"]} - {row["file_name"] for row in selected}
    for name in omitted | {"6.png"}:
        (tmp_path / name).unlink()
    lock.with_name("test.json").unlink()
    actual, media, names = verified_profile_media(train, validation, config, tmp_path)
    assert actual == selected and media["train"]["images"] == 2
    assert media["train"]["frozen_images"] == 3 and media["validation"]["images"] == 2
    assert not (set(names) & (omitted | {"6.png"}))
    assert len(names) == 4 and sum(row["bytes"] for row in media.values()) == sum(
        (tmp_path / name).stat().st_size for name in names
    )
    (tmp_path / selected[0]["file_name"]).unlink()
    with pytest.raises(FileNotFoundError):
        verified_profile_media(train, validation, config, tmp_path)


def test_checked_in_profiles_and_ablation_templates_remain_controlled() -> None:
    base = Path(__file__).resolve().parents[2] / "research"
    replacements = {
        "dataset_lock_sha256": "0" * 64,
        "checkpoint_sha256": "1" * 64,
        "checkpoint_rights_reference": "test fixture",
    }
    template = read_json(base / "v3/configs/yolox-nano-profile.json")
    config = Experiment(**(template | replacements))
    assert all(getattr(config, key) == value for key, value in NANO_PROFILE.items())
    v31 = base / "v3.1/configs"
    controlled = None
    for i, (architecture, size) in enumerate(
        (("yolox-nano", 416), ("yolox-nano", 640), ("yolox-tiny", 640), ("yolox-s", 640)), 1
    ):
        experiment = Experiment(**(read_json(v31 / f"E{i}.json") | replacements))
        assert (experiment.architecture, experiment.size) == (architecture, size)
        remaining = {
            key: value
            for key, value in vars(experiment).items()
            if key not in {"architecture", "size"}
        }
        if controlled is None:
            controlled = remaining
        assert remaining == controlled
    for settings in read_json(v31 / "augmentation-ablations.json")[
        "augmentation_overrides"
    ].values():
        Augmentation(**settings)
