"""Model manifest integrity, missing-weight errors and atomic downloads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from qorgau.models import (
    ModelError,
    ModelIntegrityError,
    ModelManifestEntry,
    ModelNotAvailableError,
    compute_sha256,
    download_model,
    entry_by_name,
    load_manifest,
    verify_model_file,
)

PAYLOAD = b"fake-onnx-bytes-for-integrity-tests" * 10


def make_entry(
    tmp_path: Path, payload: bytes = PAYLOAD, *, url: str | None = None, sha: str | None = None
) -> ModelManifestEntry:
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    return ModelManifestEntry(
        name="unit_model",
        version="1.0-test",
        file="unit_model.onnx",
        url=url or source.as_uri(),
        license="Apache-2.0",
        license_url="https://example.invalid/license",
        sha256=sha or hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        backend="onnxruntime",
        input_size=(416, 416),
        class_mapping="coco80-yolox",
        source_project="https://example.invalid/project",
        checksum_provenance="test fixture",
    )


def test_repository_manifest_is_valid_and_complete():
    entries = load_manifest()
    assert "yolox_nano" in entries
    entry = entries["yolox_nano"]
    assert entry.license == "Apache-2.0"
    assert entry.backend == "onnxruntime"
    assert entry.input_size == (416, 416)
    assert len(entry.sha256) == 64
    assert entry.url.startswith("https://")
    assert "Megvii-BaseDetection/YOLOX" in entry.source_project
    assert entry.checksum_provenance  # provenance must be recorded


def test_manifest_rejects_missing_fields(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [{"name": "broken"}]}), encoding="utf-8")
    with pytest.raises(ModelError, match="missing required field"):
        load_manifest(manifest)


def test_manifest_rejects_bad_checksum_format(tmp_path):
    manifest = tmp_path / "manifest.json"
    payload = {
        "models": [
            {
                "name": "m",
                "version": "1",
                "file": "m.onnx",
                "url": "https://x/m.onnx",
                "license": "Apache-2.0",
                "license_url": "https://x",
                "sha256": "nothex",
                "size_bytes": 1,
                "backend": "onnxruntime",
                "input_size": [416, 416],
                "class_mapping": "coco80-yolox",
                "source_project": "https://x",
                "checksum_provenance": "recorded",
            }
        ]
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ModelError, match="sha256"):
        load_manifest(manifest)


def test_entry_by_name_reports_available_models():
    with pytest.raises(ModelError, match="available: .*yolox_nano"):
        entry_by_name("does_not_exist")


def test_verify_model_file_accepts_matching_checksum(tmp_path):
    entry = make_entry(tmp_path)
    target = tmp_path / entry.file
    target.write_bytes(PAYLOAD)
    assert verify_model_file(target, entry) == entry.sha256


def test_verify_model_file_rejects_corruption(tmp_path):
    entry = make_entry(tmp_path)
    target = tmp_path / entry.file
    target.write_bytes(b"tampered" * 20)
    with pytest.raises(ModelIntegrityError) as excinfo:
        verify_model_file(target, entry)
    assert "SHA-256 mismatch" in str(excinfo.value)
    assert "download_models.py" in str(excinfo.value)


def test_missing_weights_error_tells_the_operator_what_to_run(tmp_path):
    entry = make_entry(tmp_path)
    with pytest.raises(ModelNotAvailableError) as excinfo:
        verify_model_file(tmp_path / "absent.onnx", entry)
    message = str(excinfo.value)
    assert "not found" in message
    assert "download_models.py" in message
    assert "never downloads" in message


def test_download_places_a_verified_file_and_cleans_up_temp(tmp_path):
    entry = make_entry(tmp_path)
    dest = tmp_path / "models"
    target = download_model(entry, dest)
    assert target.is_file()
    assert compute_sha256(target) == entry.sha256
    leftovers = [p for p in dest.iterdir() if p.suffix == ".part"]
    assert leftovers == []


def test_download_refuses_to_overwrite_without_force(tmp_path):
    entry = make_entry(tmp_path)
    dest = tmp_path / "models"
    target = download_model(entry, dest)
    target.write_bytes(b"corrupted later")
    with pytest.raises(ModelIntegrityError, match="Refusing to overwrite"):
        download_model(entry, dest)
    assert download_model(entry, dest, force=True).is_file()


def test_download_discards_a_payload_that_fails_verification(tmp_path):
    entry = make_entry(tmp_path, sha="0" * 64)
    dest = tmp_path / "models"
    with pytest.raises(ModelIntegrityError, match="nothing was installed"):
        download_model(entry, dest)
    assert not (dest / entry.filename).exists()


def test_bad_url_reports_network_error(tmp_path):
    entry = make_entry(tmp_path, url="https://127.0.0.1:1/definitely-not-there.onnx")
    with pytest.raises(ModelError, match="download failed"):
        download_model(entry, tmp_path / "models", timeout_s=2.0)
