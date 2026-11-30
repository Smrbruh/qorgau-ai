"""Model registry: manifest parsing, integrity verification and downloads.

The runtime never downloads weights. Acquisition is an explicit operator action
(``scripts/download_models.py`` or ``python -m qorgau models --download`` once
implemented) that verifies the SHA-256 recorded in ``models/manifest.json``
before the file is placed atomically in ``models/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

__all__ = [
    "ModelError",
    "ModelNotAvailableError",
    "ModelIntegrityError",
    "ModelManifestEntry",
    "load_manifest",
    "compute_sha256",
    "verify_model_file",
    "download_model",
    "entry_by_name",
]

DEFAULT_MANIFEST = PROJECT_ROOT / "models" / "manifest.json"
_CHUNK = 1 << 16


class ModelError(RuntimeError):
    """Base class for model registry problems."""


class ModelNotAvailableError(ModelError):
    """Weights are missing (or not usable) and the runtime will not fetch them."""


class ModelIntegrityError(ModelError):
    """Weights are present but their SHA-256 does not match the manifest."""


@dataclass(frozen=True)
class ModelManifestEntry:
    """One verified model artifact as recorded in ``models/manifest.json``."""

    name: str
    version: str
    file: str
    url: str
    license: str
    license_url: str
    sha256: str
    size_bytes: int
    backend: str
    input_size: tuple[int, int]
    class_mapping: str
    source_project: str
    checksum_provenance: str
    notes: str = ""

    @property
    def filename(self) -> str:
        return Path(self.file).name

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "file": self.file,
            "url": self.url,
            "license": self.license,
            "license_url": self.license_url,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "backend": self.backend,
            "input_size": list(self.input_size),
            "class_mapping": self.class_mapping,
            "source_project": self.source_project,
            "checksum_provenance": self.checksum_provenance,
            "notes": self.notes,
        }


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ModelError(f"manifest entry '{context}' is missing required field '{key}'")
    return mapping[key]


def load_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, ModelManifestEntry]:
    """Load and validate the model manifest, returning a name -> entry mapping."""
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST
    if not manifest_path.is_file():
        raise ModelError(f"model manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelError(f"model manifest is not valid JSON ({manifest_path}): {exc}") from exc
    if not isinstance(raw, Mapping) or "models" not in raw:
        raise ModelError(f"manifest must contain a 'models' list: {manifest_path}")
    models = raw["models"]
    if not isinstance(models, list) or not models:
        raise ModelError(f"manifest 'models' must be a non-empty list: {manifest_path}")

    entries: dict[str, ModelManifestEntry] = {}
    for item in models:
        if not isinstance(item, Mapping):
            raise ModelError("each manifest model entry must be a JSON object")
        name = str(_require(item, "name", "<unknown>"))
        input_size = _require(item, "input_size", name)
        if not (isinstance(input_size, list) and len(input_size) == 2):
            raise ModelError(f"manifest entry '{name}': input_size must be [width, height]")
        entry = ModelManifestEntry(
            name=name,
            version=str(_require(item, "version", name)),
            file=str(_require(item, "file", name)),
            url=str(_require(item, "url", name)),
            license=str(_require(item, "license", name)),
            license_url=str(_require(item, "license_url", name)),
            sha256=str(_require(item, "sha256", name)).lower(),
            size_bytes=int(_require(item, "size_bytes", name)),
            backend=str(_require(item, "backend", name)),
            input_size=(int(input_size[0]), int(input_size[1])),
            class_mapping=str(_require(item, "class_mapping", name)),
            source_project=str(_require(item, "source_project", name)),
            checksum_provenance=str(_require(item, "checksum_provenance", name)),
            notes=str(item.get("notes", "")),
        )
        if len(entry.sha256) != 64 or any(c not in "0123456789abcdef" for c in entry.sha256):
            raise ModelError(f"manifest entry '{name}': sha256 must be 64 lowercase hex chars")
        if entry.name in entries:
            raise ModelError(f"duplicate manifest entry '{entry.name}'")
        entries[entry.name] = entry
    return entries


def entry_by_name(
    name: str, manifest_path: str | os.PathLike[str] | None = None
) -> ModelManifestEntry:
    entries = load_manifest(manifest_path)
    if name not in entries:
        raise ModelError(
            f"model '{name}' is not in the manifest; available: {', '.join(sorted(entries))}"
        )
    return entries[name]


def compute_sha256(path: str | os.PathLike[str], chunk_size: int = _CHUNK) -> str:
    """Stream the SHA-256 of a file (no full-file read into memory)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_model_file(path: str | os.PathLike[str], entry: ModelManifestEntry) -> str:
    """Verify a weights file against the manifest; returns the observed SHA-256."""
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelNotAvailableError(
            f"model weights not found: {model_path}\n"
            f"Acquire them explicitly with: python scripts/download_models.py --model {entry.name}\n"
            "The runtime intentionally never downloads weights."
        )
    if model_path.stat().st_size == 0:
        raise ModelIntegrityError(f"model file is empty: {model_path}")
    observed = compute_sha256(model_path)
    if observed != entry.sha256:
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {model_path}\n  expected: {entry.sha256}\n  observed: {observed}\n"
            "The file is corrupt or was replaced. Re-download it explicitly with "
            f"python scripts/download_models.py --model {entry.name} --force"
        )
    if entry.size_bytes and model_path.stat().st_size != entry.size_bytes:
        raise ModelIntegrityError(
            f"size mismatch for {model_path}: expected {entry.size_bytes} bytes, "
            f"observed {model_path.stat().st_size}"
        )
    return observed


def download_model(
    entry: ModelManifestEntry,
    destination_dir: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    timeout_s: float = 120.0,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download, verify and atomically place one model file.

    The download goes to a temporary file in the destination directory, is
    verified against the manifest, and only then moved into place with
    ``os.replace`` so an interrupted run can never leave a partial weight file
    that the runtime would try to load.
    """
    dest_dir = Path(destination_dir) if destination_dir is not None else PROJECT_ROOT / "models"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / entry.filename

    if target.exists() and not force:
        try:
            verify_model_file(target, entry)
        except ModelIntegrityError as exc:
            raise ModelIntegrityError(
                f"{exc}\nRefusing to overwrite an existing file without --force."
            ) from exc
        return target

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{entry.filename}.", suffix=".part", dir=dest_dir)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        request = urllib.request.Request(
            entry.url,
            headers={"User-Agent": "qorgau-ai/0.1 (+https://github.com/Smrbruh/qorgau-ai)"},
        )
        with (
            urllib.request.urlopen(request, timeout=timeout_s) as response,
            open(tmp_path, "wb") as handle,
        ):
            total = int(response.headers.get("Content-Length") or entry.size_bytes or 0)
            received = 0
            while True:
                block = response.read(_CHUNK)
                if not block:
                    break
                handle.write(block)
                received += len(block)
                if progress is not None:
                    progress(received, total)
        digest = compute_sha256(tmp_path)
        if digest != entry.sha256:
            raise ModelIntegrityError(
                f"downloaded file failed SHA-256 verification\n  expected: {entry.sha256}\n"
                f"  observed: {digest}\nThe download was discarded; nothing was installed."
            )
        os.replace(tmp_path, target)
        return target
    except urllib.error.URLError as exc:
        raise ModelError(
            f"download failed for {entry.url}: {exc}. Check network access or fetch the file "
            "manually and verify its SHA-256 against models/manifest.json."
        ) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def iter_manifest_entries(
    path: str | os.PathLike[str] | None = None,
) -> Iterable[ModelManifestEntry]:
    return load_manifest(path).values()
