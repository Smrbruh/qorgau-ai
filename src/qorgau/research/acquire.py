"""Explicit, checksum-pinned research downloads with resumable partial files."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from qorgau.research.io import local_file, require_digest, sha256


def acquire(spec: dict, root: Path, approved: bool) -> list[Path]:
    if not approved:
        raise ValueError("Dataset acquisition requires explicit approval before using --approved")
    if spec.get("version") != 1 or not spec.get("assets"):
        raise ValueError("Provide a version 1 acquisition lock with pinned assets")
    entries = []
    for asset in spec["assets"]:
        url = urlsplit(asset["url"])
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or not re.fullmatch("[a-f0-9]{64}", asset["sha256"])
            or type(asset["size_bytes"]) is not int
            or asset["size_bytes"] < 1
            or not asset.get("revision")
            or not asset.get("rights_reference")
        ):
            raise ValueError(
                "Each asset needs a revision, rights reference, HTTPS URL, size and SHA-256"
            )
        entries.append((asset, local_file(root, asset["file"])))
    if len({target for _, target in entries}) != len(entries):
        raise ValueError("Acquisition lock contains duplicate destinations")
    return [_download(asset, target) for asset, target in entries]


def _download(asset: dict, target: Path) -> Path:
    import os

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part")
    mutex = target.with_name(f"{target.name}.download.lock")
    with mutex.open("x"):
        pass
    try:
        expected, size = asset["sha256"], asset["size_bytes"]
        if target.exists():
            require_digest(target, expected)
            if target.stat().st_size != size:
                raise ValueError(f"{target}: recorded byte count disagrees with verified content")
            return target
        offset = part.stat().st_size if part.exists() else 0
        if offset > size or (offset == size and sha256(part) != expected):
            raise ValueError(f"Invalid partial file {part}. Move it aside before retrying.")
        if offset < size:
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urlopen(Request(asset["url"], headers=headers), timeout=60) as response:
                if urlsplit(response.geturl()).scheme != "https":
                    raise ValueError("Dataset download redirected outside HTTPS")
                if response.status == 206:
                    expected_range = f"bytes {offset}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected_range:
                        raise ValueError("Download server returned a mismatched Content-Range")
                    mode = "ab"
                elif response.status == 200:
                    mode, offset = "wb", 0
                else:
                    raise ValueError(f"Unexpected download status {response.status}")
                with part.open(mode) as stream:
                    while block := response.read(min(1 << 20, size - offset + 1)):
                        offset += len(block)
                        if offset > size:
                            raise ValueError(
                                f"{target}: server returned more than the pinned byte count"
                            )
                        stream.write(block)
        if part.stat().st_size != size:
            raise ValueError(
                f"Incomplete download {part}. Rerun the same acquisition lock to resume."
            )
        require_digest(part, expected)
        os.link(part, target)
        part.unlink()
        return target
    finally:
        mutex.unlink()
