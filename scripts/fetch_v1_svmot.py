"""Fetch only the frozen noncommercial research subset from the public Zenodo ZIP."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "reports/v1-evaluation-protocol.json"
RECORD = "https://zenodo.org/records/19468203/files/"
ARCHIVE = RECORD + "svmot_data_v1.0.zip?download=1"
SCENE_FILES = ("gt/gt.txt", "occlusion.json", "seqinfo.ini", "roi_mask.png")


class RemoteZip(io.RawIOBase):
    """Read exact byte spans and decline a full-archive response."""

    def __init__(self, size: int, budget: int) -> None:
        self.size = size
        self.budget = budget
        self.transferred = 0
        self.lock = threading.Lock()
        self.pos = 0
        self.next_request = self.resume_at = 0.0

    def pace(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                wait = max(self.next_request, self.resume_at) - now
                if wait <= 0:
                    self.next_request = now + 0.85
                    return
            time.sleep(wait)

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, length: int = -1) -> bytes:
        end = self.size if length < 0 else min(self.pos + length, self.size)
        data = self.span(self.pos, end) if end > self.pos else b""
        self.pos = end
        return data

    def span(self, start: int, end: int) -> bytes:
        length = end - start
        if not 0 <= start < end <= self.size or length > 12_000_000:
            raise ValueError("range outside configured bounds")
        span = f"{start}-{end - 1}"
        request = urllib.request.Request(
            ARCHIVE + "&span=" + span, headers={"Range": f"bytes={span}"}
        )
        for attempt in range(3):
            self.pace()
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers["Content-Range"] != (
                        f"bytes {span}/{self.size}"
                    ):
                        raise ValueError("server did not honor the exact requested range")
                    with self.lock:
                        if self.transferred + length > self.budget:
                            raise ValueError("download budget exhausted")
                        self.transferred += length
                    data = response.read(length + 1)
                    if len(data) != length:
                        raise OSError("short archive range")
                    return data
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    retry = exc.headers.get("Retry-After", "")
                    delay = float(retry) if retry.isdigit() else 60.0
                    if retry and not retry.isdigit():
                        with suppress(ValueError):
                            delay = parsedate_to_datetime(retry).timestamp() - time.time()
                    with self.lock:
                        self.resume_at = max(self.resume_at, time.monotonic() + max(1, delay))
                    if delay > 120 or attempt == 2:
                        raise
                elif exc.code < 500 or attempt == 2:
                    raise
                else:
                    time.sleep(attempt + 1)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise AssertionError("retry loop exhausted")


def private_root(path: Path) -> Path:
    path = path.resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("keep raw data outside the Git checkout")
    return path


def extract(remote: RemoteZip, entry: zipfile.ZipInfo, end: int, root: Path) -> tuple[str, str]:
    target = root / entry.filename
    if target.is_file():
        data = target.read_bytes()
    else:
        blob = remote.span(entry.header_offset, end)
        signature, *_, name_len, extra_len = struct.unpack_from("<4s5H3I2H", blob)
        at = 30 + name_len + extra_len
        if signature != b"PK\x03\x04" or at + entry.compress_size > len(blob):
            raise ValueError(f"invalid member header: {entry.filename}")
        payload = blob[at : at + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            decoder = zlib.decompressobj(-15)
            data = decoder.decompress(payload, entry.file_size + 1)
            if not decoder.eof:
                raise ValueError(f"invalid or oversized deflate stream: {entry.filename}")
        elif entry.compress_type == zipfile.ZIP_STORED:
            data = payload
        else:
            raise ValueError(f"unsupported ZIP method: {entry.filename}")
    if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise ValueError(f"published ZIP CRC or length mismatch: {entry.filename}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_suffix(target.suffix + ".part")
        staged.write_bytes(data)
        staged.replace(target)
    return entry.filename, hashlib.sha256(data).hexdigest()


def fetch(root: Path, jobs: int) -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    root = private_root(root)
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD + "by_scene.json", timeout=20) as response:
        splits = response.read(12_001)
    if hashlib.sha256(splits).hexdigest() != protocol["scene_split_publisher_sha256"]:
        raise ValueError("published scene metadata SHA-256 mismatch")
    catalog = json.loads(splits)
    if set(protocol["evaluation"]) != set(catalog["recommended_split"]["test"]) or any(
        catalog["scene_to_sequences"][scene][0] != sequence
        for scene, sequence in protocol["evaluation"].items()
    ):
        raise ValueError("frozen selection no longer matches the publisher split")
    remote = RemoteZip(protocol["archive_bytes"], protocol["transfer_budget_bytes"])
    wanted = {"classes.txt"}
    for sequence in protocol["evaluation"].values():
        prefix = f"data/{sequence}/"
        wanted.update(prefix + name for name in SCENE_FILES)
        wanted.update(
            f"{prefix}img/{frame:04}.jpg"
            for frame in range(1, protocol["frame_count_per_sequence"] + 1)
        )
    with zipfile.ZipFile(remote) as archive:
        directory = sorted(archive.infolist(), key=lambda row: row.header_offset)
        stops = [entry.header_offset for entry in directory[1:]] + [archive.start_dir]
        selection = [
            (entry, end)
            for entry, end in zip(directory, stops, strict=True)
            if entry.filename in wanted
        ]
    if {entry.filename for entry, _ in selection} != wanted or len(selection) != len(wanted):
        raise ValueError("archive is missing frozen members or has duplicates")
    if any(entry.file_size > 8_000_000 for entry, _ in selection):
        raise ValueError("unexpected oversized member")
    planned = sum(end - entry.header_offset for entry, end in selection)
    if planned + remote.transferred > remote.budget:
        raise ValueError("selected archive members exceed the frozen byte budget")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        hashes = dict(pool.map(lambda item: extract(remote, *item, root), selection))
    manifest = {"member_sha256": hashes, "selected_archive_bytes": planned}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Verified {len(hashes)} members. Transferred {remote.transferred:,} archive bytes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    fetch(args.output, args.jobs)


if __name__ == "__main__":
    main()
