"""Fetch the bounded V1.1 development and longer diagnostic windows."""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_v1_svmot import PROTOCOL, RECORD, SCENE_FILES, RemoteZip, extract, private_root

WINDOWS = {
    "seq_01_evening": ("scene_01", "train", 1, 48),
    "seq_04_morning": ("scene_02", "train", 1, 48),
    "seq_26_evening": ("scene_06", "test", 121, 240),
}
BUDGET = 180_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = private_root(parser.parse_args().output)
    root.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    with urllib.request.urlopen(RECORD + "by_scene.json", timeout=25) as response:
        data = response.read(12_001)
    if hashlib.sha256(data).hexdigest() != protocol["scene_split_publisher_sha256"]:
        raise ValueError("scene split digest mismatch")
    split = json.loads(data)
    names = {"classes.txt"}
    for seq, (scene, role, start, stop) in WINDOWS.items():
        if (
            scene not in split["recommended_split"][role]
            or seq not in split["scene_to_sequences"][scene]
        ):
            raise ValueError("unexpected scene assignment")
        prefix = f"data/{seq}/"
        if role == "train":
            names.update(prefix + name for name in SCENE_FILES)
        names.update(f"{prefix}img/{i:04}.jpg" for i in range(start, stop + 1))
    remote = RemoteZip(protocol["archive_bytes"], BUDGET)
    with zipfile.ZipFile(remote) as archive:
        entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
        ends = [entry.header_offset for entry in entries[1:]] + [archive.start_dir]
    wanted = [(e, end) for e, end in zip(entries, ends, strict=True) if e.filename in names]
    planned = sum(end - e.header_offset for e, end in wanted)
    if len(wanted) != len(names) or {e.filename for e, _ in wanted} != names:
        raise ValueError("missing or duplicate selected archive members")
    if planned + remote.transferred > BUDGET or any(e.file_size > 8_000_000 for e, _ in wanted):
        raise ValueError("selected windows exceed the bounded download")
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(lambda item: extract(remote, *item, root), wanted))
    manifest = {"member_sha256": hashes, "selected_archive_bytes": planned}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"{len(hashes)} members, {planned:,} selected ZIP bytes.")


if __name__ == "__main__":
    main()
