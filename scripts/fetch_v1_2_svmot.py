"""Fetch bounded V1.2 scene windows without inspecting held-out labels."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_v1_svmot import PROTOCOL, RECORD, ROOT, SCENE_FILES, RemoteZip, extract, private_root

WINDOWS = {
    "development": {"scene_01": "seq_01_evening", "scene_02": "seq_04_morning"},
    "evaluation": {"scene_03": "seq_13_evening"},
}
COUNT = 192
LOCK = ROOT / "reports/v1_2-candidate-lock.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=WINDOWS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-development", type=Path)
    args = parser.parse_args()
    if args.split == "evaluation":
        if args.reuse_development:
            parser.error("evaluation cannot reuse development files")
        committed = subprocess.check_output(
            ["git", "show", f"HEAD:{LOCK.relative_to(ROOT).as_posix()}"], cwd=ROOT
        )
        if committed != LOCK.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("candidate lock must be committed before fresh access")
    root = private_root(args.output)
    root.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    with urllib.request.urlopen(RECORD + "by_scene.json", timeout=20) as response:
        data = response.read(12_001)
    if hashlib.sha256(data).hexdigest() != protocol["scene_split_publisher_sha256"]:
        raise ValueError("scene split SHA-256 mismatch")
    catalog = json.loads(data)
    wanted = {"classes.txt"}
    for scene, seq in WINDOWS[args.split].items():
        if (
            scene not in catalog["recommended_split"]["train"]
            or seq not in catalog["scene_to_sequences"][scene]
        ):
            raise ValueError("unexpected publisher scene assignment")
        prefix = f"data/{seq}/"
        wanted.update(prefix + name for name in SCENE_FILES)
        wanted.update(f"{prefix}img/{n:04}.jpg" for n in range(1, COUNT + 1))
    budget = (
        (255_000_000 if args.reuse_development else 300_000_000)
        if args.split == "development"
        else 195_000_000
    )
    remote = RemoteZip(protocol["archive_bytes"], budget)
    with zipfile.ZipFile(remote) as archive:
        entries = sorted(archive.infolist(), key=lambda row: row.header_offset)
        ends = [row.header_offset for row in entries[1:]] + [archive.start_dir]
    selection = [
        (row, end) for row, end in zip(entries, ends, strict=True) if row.filename in wanted
    ]
    planned = sum(end - row.header_offset for row, end in selection)
    if {row.filename for row, _ in selection} != wanted or len(selection) != len(wanted):
        raise ValueError("archive selection invalid")
    if args.reuse_development:
        previous = private_root(args.reuse_development)
        hashes = json.loads((previous / "manifest.json").read_text())["member_sha256"]
        for name in wanted & set(hashes):
            target = root / name
            if target.exists():
                continue
            member = (previous / name).read_bytes()
            if hashlib.sha256(member).hexdigest() != hashes[name]:
                raise ValueError("cached development input hash mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(member)
    remaining = sum(
        end - row.header_offset for row, end in selection if not (root / row.filename).is_file()
    )
    if remaining + remote.transferred > budget or any(
        row.file_size > 8_000_000 for row, _ in selection
    ):
        raise ValueError(f"range budget exceeded: {remaining:,} remaining bytes")
    with ThreadPoolExecutor(max_workers=4) as pool:
        members = dict(pool.map(lambda item: extract(remote, *item, root), selection))
    manifest = {"member_sha256": members, "selected_archive_bytes": planned, "split": args.split}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(
        f"{args.split}: {len(members)} verified members, {remote.transferred:,} bytes transferred."
    )


if __name__ == "__main__":
    main()
