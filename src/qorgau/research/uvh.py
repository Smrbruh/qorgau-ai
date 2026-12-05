"""Publisher metadata inventory and deterministic UVH-26 development tiers."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from qorgau.research.adapters import CLASS_IDS, UVH
from qorgau.research.io import canonical, fingerprint, publish, read_json, require_digest, sha256
from qorgau.training.metrics import size_bucket

REVISION = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
PUBLISHER = "https://huggingface.co/datasets/iisc-aim/UVH-26"
TREE = f"https://huggingface.co/api/datasets/iisc-aim/UVH-26/tree/{REVISION}"
TIERS = {"D1": 2000, "D2": 10000, "D3": None}


def publisher_rows() -> Iterator[dict]:
    """Read paginated tree metadata only. No dataset asset URLs are opened."""
    for partition in ("Train", "Val"):
        url = f"{TREE}/UVH-26-{partition}?recursive=true&limit=1000"
        seen = set()
        while url:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "huggingface.co"
                or not parsed.path.startswith(urlsplit(TREE).path + "/")
                or url in seen
            ):
                raise ValueError("Invalid or repeated UVH publisher pagination URL")
            seen.add(url)
            with urlopen(
                Request(url, headers={"Accept": "application/json"}), timeout=45
            ) as response:
                if urlsplit(response.geturl()).netloc != "huggingface.co":
                    raise ValueError("Unexpected publisher metadata redirect")
                page = response.read(4_000_001)
                if len(page) > 4_000_000:
                    raise ValueError("Publisher metadata page exceeded its byte limit")
                yield from json.loads(page)
                link = re.search(r'<([^>]+)>\s*;\s*rel="next"', response.headers.get("Link", ""))
                url = link.group(1) if link else None


def inventory(rows: Iterator[dict]) -> tuple[dict, dict]:
    assets: dict[str, dict] = {}
    names = set()
    for row in rows:
        path = row["path"]
        if row["type"] != "file" or not (
            re.fullmatch(r"UVH-26-(Train|Val)/data/[0-9]+/[^/]+\.(png|jpg|jpeg)", path)
            or re.fullmatch(r"UVH-26-(Train|Val)/UVH-26-(MV|ST)-(Train|Val)\.json", path)
        ):
            continue
        digest, size = row.get("lfs", {}).get("oid", ""), row["size"]
        name = PurePosixPath(path).name
        if not re.fullmatch("[a-f0-9]{64}", digest) or row["lfs"]["size"] != size or size < 1:
            raise ValueError(f"No trustworthy LFS payload metadata for {path}")
        if path in assets or name in names:
            raise ValueError(f"Duplicate UVH publisher path or basename: {path}")
        names.add(name)
        assets[path] = {
            "file": path,
            "size_bytes": size,
            "sha256": digest,
            "git_blob": row["oid"],
            "xet_hash": row.get("xetHash"),
            "revision": REVISION,
            "url": f"{PUBLISHER}/resolve/{REVISION}/{quote(path)}",
        }
    annotation_paths = {
        f"UVH-26-{split}/UVH-26-{method}-{split}.json"
        for split in ("Train", "Val")
        for method in ("MV", "ST")
    }
    if not annotation_paths.issubset(assets):
        raise ValueError("Expected all four publisher annotation assets")
    annotations = {key: assets[key] for key in sorted(annotation_paths)}
    images = [assets[key] for key in sorted(assets.keys() - annotation_paths)]
    if any(
        not any(row["file"].startswith(f"UVH-26-{split}/") for row in images)
        for split in ("Train", "Val")
    ):
        raise ValueError("Inventory must include image assets from both publisher partitions")
    return (
        {"version": 1, "revision": REVISION, "publisher": PUBLISHER, "images": images},
        {
            "version": 1,
            "assets": [{**row, "rights_reference": PUBLISHER} for row in annotations.values()],
        },
    )


def build_inventory(output: Path) -> dict:
    index, annotations = inventory(publisher_rows())
    output.mkdir(parents=True, exist_ok=False)
    publish(output / "uvh-images.json", canonical(index))
    publish(output / "uvh-annotations.acquisition.json", canonical(annotations))
    stats = {}
    for name in ("Train", "Val"):
        rows = [row for row in index["images"] if row["file"].startswith(f"UVH-26-{name}/")]
        stats[name] = {"images": len(rows), "bytes": sum(row["size_bytes"] for row in rows)}
    return {
        "revision": REVISION,
        "images_index_sha256": sha256(output / "uvh-images.json"),
        "annotation_lock_sha256": sha256(output / "uvh-annotations.acquisition.json"),
        "partitions": stats,
        "image_payloads_downloaded": 0,
    }


def ranked_images(
    payload: dict, seed: int, *, source_labels: bool = False
) -> tuple[list[int], dict]:
    """Cycle rare class/size strata first, giving each image just one ranking slot."""
    images = {row["id"]: row for row in payload["images"]}
    mapping = {
        row["id"]: CLASS_IDS.get(UVH.get(row["name"], "")) if source_labels else row["id"]
        for row in payload["categories"]
    }
    strata: dict[int, set[tuple[int, str]]] = defaultdict(set)
    for annotation in payload["annotations"]:
        iid = annotation["image_id"]
        cid = mapping[annotation["category_id"]]
        x, y, w, h = map(float, annotation["bbox"])
        image = images.get(iid)
        if image is None:
            if source_labels:
                continue  # The authorization filter narrowed the eligible image set.
            raise ValueError("Frozen training contains an orphan annotation")
        if (
            cid is None
            or annotation.get("iscrowd")
            or annotation.get("ignore")
            or not all(map(math.isfinite, (x, y, w, h)))
            or w <= 0
            or h <= 0
        ):
            continue
        box = (max(0, x), max(0, y), min(image["width"], x + w), min(image["height"], y + h))
        if box[2] > box[0] and box[3] > box[1]:
            strata[iid].add((cid, size_bucket(box)))
    support = Counter(tag for tags in strata.values() for tag in tags)
    ordered = sorted(images, key=lambda iid: fingerprint([seed, images[iid]["file_name"]]))
    queues: dict[tuple[int, str], deque[int]] = defaultdict(deque)
    for iid in ordered:
        key = (
            min(strata[iid], key=lambda tag: (support[tag], tag))
            if strata[iid]
            else (0, "background")
        )
        queues[key].append(iid)
    rank = []
    keys = sorted(queues, key=lambda tag: (tag[0] == 0, len(queues[tag]), tag))
    while keys:
        for key in keys:
            rank.append(queues[key].popleft())
        keys = [key for key in keys if queues[key]]
    return rank, strata


def uvh_plan(
    index_path: Path,
    index_digest: str,
    annotation_lock: Path,
    annotations: Path,
    rights: dict,
    output: Path,
    tier: str,
    seed: int,
) -> dict:
    """Plan an explicitly scoped selective train acquisition without opening image URLs."""
    if (
        rights.get("research_use") != "authorized"
        or rights.get("revision") != REVISION
        or any(
            not isinstance(rights.get(key), str)
            or not rights[key].strip()
            or rights[key].startswith("SET_")
            for key in ("reference", "reviewed_by")
        )
        or tier not in TIERS
    ):
        raise ValueError("A documented research-use grant for this revision is required")
    require_digest(index_path, index_digest)
    index = read_json(index_path)
    if index["revision"] != REVISION or index["publisher"] != PUBLISHER:
        raise ValueError("Use the pinned UVH publisher image index")
    expected_name = "UVH-26-Train/UVH-26-MV-Train.json"
    publisher_lock = read_json(annotation_lock)
    asset = next((item for item in publisher_lock["assets"] if item["file"] == expected_name), None)
    if not asset or asset["revision"] != REVISION:
        raise ValueError("Use the pinned majority-vote training annotation lock")
    require_digest(annotations, asset["sha256"])
    source = read_json(annotations)
    train_assets = {
        PurePosixPath(row["file"]).name: row
        for row in index["images"]
        if row["file"].startswith("UVH-26-Train/data/")
    }
    authorized = rights.get("authorized_basenames")
    if authorized is not None and (
        not isinstance(authorized, list)
        or not authorized
        or any(name not in train_assets for name in authorized)
    ):
        raise ValueError("The approval allowlist must name publisher training basenames")
    if authorized is None and rights.get("authorized_scope") != "publisher-train-images":
        raise ValueError(
            "Specify an authorized basename allowlist or documented publisher-train scope"
        )
    names = set(authorized) if authorized is not None else set(train_assets)
    images = [row for row in source["images"] if row["file_name"] in names]
    if not images:
        raise ValueError(
            "No authorized image joins matched training annotations to publisher assets"
        )
    if len({row["id"] for row in images}) != len(images) or len(
        {row["file_name"] for row in images}
    ) != len(images):
        raise ValueError("Duplicate image IDs or basenames in publisher annotations")
    rank, tags = ranked_images({**source, "images": images}, seed, source_labels=True)
    ids = set(rank[: TIERS[tier]])
    selected = [row for row in images if row["id"] in ids]
    lock = {
        "version": 1,
        "assets": [
            {**train_assets[row["file_name"]], "rights_reference": rights["reference"]}
            for row in selected
        ],
    }
    selected_counts = Counter(tag for iid in ids for tag in tags.get(iid, ()))
    subset = {
        **source,
        "images": selected,
        "annotations": [row for row in source["annotations"] if row["image_id"] in ids],
    }
    report = {
        "revision": REVISION,
        "tier": tier,
        "target": TIERS[tier],
        "eligible_images": len(images),
        "selected_images": len(selected),
        "selected_bytes": sum(row["size_bytes"] for row in lock["assets"]),
        "seed": seed,
        "annotation_sha256": asset["sha256"],
        "image_index_sha256": sha256(index_path),
        "images_per_class_size": {
            f"{cid}/{size}": count for (cid, size), count in sorted(selected_counts.items())
        },
        "role": "train",
        "camera_disjoint": False,
        "rights_reference": rights["reference"],
        "acquisition_sha256": fingerprint(lock),
        "annotation_subset_sha256": fingerprint(subset),
        "annotation_subset_bytes": len(canonical(subset)),
    }
    output.mkdir(parents=True, exist_ok=False)
    publish(output / "annotations.json", canonical(subset))
    publish(output / "images.acquisition.json", canonical(lock))
    publish(output / "tier.json", canonical(report))
    return report
