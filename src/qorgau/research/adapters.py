"""Parse publisher-format annotations without inferring camera identity."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from qorgau.research.io import local_file, read_json
from qorgau.training.yolox_adapter import VEHICLE_CLASSES

CLASS_IDS = {name: index for index, name in enumerate(VEHICLE_CLASSES, 1)}
COCO_DATASETS = {"uvh26", "qorgau-kz", "annotation-pilot", "synthetic"}
UVH = {
    **dict.fromkeys(("Hatchback", "Sedan", "SUV", "MUV", "Van"), "car"),
    "Two-wheeler": "motorcycle",
    "Bus": "bus",
    "Mini-bus": "bus",
    "Truck": "truck",
    "LCV": "truck",
    "Bicycle": "exclude",
    "Three-wheeler": "ignore",
    "Tempo-traveller": "ignore",
    "Other": "ignore",
    "Others": "ignore",
}
DETRAC = {"car": "car", "van": "car", "bus": "bus", "others": "ignore"}
VISDRONE = {
    0: "ignore",
    1: "exclude",
    2: "exclude",
    3: "exclude",
    4: "car",
    5: "car",
    6: "truck",
    7: "ignore",
    8: "ignore",
    9: "bus",
    10: "motorcycle",
    11: "ignore",
}


@dataclass(frozen=True)
class RawBox:
    xywh: tuple[float, ...]
    label: str
    mapped: str
    occlusion: str | None = None
    track_id: int | None = None
    truncation: str | None = None


@dataclass(frozen=True)
class RawImage:
    path: str
    boxes: list[RawBox]
    dimensions: tuple[int, int] | None = None
    sequence: str | None = None
    frame: int | None = None
    video_time_s: float | None = None
    weather: str | None = None


def _unique(rows: list[dict], key: str) -> dict:
    values = {row[key]: row for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"Duplicate source {key} values")
    return values


def coco(
    root: Path, annotations: Path, images: str, *, uvh: bool, payload: dict | None = None
) -> Iterator[RawImage]:
    if payload is None:
        payload = read_json(annotations)
    names = _unique(payload["categories"], "id")
    frames = _unique(payload["images"], "id")
    grouped: dict[int, list[RawBox]] = defaultdict(list)
    mapping = UVH if uvh else dict(zip(CLASS_IDS, CLASS_IDS, strict=True))
    image_root = local_file(root, images)
    shard_paths = {}
    if uvh:
        for path in sorted(image_root.glob("*/*")):
            if path.is_file():
                if path.name in shard_paths:
                    raise ValueError(f"{image_root}: duplicate UVH image basename {path.name}")
                shard_paths[path.name] = path
    for row in _unique(payload["annotations"], "id").values():
        if row["image_id"] not in frames:
            raise ValueError(f"{annotations}: orphan annotation {row['id']}")
        label = names[row["category_id"]]["name"]
        if label not in mapping and not row.get("ignore") and not row.get("iscrowd"):
            raise ValueError(f"{annotations}: unmapped source category {label!r}")
        mapped = "ignore" if row.get("ignore") or row.get("iscrowd") else mapping[label]
        grouped[row["image_id"]].append(
            RawBox(tuple(row["bbox"]), label, mapped, row.get("occlusion"), row.get("track_id"))
        )
    for key, row in sorted(frames.items()):
        name = row["file_name"]
        relative = (Path(images) / name).as_posix()
        if uvh and name in shard_paths:
            relative = shard_paths[name].relative_to(root.resolve()).as_posix()
        yield RawImage(
            local_file(root, relative).relative_to(root.resolve()).as_posix(),
            grouped[key],
            (row["width"], row["height"]),
        )


def _xml_box(element: ET.Element) -> tuple[float, ...]:
    return tuple(float(element.attrib[key]) for key in ("left", "top", "width", "height"))


def detrac(root: Path, annotations: Path, images: str) -> Iterator[RawImage]:
    for path in sorted(annotations.glob("*.xml")):
        seq = ET.parse(path).getroot()
        name = seq.attrib["name"]
        if seq.tag != "sequence" or name != path.stem:
            raise ValueError(f"{path}: expected XML sequence name to match filename")
        ignored = [
            RawBox(_xml_box(box), "ignored_region", "ignore")
            for box in seq.findall("ignored_region/box")
        ]
        weather = seq.find("sequence_attribute")
        for frame in seq.findall("frame"):
            index = int(frame.attrib["num"])
            if index < 1:
                raise ValueError(f"{path}: expected positive 1-based frame number")
            boxes = list(ignored)
            for target in frame.findall("target_list/target"):
                for box, attr in zip(
                    target.findall("box"), target.findall("attribute"), strict=True
                ):
                    label = attr.attrib["vehicle_type"]
                    occluded = target.findall("occlusion/region_overlap")
                    boxes.append(
                        RawBox(
                            _xml_box(box),
                            label,
                            DETRAC[label],
                            "occluded" if occluded else "unknown",
                            int(target.attrib["id"]),
                            attr.get("truncation_ratio"),
                        )
                    )
            relative = (Path(images) / name / f"img{index:05d}.jpg").as_posix()
            yield RawImage(
                relative,
                boxes,
                sequence=name,
                frame=index,
                video_time_s=(index - 1) / 25,
                weather=weather.get("weather") if weather is not None else None,
            )


def visdrone(root: Path, annotations: Path, images: str) -> Iterator[RawImage]:
    image_dir = local_file(root, images)
    for image in sorted(image_dir.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        path = annotations / f"{image.stem}.txt"
        boxes = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            left, top, width, height, score, category, truncation, occlusion = map(
                int, line.strip().rstrip(",").split(",")
            )
            if score not in (0, 1) or occlusion not in (0, 1, 2):
                raise ValueError(f"{path}: unexpected VisDrone DET annotation flags")
            boxes.append(
                RawBox(
                    (left, top, width, height),
                    str(category),
                    VISDRONE[category] if score else "ignore",
                    {0: "clear", 1: "partial", 2: "heavy"}[occlusion],
                    truncation=str(truncation),
                )
            )
        yield RawImage(image.relative_to(root.resolve()).as_posix(), boxes)


def adapt(root: Path, source: dict, *, coco_payload: dict | None = None) -> Iterator[RawImage]:
    kind = source["dataset"]
    annotations = local_file(root, source["annotations"])
    images = source["images"]
    if kind in COCO_DATASETS:
        yield from coco(root, annotations, images, uvh=kind == "uvh26", payload=coco_payload)
    elif kind == "ua-detrac":
        yield from detrac(root, annotations, images)
    elif kind == "visdrone-det":
        yield from visdrone(root, annotations, images)
    else:
        raise ValueError(f"Unknown dataset adapter: {kind}")
