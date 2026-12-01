"""Validate local links, GitHub heading anchors and static showcase assets."""

from __future__ import annotations

import argparse
import html
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "CHANGELOG.md",
    "PROJECT_STATE.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "docs/README.md",
    "docs/architecture.md",
    "docs/competition-research.md",
    "docs/competition-validation.md",
    "docs/control-center.md",
    "docs/defense-notes.md",
    "docs/demo-runbook.md",
    "docs/model-selection.md",
    "docs/pitch-outline.md",
    "docs/releases/v2.4-candidate.md",
    "docs/showcase.md",
    "models/README.md",
)
MARKDOWN_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+['\"][^'\"]*['\"])?\)")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
FENCE = re.compile(r"^\s{0,3}(\x60{3,}|~{3,})")
INLINE_CODE = re.compile(r"(?<!\x60)\x60[^\x60\n]+\x60(?!\x60)")
SVG = "{http://www.w3.org/2000/svg}"
ASSET_LIMIT = 1024 * 1024


class PageMarkup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.anchors: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key in {"src", "href"} and value:
                self.links.append(value)
            if (key == "id" or (key == "name" and tag == "a")) and value:
                self.anchors.add(value)


def markdown_source(path: Path) -> str:
    """Omit code fences while retaining real Markdown and embedded HTML."""
    content = []
    fence = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        marker = FENCE.match(line)
        if marker and not fence:
            fence = marker[1]
        elif marker and marker[1].startswith(fence):
            fence = ""
        elif not fence:
            content.append(line)
    return "\n".join(content)


def html_markup(source: str) -> PageMarkup:
    parsed = PageMarkup()
    parsed.feed(INLINE_CODE.sub("", source))
    return parsed


def markdown_anchors(path: Path) -> set[str]:
    source = markdown_source(path)
    anchors = html_markup(source).anchors
    repeats: Counter[str] = Counter()
    for title in HEADING.findall(source):
        title = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", title)
        title = re.sub(r"<[^>]+>", "", html.unescape(title)).lower()
        slug = re.sub(r"[^\w -]", "", title).replace(" ", "-")
        suffix = repeats[slug]
        anchors.add(f"{slug}-{suffix}" if suffix else slug)
        repeats[slug] += 1
    return anchors


def check_links(paths: list[Path], errors: list[str]) -> int:
    count = 0
    anchor_cache: dict[Path, set[str]] = {}
    for path in paths:
        label = path.relative_to(ROOT)
        source = markdown_source(path)
        links = MARKDOWN_LINK.findall(INLINE_CODE.sub("", source))
        links.extend(html_markup(source).links)
        for value in links:
            url = urlsplit(value)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            count += 1
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{label}: missing or outside repository: {value}")
            elif url.fragment and target.suffix.lower() == ".md":
                if target not in anchor_cache:
                    anchor_cache[target] = markdown_anchors(target)
                if unquote(url.fragment) not in anchor_cache[target]:
                    errors.append(f"{label}: missing heading anchor: {value}")
    return count


def check_assets(errors: list[str]) -> tuple[int, int]:
    assets = sorted(path for path in (ROOT / "docs/assets").rglob("*") if path.is_file())
    svg_count = 0
    for asset in assets:
        label = asset.relative_to(ROOT)
        if asset.stat().st_size > ASSET_LIMIT:
            errors.append(f"{label}: exceeds the 1 MiB documentation asset budget")
        if asset.suffix != ".svg":
            continue
        svg_count += 1
        try:
            root = ElementTree.parse(asset).getroot()
        except ElementTree.ParseError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if root.tag != SVG + "svg" or not root.get("viewBox"):
            errors.append(f"{label}: missing SVG viewBox or namespace")
        if not all(root.findtext(SVG + tag) for tag in ("title", "desc")):
            errors.append(f"{label}: missing accessible title or description")
        for node in root.iter():
            if node.tag.rsplit("}", 1)[-1] in {"script", "foreignObject"}:
                errors.append(f"{label}: interactive element is not GitHub-compatible")
            for key, value in node.attrib.items():
                if key.rsplit("}", 1)[-1] == "href" and not value.startswith("#"):
                    errors.append(f"{label}: external SVG resource: {value}")
    return len(assets), svg_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=DOCUMENTS, help="Markdown paths from the root")
    args = parser.parse_args()
    errors: list[str] = []
    links = check_links([(ROOT / p).resolve() for p in args.paths], errors)
    assets, svg = check_assets(errors)
    for error in errors:
        print(error)
    print(f"{len(args.paths)} documents, {links} local references, {assets} assets, {svg} SVGs")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
