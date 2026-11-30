"""Generate the local build SBOM, tracked-source secret scan, and advisory inventory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "private-key-header": re.compile(
        rb"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
    ),
    "github-token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    "aws-access-key-id": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "literal-stream-credentials": re.compile(rb"rtsps?://[^/\s:'\"<>]+:[^/\s@'\"<>]+@"),
}


def component(ecosystem: str, name: str, version: str, platform: dict) -> dict:
    purl = f"pkg:{ecosystem}/{urllib.parse.quote(name, safe='/')}@{version}"
    return {
        "type": "library",
        "name": name,
        "version": version,
        "purl": purl,
        "bom-ref": purl,
        "properties": [{"name": f"qorgau:{k}", "value": str(v)} for k, v in platform.items()],
    }


def inventory() -> tuple[list[dict], list[dict]]:
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text(encoding="utf-8"))
    frontend = {}
    for path, package in lock["packages"].items():
        if not path:
            continue
        item = component(
            "npm",
            path.rsplit("node_modules/", 1)[1],
            package["version"],
            {"scope": "build" if package.get("dev") else "frontend"},
        )
        frontend[item["purl"]] = item
    python = [
        component(
            "pypi",
            dist.metadata["Name"].lower().replace("_", "-"),
            dist.version,
            {"scope": "installed-validation-environment"},
        )
        for dist in metadata.distributions()
        if dist.metadata["Name"] and dist.metadata["Name"].lower() != "qorgau-ai"
    ]
    return (
        sorted(python, key=lambda item: item["purl"]),
        sorted(frontend.values(), key=lambda item: item["purl"]),
    )


def pypi(item: dict) -> dict:
    result = {"name": item["name"], "version": item["version"]}
    url = f"https://pypi.org/pypi/{result['name']}/{result['version']}/json"
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            vulnerabilities = json.load(response)["vulnerabilities"]
        result.update(
            status="checked",
            advisories=[
                {
                    key: advisory.get(key)
                    for key in ("id", "aliases", "fixed_in", "link", "withdrawn")
                }
                for advisory in vulnerabilities
            ],
        )
    except (OSError, urllib.error.URLError, ValueError, KeyError) as exc:
        result.update(status="unavailable", reason=str(exc))
    return result


def scan() -> dict:
    hits = []
    scanned = 0
    names = subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=ROOT)
    for name in names.decode("utf-8").split("\0"):
        if not name:
            continue
        content = (ROOT / name).read_bytes()
        if b"\0" in content:
            continue
        scanned += 1
        for line, raw in enumerate(content.splitlines(), 1):
            for label, pattern in PATTERNS.items():
                if pattern.search(raw):
                    hits.append({"file": name, "line": line, "rule": label})
    return {"text_files": scanned, "matches": hits, "scope": "tracked working tree, four patterns"}


def write(name: str, result: dict) -> None:
    (ROOT / "reports" / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npm-audit", type=Path, required=True)
    args = parser.parse_args()
    python, frontend = inventory()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    write(
        "p5_4-sbom.cdx.json",
        {
            "bomFormat": "CycloneDX",
            "specVersion": "1.5",
            "version": 1,
            "metadata": {
                "component": {
                    "type": "application",
                    "name": project["name"],
                    "version": project["version"],
                }
            },
            "components": python + frontend,
        },
    )
    npm = json.loads(args.npm_audit.read_text(encoding="utf-8-sig"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        python_report = list(pool.map(pypi, python))
    write(
        "p5_4-dependency-advisories.json",
        {
            "pypi_exact_installed_versions": python_report,
            "npm_registry": npm,
            "scope": "Python installed validation environment and npm lock; native binaries excluded",
        },
    )
    write("p5_4-secret-scan.json", scan())


if __name__ == "__main__":
    main()
