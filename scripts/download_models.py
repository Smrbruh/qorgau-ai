#!/usr/bin/env python
"""Explicit, verified model acquisition for QORGAU AI.

The runtime never downloads weights. This script is the only supported way to
fetch them: it reads ``models/manifest.json``, streams the pinned URL to a
temporary file, verifies the SHA-256 recorded in the manifest and only then moves
the file into ``models/``.

Examples
--------
    python scripts/download_models.py --list
    python scripts/download_models.py --model yolox_nano
    python scripts/download_models.py --model yolox_nano --force

Requires network access *for this step only*. After it finishes, the whole
pipeline runs offline.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:  # works from a cloned checkout without installing the package first
    from qorgau.models import (
        ModelError,
        download_model,
        load_manifest,
        verify_model_file,
    )
except ModuleNotFoundError:  # pragma: no cover - fresh clone path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qorgau.models import (  # type: ignore[no-redef]
        ModelError,
        download_model,
        load_manifest,
        verify_model_file,
    )


def _progress_printer(name: str):
    state = {"last": 0.0}

    def report(received: int, total: int) -> None:
        now = time.monotonic()
        if now - state["last"] < 0.2 and received != total:
            return
        state["last"] = now
        if total:
            share = 100.0 * received / total
            sys.stdout.write(f"\r  {name}: {share:5.1f}% ({received:,}/{total:,} bytes)")
        else:
            sys.stdout.write(f"\r  {name}: {received:,} bytes")
        sys.stdout.flush()

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify QORGAU AI model weights",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None, help="manifest entry to download")
    parser.add_argument("--list", action="store_true", help="list available models and exit")
    parser.add_argument("--force", action="store_true", help="re-download even if verified")
    parser.add_argument("--manifest", type=Path, help="optional separately scoped model manifest")
    parser.add_argument(
        "--dest",
        default=None,
        help="destination directory (default: models/ in the repository)",
    )
    parser.add_argument(
        "--timeout", type=float, default=180.0, help="per-request timeout in seconds"
    )
    args = parser.parse_args(argv)

    try:
        entries = load_manifest(args.manifest)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.list or not args.model:
        print("Models defined in models/manifest.json:")
        for entry in entries.values():
            print(f"  {entry.name} {entry.version}")
            print(f"    license : {entry.license} ({entry.license_url})")
            print(
                f"    backend : {entry.backend}  input: {entry.input_size[0]}x{entry.input_size[1]}"
            )
            print(f"    sha256  : {entry.sha256}")
            print(f"    url     : {entry.url}")
        if not args.model:
            print("\nChoose one with --model NAME (nothing was downloaded).")
            return 0

    name = args.model
    if name not in entries:
        print(
            f"error: unknown model '{name}'; available: {', '.join(sorted(entries))}",
            file=sys.stderr,
        )
        return 1
    entry = entries[name]
    target_dir = Path(args.dest) if args.dest else (Path(__file__).resolve().parents[1] / "models")
    target = target_dir / entry.filename

    if target.is_file() and not args.force:
        try:
            verify_model_file(target, entry)
        except ModelError as exc:
            print(f"warning: existing file failed verification:\n{exc}", file=sys.stderr)
        else:
            print(f"{name} already present and verified: {target}")
            print("Nothing to do (use --force to re-download).")
            return 0

    print(f"Downloading {entry.name} {entry.version} -> {target}")
    print(f"  license: {entry.license} ({entry.license_url})")
    print(f"  source : {entry.url}")
    print(f"  sha256 : {entry.sha256} (expected)")
    try:
        path = download_model(
            entry,
            target_dir,
            force=args.force,
            timeout_s=args.timeout,
            progress=_progress_printer(entry.filename),
        )
    except ModelError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    print(f"\n  stored  : {path}")
    print(f"  verified: sha256 matches {args.manifest or 'models/manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
