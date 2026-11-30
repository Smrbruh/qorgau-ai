"""Offline integrity and backup commands for the control center."""

from __future__ import annotations

import argparse
import base64
import json
import re
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from .audit_chain import verify
from .db import Database
from .evidence import EvidenceStore
from .integrity import configuration_baseline


def add_commands(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="security_command", required=True)
    verifier = sub.add_parser("audit-verify")
    verifier.add_argument("--db", type=Path, required=True)
    verifier.add_argument("--checkpoint", type=Path)
    verifier.add_argument("--public-key", type=Path)
    signer = sub.add_parser("audit-checkpoint")
    signer.add_argument("--db", type=Path, required=True)
    signer.add_argument("--private-key", type=Path, required=True)
    signer.add_argument("--output", type=Path, required=True)
    for command in (signer, verifier):
        command.add_argument("--openssl", default="openssl")
    baseline = sub.add_parser("config-baseline")
    baseline.add_argument("--output", type=Path, required=True)
    backup = sub.add_parser("backup")
    backup.add_argument("--db", type=Path, required=True)
    backup.add_argument("--runs", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)


def _openssl(executable: str, *args: str) -> bytes:
    result = subprocess.run(
        [executable, *args], capture_output=True, stdin=subprocess.DEVNULL, timeout=15
    )
    if result.returncode:
        raise ValueError("OpenSSL key or signature operation failed")
    return result.stdout


def _checkpoint_message(entry_id: int, sha256: str) -> bytes:
    if type(entry_id) is not int or entry_id < 0 or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("invalid checkpoint")
    return f"qorgau-ed25519-audit-v1\n{entry_id}\n{sha256}\n".encode("ascii")


def _signature(executable: str, key: Path, message: bytes, signature: bytes | None) -> bytes:
    public = signature is not None
    input_type = ["-pubin"] if public else []
    pem = _openssl(
        executable, "pkey", *input_type, "-in", str(key.resolve()), "-pubout", "-outform", "DER"
    )
    # RFC 8410 SubjectPublicKeyInfo, OID 1.3.101.112 and 32 public key bytes.
    if len(pem) != 44 or not pem.startswith(bytes.fromhex("302a300506032b6570032100")):
        raise ValueError("an Ed25519 key is required")
    with tempfile.TemporaryDirectory() as temporary:
        payload, detached = Path(temporary) / "payload", Path(temporary) / "signature"
        payload.write_bytes(message)
        args = ["pkeyutl", "-rawin", *input_type, "-inkey", str(key.resolve()), "-in", str(payload)]
        if signature is None:
            _openssl(executable, *args, "-sign", "-out", str(detached))
            return detached.read_bytes()
        if len(signature) != 64:
            raise ValueError("invalid Ed25519 signature length")
        detached.write_bytes(signature)
        _openssl(executable, *args, "-verify", "-sigfile", str(detached))
        return signature


def _new_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def _audit(args: argparse.Namespace) -> int:
    anchor = None
    if args.security_command == "audit-verify":
        if bool(args.checkpoint) != bool(args.public_key):
            raise ValueError("supply both --checkpoint and --public-key")
        if args.checkpoint:
            with args.checkpoint.open("rb") as stream:
                checkpoint = json.loads(stream.read(4096))
            anchor = (checkpoint["id"], checkpoint["sha256"])
            _signature(
                args.openssl,
                args.public_key,
                _checkpoint_message(*anchor),
                base64.b64decode(checkpoint["signature"], validate=True),
            )
    report = verify(args.db, anchor)
    if args.security_command == "audit-checkpoint" and report["ok"]:
        key_parent = args.private_key.resolve().parent
        if key_parent == args.db.resolve().parent or args.db.resolve().parent in key_parent.parents:
            raise ValueError("the private key must be stored outside the database directory")
        message = _checkpoint_message(report["id"], report["sha256"])
        signature = _signature(args.openssl, args.private_key, message, None)
        _new_json(
            args.output,
            {
                "id": report["id"],
                "sha256": report["sha256"],
                "signature": base64.b64encode(signature).decode("ascii"),
            },
        )
    print(json.dumps(report))
    return 0 if report["ok"] else 1


def _backup(database: Path, runs: Path, output: Path) -> None:
    """Copy a stopped server's SQLite snapshot and verified managed evidence."""
    if output.exists() or not verify(database)["ok"]:
        raise ValueError("backup destination must be new and source audit chain must verify")
    with tempfile.TemporaryDirectory(dir=output.resolve().parent) as temporary:
        bundle = Path(temporary) / "bundle"
        target_runs = bundle / "runs"
        target_runs.mkdir(parents=True)
        snapshot = bundle / "control_center.sqlite3"
        with (
            closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(snapshot)) as target,
        ):
            source.backup(target)
        if not verify(snapshot)["ok"]:
            raise ValueError("snapshot audit verification failed")
        store = EvidenceStore(Database(snapshot), runs)
        with store.db.connect() as conn:
            for row in conn.execute("SELECT id, path, sha256, bytes FROM evidence"):
                source_path = store.safe_path(row["path"])
                relative = source_path.relative_to(store.root)
                target_path = target_runs / relative
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(store.read(row["path"], row["sha256"], row["bytes"]))
                conn.execute(
                    "UPDATE evidence SET path = ? WHERE id = ?", (relative.as_posix(), row["id"])
                )
            if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("snapshot database integrity check failed")
        bundle.rename(output)


def run(args: argparse.Namespace) -> int:
    try:
        if args.security_command == "config-baseline":
            _new_json(args.output, configuration_baseline())
        elif args.security_command == "backup":
            _backup(args.db, args.runs, args.output)
        else:
            return _audit(args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        sqlite3.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"security command failed: {exc}")
        return 1
    return 0
