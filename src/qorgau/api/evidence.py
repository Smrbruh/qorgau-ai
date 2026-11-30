"""Local evidence storage and retention for the control center."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from uuid import uuid4

from .db import Database

LOGGER = logging.getLogger(__name__)
RETENTION_SECONDS = 30 * 24 * 60 * 60
RETENTION_BYTES = 64 * 1024 * 1024
RETENTION_FILES = 10_000
EVIDENCE_SUFFIXES = {".json", ".jpg", ".png"}


class EvidenceStore:
    def __init__(self, db: Database, runs_dir: Path) -> None:
        self.db = db
        self.root = runs_dir.resolve()
        self._lock = threading.Lock()

    def safe_path(self, stored_path: str) -> Path:
        path = Path(stored_path).resolve()
        if self.root not in path.parents or path.suffix not in EVIDENCE_SUFFIXES:
            raise ValueError("evidence path rejected")
        return path

    def write(self, run_dir: Path, event_id: str, data: bytes) -> None:
        directory = run_dir / "evidence"
        token = uuid4().hex
        target = directory / f"evidence_{token}.json"
        temporary = directory / f"evidence_{token}.tmp"
        with self._lock:
            directory.mkdir(parents=True, exist_ok=True)
            try:
                with self.db.connect() as conn:
                    conn.execute(
                        "INSERT INTO evidence(event_id, kind, path, sha256, bytes, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (
                            event_id,
                            "metadata",
                            str(target.resolve()),
                            hashlib.sha256(data).hexdigest(),
                            len(data),
                            time.time(),
                        ),
                    )
                    temporary.write_bytes(data)
                    temporary.replace(target)
                    files, size = conn.execute(
                        "SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM evidence"
                    ).fetchone()
            except Exception:
                temporary.unlink(missing_ok=True)
                target.unlink(missing_ok=True)
                raise
            if files > RETENTION_FILES or size > RETENTION_BYTES:
                self._prune()

    def prune(self, *, startup: bool = False) -> None:
        with self._lock:
            self._prune(startup=startup)

    def _prune(self, *, startup: bool = False) -> None:
        now = time.time()
        with self.db.connect() as conn:
            # P3 wrote each revision to the same path. Its last row has the current hash.
            conn.execute(
                "DELETE FROM evidence WHERE id NOT IN (SELECT MAX(id) FROM evidence GROUP BY path)"
            )
            rows = conn.execute(
                "SELECT * FROM evidence ORDER BY created_at DESC, id DESC"
            ).fetchall()
            remaining_paths = set()
            kept_bytes = kept_files = 0
            for row in rows:
                path = Path(row["path"])
                try:
                    path = self.safe_path(row["path"])
                    size = path.stat().st_size
                    expired = row["created_at"] <= now - RETENTION_SECONDS
                    if (
                        not expired
                        and kept_files < RETENTION_FILES
                        and kept_bytes + size <= RETENTION_BYTES
                    ):
                        kept_bytes += size
                        kept_files += 1
                        remaining_paths.add(path)
                        continue
                    path.unlink(missing_ok=True)
                    reason = "expired" if expired else "quota"
                except FileNotFoundError:
                    reason = "missing"
                except ValueError:
                    reason = "invalid_path"
                except OSError:
                    LOGGER.exception("could not remove or inspect evidence row %s", row["id"])
                    remaining_paths.add(path)
                    kept_bytes += row["bytes"]
                    kept_files += 1
                    continue
                conn.execute("DELETE FROM evidence WHERE id = ?", (row["id"],))
                conn.execute(
                    "INSERT INTO audit(actor, action, object_type, object_id, at, metadata_json) "
                    "VALUES ('system', 'evidence_pruned', 'evidence', ?, ?, ?)",
                    (
                        str(row["id"]),
                        now,
                        json.dumps({"event_id": row["event_id"], "reason": reason}),
                    ),
                )

            if startup:
                # Recover a file left by a process exit between rename and SQLite commit.
                run_ids = {row["id"] for row in conn.execute("SELECT id FROM processing_sessions")}
                for path in self.root.glob("run_*/evidence/evidence_*"):
                    if path.parent.parent.name not in run_ids:
                        continue
                    try:
                        resolved = path.resolve()
                        if self.root in resolved.parents and resolved not in remaining_paths:
                            path.unlink()
                    except (OSError, RuntimeError):
                        LOGGER.exception("could not remove orphaned evidence")

    def read(self, stored_path: str) -> bytes:
        with self._lock:
            with self.safe_path(stored_path).open("rb") as stream:
                data = stream.read(RETENTION_BYTES + 1)
            if len(data) > RETENTION_BYTES:
                raise ValueError("evidence exceeds the storage quota")
            return data
