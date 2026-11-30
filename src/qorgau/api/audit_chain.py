"""Transactional SHA-256 audit links and read-only verification."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
_FIELDS = "id, actor, action, object_type, object_id, at, metadata_json"


def digest(previous: str, *fields: Any) -> str:
    payload = json.dumps(
        ["qorgau-audit-v1", previous, *fields],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def install(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")
    already_installed = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name IN ('audit_head','audit_links','qorgau_audit_link')"
    ).fetchone()
    conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_links (id INTEGER PRIMARY KEY, digest TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_head (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "id INTEGER NOT NULL, digest TEXT NOT NULL)"
    )
    if conn.execute("SELECT 1 FROM audit_head").fetchone() is not None:
        return
    if already_installed:
        raise sqlite3.DatabaseError("audit chain head is missing; investigate before proceeding")
    previous, entry_id = GENESIS, 0
    for row in conn.execute(f"SELECT {_FIELDS} FROM audit ORDER BY id"):
        entry_id = row[0]
        previous = digest(previous, *row)
        conn.execute("INSERT INTO audit_links VALUES (?, ?)", (entry_id, previous))
    conn.execute("INSERT INTO audit_head VALUES (1, ?, ?)", (entry_id, previous))
    conn.execute(
        """CREATE TRIGGER qorgau_audit_link AFTER INSERT ON audit BEGIN
        INSERT INTO audit_links
        VALUES (NEW.id, qorgau_audit_digest((SELECT digest FROM audit_head WHERE singleton=1),
            NEW.id, NEW.actor, NEW.action, NEW.object_type, NEW.object_id, NEW.at, NEW.metadata_json));
        UPDATE audit_head SET id=NEW.id, digest=(SELECT digest FROM audit_links WHERE id=NEW.id)
        WHERE singleton=1;
        END"""
    )


def verify(database: Path, checkpoint: tuple[int, str] | None = None) -> dict[str, Any]:
    """Verify one SQLite snapshot, optionally anchored to an independently trusted prefix."""
    entry_id, previous, count = 0, GENESIS, 0
    anchor = checkpoint is None or checkpoint == (0, GENESIS)
    issue = None
    try:
        conn = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
        try:
            conn.execute("BEGIN")
            if (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='qorgau_audit_link'"
                ).fetchone()
                is None
            ):
                issue = "append_trigger_missing"
            fields = ", ".join(f"a.{field}" for field in _FIELDS.split(", "))
            for row in conn.execute(
                f"SELECT {fields}, l.digest FROM audit a LEFT JOIN audit_links l USING(id) "
                "ORDER BY a.id"
            ):
                entry_id = row[0]
                previous = digest(previous, *row[:-1])
                if previous != row[-1]:
                    issue = "entry_mismatch"
                    break
                count += 1
                anchor |= checkpoint == (entry_id, previous)
            head = conn.execute("SELECT id, digest FROM audit_head WHERE singleton=1").fetchone()
            if issue is None and (
                head != (entry_id, previous)
                or conn.execute("SELECT count(*) FROM audit_links").fetchone()[0] != count
            ):
                issue = "head_or_links_mismatch"
        finally:
            conn.close()
    except (OSError, sqlite3.Error, ValueError):
        issue = "verification_unavailable"
    if issue is None and not anchor:
        issue = "checkpoint_mismatch"
    return {
        "ok": issue is None,
        "entries": count,
        "id": entry_id,
        "sha256": previous,
        "issue": issue,
    }
