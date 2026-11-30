"""SQLite persistence for the local control center (P3).

One file, WAL mode, explicit schema. No ORM: the domain is small and explicit SQL
keeps the persistence layer auditable. All writes go through short-lived
connections; the API is single-process.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import audit_chain

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin','operator','viewer')),
    created_at REAL NOT NULL,
    disabled INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'file',
    resolution_w INTEGER,
    resolution_h INTEGER,
    fps REAL,
    enabled INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS zones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    zone_id TEXT NOT NULL,
    name TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT '1',
    points_json TEXT NOT NULL,
    hysteresis_px REAL NOT NULL DEFAULT 6.0,
    flow_json TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL,
    UNIQUE (source_id, zone_id)
);
CREATE TABLE IF NOT EXISTS processing_sessions (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    state TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    events_created INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    zone_version TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    vehicle_class TEXT NOT NULL,
    start_s REAL NOT NULL,
    last_observed_s REAL NOT NULL,
    end_s REAL,
    observed_duration_s REAL NOT NULL,
    unobserved_duration_s REAL NOT NULL,
    elapsed_duration_s REAL NOT NULL,
    calibration_mode TEXT NOT NULL,
    contextual_state TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    review_status TEXT NOT NULL,
    termination_reason TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_review ON events(review_status);
CREATE INDEX IF NOT EXISTS idx_events_source ON events(source_id);
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    bytes INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    object_type TEXT NOT NULL,
    object_id TEXT NOT NULL,
    at REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    """Thin SQLite wrapper with a per-call connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            audit_chain.install(conn)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.create_function("qorgau_audit_digest", 8, audit_chain.digest, deterministic=True)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- generic helpers ---------------------------------------------------
    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.connect() as conn:
            conn.execute(sql, params)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def audit(
        self,
        actor: str,
        action: str,
        object_type: str,
        object_id: str,
        metadata: dict[str, Any] | None = None,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        execute = self.execute if conn is None else conn.execute
        execute(
            "INSERT INTO audit(actor, action, object_type, object_id, at, metadata_json) "
            "VALUES (?,?,?,?,?,?)",
            (
                actor,
                action,
                object_type,
                object_id,
                time.time(),
                json.dumps(metadata or {}, separators=(",", ":")),
            ),
        )

    # -- users / tokens ----------------------------------------------------
    def user_by_name(self, username: str) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE username = ?", (username,))

    def user_by_id(self, user_id: int) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE id = ?", (user_id,))

    def count_users(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS n FROM users")
        return int(row["n"]) if row else 0

    def create_user(self, username: str, password_hash: str, salt: str, role: str) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO users(username, password_hash, salt, role, created_at) "
                "VALUES (?,?,?,?,?)",
                (username, password_hash, salt, role, time.time()),
            )
            return int(cursor.lastrowid)

    # -- sources -----------------------------------------------------------
    def list_sources(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM sources ORDER BY created_at")

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM sources WHERE id = ?", (source_id,))

    # -- zones -------------------------------------------------------------
    def list_zones(self, source_id: str | None = None) -> list[dict[str, Any]]:
        if source_id:
            return self.query(
                "SELECT * FROM zones WHERE source_id = ? ORDER BY zone_id", (source_id,)
            )
        return self.query("SELECT * FROM zones ORDER BY source_id, zone_id")

    # -- events ------------------------------------------------------------
    def upsert_event(self, payload: dict[str, Any]) -> bool:
        """Insert or update an event payload; returns True when a new row was created."""
        now = time.time()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT revision, payload_json FROM events WHERE event_id = ?",
                (payload["event_id"],),
            ).fetchone()
            if existing is not None:
                if int(payload["revision"]) < int(existing["revision"]):
                    return False
                previous = json.loads(existing["payload_json"])
                if "review" in previous:
                    payload = {
                        **payload,
                        "review_status": previous["review_status"],
                        "review": previous["review"],
                    }
            conn.execute(
                """INSERT INTO events(event_id, source_id, session_id, zone_id, zone_version,
                       track_id, vehicle_class, start_s, last_observed_s, end_s,
                       observed_duration_s, unobserved_duration_s, elapsed_duration_s,
                       calibration_mode, contextual_state, lifecycle, review_status,
                       termination_reason, policy_id, revision, payload_json, created_at,
                       updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(event_id) DO UPDATE SET
                       lifecycle=excluded.lifecycle, review_status=excluded.review_status,
                       termination_reason=excluded.termination_reason,
                       revision=excluded.revision, payload_json=excluded.payload_json,
                       last_observed_s=excluded.last_observed_s, end_s=excluded.end_s,
                       observed_duration_s=excluded.observed_duration_s,
                       unobserved_duration_s=excluded.unobserved_duration_s,
                       elapsed_duration_s=excluded.elapsed_duration_s,
                       contextual_state=excluded.contextual_state,
                       calibration_mode=excluded.calibration_mode,
                       updated_at=excluded.updated_at""",
                (
                    payload["event_id"],
                    payload["source_id"],
                    payload["session_id"],
                    payload["zone_id"],
                    payload["zone_version"],
                    payload["track_id"],
                    payload["vehicle_class"],
                    payload["start_s"],
                    payload["last_observed_s"],
                    payload.get("end_s"),
                    payload["observed_stationary_duration_s"],
                    payload["unobserved_duration_s"],
                    payload["elapsed_duration_s"],
                    payload["calibration_mode"],
                    payload["contextual_state"],
                    payload["lifecycle_status"],
                    payload["review_status"],
                    payload.get("termination_reason", ""),
                    payload.get("policy_id", ""),
                    payload.get("revision", 1),
                    json.dumps(payload, separators=(",", ":")),
                    now,
                    now,
                ),
            )
        return existing is None

    def update_review(
        self, event_id: str, review: str, reviewer: str, reason: str
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload_json FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            payload["review_status"] = review
            payload["review"] = {
                "reviewer": reviewer,
                "reason": reason,
                "at": time.time(),
            }
            conn.execute(
                "UPDATE events SET review_status = ?, payload_json = ?, updated_at = ? "
                "WHERE event_id = ?",
                (review, json.dumps(payload, separators=(",", ":")), time.time(), event_id),
            )
            self.audit(
                reviewer,
                "event_reviewed",
                "event",
                event_id,
                {"action": review, "reason": reason},
                conn=conn,
            )
        return payload

    def list_events(
        self,
        *,
        status: str | None,
        zone_id: str | None,
        source_id: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("review_status = ?")
            params.append(status)
        if zone_id:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if source_id:
            clauses.append("source_id = ?")
            params.append(source_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        total_row = self.query_one(f"SELECT COUNT(*) AS n FROM events{where}", tuple(params))
        rows = self.query(
            f"SELECT payload_json FROM events{where} ORDER BY created_at DESC, event_id LIMIT ? OFFSET ?",
            tuple(params) + (limit, offset),
        )
        return [json.loads(row["payload_json"]) for row in rows], int(total_row["n"])

    def event(self, event_id: str) -> dict[str, Any] | None:
        row = self.query_one("SELECT payload_json FROM events WHERE event_id = ?", (event_id,))
        return None if row is None else json.loads(row["payload_json"])

    def evidence_for(self, event_id: str) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM evidence WHERE event_id = ? ORDER BY id", (event_id,))

    def stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            by_review = {
                row["review_status"]: row["n"]
                for row in conn.execute(
                    "SELECT review_status, COUNT(*) AS n FROM events GROUP BY review_status"
                )
            }
            by_zone = {
                row["zone_id"]: row["n"]
                for row in conn.execute(
                    "SELECT zone_id, COUNT(*) AS n FROM events GROUP BY zone_id"
                )
            }
            by_day = {
                row["d"]: row["n"]
                for row in conn.execute(
                    "SELECT date(created_at, 'unixepoch') AS d, COUNT(*) AS n FROM events "
                    "GROUP BY d ORDER BY d"
                )
            }
            by_context = {
                row["contextual_state"]: row["n"]
                for row in conn.execute(
                    "SELECT contextual_state, COUNT(*) AS n FROM events GROUP BY contextual_state"
                )
            }
            total = conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()["n"]
            sources = conn.execute("SELECT COUNT(*) AS n FROM sources").fetchone()["n"]
            zones = conn.execute("SELECT COUNT(*) AS n FROM zones WHERE enabled = 1").fetchone()[
                "n"
            ]
        return {
            "events_total": total,
            "events_by_review": by_review,
            "events_by_zone": by_zone,
            "events_by_day": by_day,
            "events_by_context": by_context,
            "sources": sources,
            "zones": zones,
        }
