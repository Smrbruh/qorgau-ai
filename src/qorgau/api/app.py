"""FastAPI application for the local QORGAU AI control center.

Design constraints: local-only bind, SQLite persistence, no CDN, no cloud calls,
bounded uploads/inputs, every mutation audited. The frontend is optional: if a
built bundle exists it is served from ``/``; the API works without it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__
from ..config import PROJECT_ROOT
from ..intelligence.geometry import GeometryError, Point, PolygonZone, ZoneType
from ..vision.metrics import hardware_info, read_process_ram_mb
from .auth import (
    SESSION_COOKIE,
    ensure_admin,
    hash_password,
    require_csrf,
    require_role,
    require_user,
    verify_password,
)
from .db import Database
from .evidence import EvidenceStore
from .schemas import LoginRequest, ReviewRequest, SourceCreate, StartRequest, ZoneUpsert
from .worker import ProcessingManager

__all__ = ["create_app"]

LOGGER = logging.getLogger(__name__)
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
MAX_LOGIN_ATTEMPTS = 5
LOGIN_WINDOW_S = 300.0


class PasswordChange(BaseModel):
    current_password: str
    new_password: str


def create_app(
    *,
    db_path: str | Path | None = None,
    runs_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> FastAPI:
    artifacts = Path(artifacts_dir or PROJECT_ROOT / "artifacts" / "control_center")
    artifacts.mkdir(parents=True, exist_ok=True)
    database_path = Path(db_path or artifacts / "control_center.sqlite3")
    db = Database(database_path)
    generated_password = ensure_admin(db)
    evidence = EvidenceStore(db, Path(runs_dir or artifacts / "runs"))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        evidence.prune(startup=True)
        db.execute(
            "UPDATE processing_sessions SET state = 'failed', ended_at = ?, "
            "error = 'server stopped before the session finished' WHERE state IN ('starting', 'running')",
            (time.time(),),
        )

        async def maintain_evidence() -> None:
            while True:
                await asyncio.sleep(3600)
                try:
                    await asyncio.to_thread(evidence.prune)
                except Exception:
                    LOGGER.exception("scheduled evidence retention failed")

        task = asyncio.create_task(maintain_evidence())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(application.state.manager.shutdown)

    app = FastAPI(
        title="QORGAU AI Control Center",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.artifacts = artifacts
    app.state.generated_password = generated_password
    app.state.login_attempts: dict[str, list[float]] = {}
    app.state.manager = ProcessingManager(
        db, evidence.root, PROJECT_ROOT / "configs" / "demo_policy.yaml", evidence=evidence
    )
    app.state.started_at = time.time()

    # ------------------------------------------------------------------ auth
    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        manager: ProcessingManager = app.state.manager
        return {
            "status": "ok",
            "version": __version__,
            "uptime_s": round(time.time() - app.state.started_at, 1),
            "processing": manager.status["state"],
            "local_only": True,
        }

    @app.post("/api/v1/auth/login")
    def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
        client = request.client.host if request.client else "local"
        now = time.time()
        attempts = [t for t in app.state.login_attempts.get(client, []) if now - t < LOGIN_WINDOW_S]
        if len(attempts) >= MAX_LOGIN_ATTEMPTS:
            raise HTTPException(status_code=429, detail="too many login attempts; wait 5 minutes")
        user = db.user_by_name(payload.username.strip())
        valid = (
            bool(user)
            and not user["disabled"]
            and verify_password(payload.password, user["salt"], user["password_hash"])
        )
        if not valid:
            attempts.append(now)
            app.state.login_attempts[client] = attempts
            db.audit("anonymous", "login_failed", "user", payload.username[:64])
            raise HTTPException(status_code=401, detail="invalid credentials")
        from .auth import create_session_token

        token = create_session_token(db, int(user["id"]))
        response.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            samesite="strict",
            secure=False,
            max_age=12 * 3600,
            path="/",
        )
        db.audit(user["username"], "login", "session", str(user["id"]))
        return {
            "user": {"username": user["username"], "role": user["role"]},
            "csrf_required": True,
        }

    @app.post("/api/v1/auth/logout")
    def logout(
        request: Request, response: Response, user: dict[str, Any] = Depends(require_user)
    ) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE) or ""
        if token:
            db.execute(
                "DELETE FROM auth_tokens WHERE token_hash = ?",
                (hashlib.sha256(token.encode()).hexdigest(),),
            )
        response.delete_cookie(SESSION_COOKIE, path="/")
        db.audit(user["username"], "logout", "session", str(user["id"]))
        return {"ok": True}

    @app.get("/api/v1/auth/me")
    def me(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        return {
            "username": user["username"],
            "role": user["role"],
            "mfa": False,
            "role_capabilities": {
                "admin": ["read", "process", "review", "configure", "users", "audit"],
                "operator": ["read", "process", "review", "configure"],
                "viewer": ["read"],
            }[user["role"]],
        }

    @app.post("/api/v1/auth/password")
    def change_password(
        payload: PasswordChange,
        user: dict[str, Any] = Depends(require_user),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        if len(payload.new_password) < 12:
            raise HTTPException(
                status_code=422, detail="new password must be at least 12 characters"
            )
        row = db.user_by_name(user["username"])
        assert row is not None
        if not verify_password(payload.current_password, row["salt"], row["password_hash"]):
            raise HTTPException(status_code=403, detail="current password is incorrect")
        salt = secrets.token_hex(16)
        db.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE id = ?",
            (hash_password(payload.new_password, salt), salt, row["id"]),
        )
        db.execute("DELETE FROM auth_tokens WHERE user_id = ?", (row["id"],))
        db.audit(user["username"], "password_changed", "user", str(row["id"]))
        return {"ok": True, "message": "password changed; sign in again"}

    # --------------------------------------------------------------- sources
    @app.get("/api/v1/sources")
    def list_sources(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        rows = db.list_sources()
        manager: ProcessingManager = app.state.manager
        status_snapshot = manager.status
        for row in rows:
            row["zones"] = len(db.list_zones(row["id"]))
            row["active"] = (
                status_snapshot["source_id"] == row["id"] and status_snapshot["state"] == "running"
            )
        return {"sources": rows}

    @app.post("/api/v1/sources", status_code=201)
    def create_source(
        payload: SourceCreate,
        user: dict[str, Any] = Depends(require_role("admin", "operator")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        path = Path(payload.path).expanduser()
        if not path.is_file():
            raise HTTPException(status_code=422, detail="source file does not exist")
        if db.get_source(payload.id) is not None:
            raise HTTPException(status_code=409, detail="source id already exists")
        capture = cv2.VideoCapture(str(path))
        try:
            decoded, image = capture.read()
            if not decoded or image is None:
                raise HTTPException(
                    status_code=422, detail="source file has no decodable video frame"
                )
            height, width = image.shape[:2]
            fps = float(capture.get(cv2.CAP_PROP_FPS)) or None
        finally:
            capture.release()
        db.execute(
            "INSERT INTO sources(id, name, path, kind, resolution_w, resolution_h, fps, "
            "enabled, notes, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                str(path.resolve()),
                "file",
                width,
                height,
                fps,
                1 if payload.enabled else 0,
                payload.notes,
                time.time(),
            ),
        )
        db.audit(
            user["username"], "source_created", "source", payload.id, {"path": str(path.resolve())}
        )
        return db.get_source(payload.id) or {}

    @app.get("/api/v1/sources/{source_id}/frame")
    def source_frame(source_id: str, user: dict[str, Any] = Depends(require_user)) -> Response:
        source = db.get_source(source_id)
        if source is None:
            raise HTTPException(status_code=404, detail="unknown source")
        manager: ProcessingManager = app.state.manager
        if manager.status["source_id"] == source_id and manager.status["state"] == "running":
            jpeg = manager.preview_jpeg()
            if jpeg is not None:
                return Response(content=jpeg, media_type="image/jpeg")
        capture = cv2.VideoCapture(str(source["path"]))
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise HTTPException(status_code=422, detail="could not decode the first frame")
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise HTTPException(status_code=500, detail="frame encoding failed")
        return Response(content=encoded.tobytes(), media_type="image/jpeg")

    @app.delete("/api/v1/sources/{source_id}")
    def delete_source(
        source_id: str,
        user: dict[str, Any] = Depends(require_role("admin")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        if db.get_source(source_id) is None:
            raise HTTPException(status_code=404, detail="unknown source")
        if app.state.manager.status["source_id"] == source_id and app.state.manager.status[
            "state"
        ] in ("running", "starting"):
            raise HTTPException(status_code=409, detail="stop the active session first")
        db.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        db.audit(user["username"], "source_deleted", "source", source_id)
        return {"ok": True}

    # ----------------------------------------------------------------- zones
    def _validate_zone(source: dict[str, Any], payload: ZoneUpsert) -> None:
        width = int(source["resolution_w"] or 640)
        height = int(source["resolution_h"] or 480)
        try:
            zone = PolygonZone(
                zone_id=payload.zone_id,
                name=payload.name,
                source_id=str(source["path"]),
                points=tuple(Point(*point) for point in payload.points),
                zone_type=ZoneType(payload.zone_type),
                version=payload.version,
                hysteresis_px=payload.hysteresis_px,
                resolution=(width, height),
                flow_direction=tuple(payload.flow_direction) if payload.flow_direction else None,
            )
        except GeometryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        for point in zone.points:
            if not (0 <= point.x <= width and 0 <= point.y <= height):
                raise HTTPException(
                    status_code=422,
                    detail=f"point ({point.x:.0f},{point.y:.0f}) is outside {width}x{height}",
                )

    @app.get("/api/v1/zones")
    def list_zones(
        source_id: str | None = None, user: dict[str, Any] = Depends(require_user)
    ) -> dict[str, Any]:
        rows = db.list_zones(source_id)
        for row in rows:
            row["points"] = json.loads(row["points_json"])
            row["flow_direction"] = json.loads(row["flow_json"]) if row["flow_json"] else None
            row.pop("points_json", None)
            row.pop("flow_json", None)
        return {"zones": rows}

    @app.put("/api/v1/zones/{source_id}")
    def replace_zones(
        source_id: str,
        payload: list[ZoneUpsert],
        user: dict[str, Any] = Depends(require_role("admin", "operator")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        source = db.get_source(source_id)
        if source is None:
            raise HTTPException(status_code=404, detail="unknown source")
        if len(payload) > 50:
            raise HTTPException(status_code=422, detail="at most 50 zones per source")
        seen: set[str] = set()
        for zone in payload:
            if zone.zone_id in seen:
                raise HTTPException(status_code=422, detail="duplicate zone id")
            seen.add(zone.zone_id)
            _validate_zone(source, zone)
        now = time.time()
        with db.connect() as conn:
            conn.execute("DELETE FROM zones WHERE source_id = ?", (source_id,))
            for zone in payload:
                conn.execute(
                    "INSERT INTO zones(source_id, zone_id, name, zone_type, version, "
                    "points_json, hysteresis_px, flow_json, enabled, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        source_id,
                        zone.zone_id,
                        zone.name,
                        zone.zone_type,
                        zone.version,
                        json.dumps(zone.points),
                        zone.hysteresis_px,
                        json.dumps(zone.flow_direction) if zone.flow_direction else None,
                        1,
                        now,
                    ),
                )
        db.audit(user["username"], "zones_replaced", "source", source_id, {"count": len(payload)})
        return {"ok": True, "count": len(payload)}

    # ------------------------------------------------------------- processing
    @app.post("/api/v1/processing/start")
    def start_processing(
        payload: StartRequest,
        user: dict[str, Any] = Depends(require_role("admin", "operator")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        try:
            snapshot = app.state.manager.start(
                payload.source_id, mode=payload.mode, max_frames=payload.max_frames
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        db.audit(
            user["username"],
            "processing_started",
            "source",
            payload.source_id,
            {"mode": payload.mode, "max_frames": payload.max_frames},
        )
        return snapshot

    @app.post("/api/v1/processing/stop")
    def stop_processing(
        user: dict[str, Any] = Depends(require_role("admin", "operator")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        snapshot = app.state.manager.stop()
        db.audit(
            user["username"], "processing_stopped", "source", str(snapshot.get("source_id") or "")
        )
        return snapshot

    @app.get("/api/v1/processing/status")
    def processing_status(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        snapshot = app.state.manager.status
        snapshot["has_preview"] = app.state.manager.preview_jpeg() is not None
        return snapshot

    @app.get("/api/v1/processing/sessions")
    def processing_sessions(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        return {
            "sessions": db.query(
                "SELECT * FROM processing_sessions ORDER BY started_at DESC LIMIT 30"
            )
        }

    @app.get("/api/v1/preview.mjpg")
    def preview(
        request: Request, user: dict[str, Any] = Depends(require_user)
    ) -> StreamingResponse:
        async def frames() -> AsyncIterator[bytes]:
            manager = app.state.manager
            session_id = manager.status["session_id"]
            last: bytes | None = None
            for _ in range(1800):
                status = manager.status
                if status["session_id"] != session_id:
                    return
                jpeg = manager.preview_jpeg()
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                if status["state"] not in ("running", "starting"):
                    return
                await asyncio.sleep(0.15)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    # ----------------------------------------------------------------- events
    @app.get("/api/v1/events")
    def list_events(
        status_filter: str | None = Query(default=None, alias="status"),
        zone_id: str | None = None,
        source_id: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, Any]:
        if status_filter and status_filter not in (
            "PENDING_REVIEW",
            "ACCEPTED",
            "REJECTED",
            "INCONCLUSIVE",
        ):
            raise HTTPException(status_code=422, detail="unknown review status")
        events, total = db.list_events(
            status=status_filter, zone_id=zone_id, source_id=source_id, limit=limit, offset=offset
        )
        return {
            "events": events,
            "total": total,
            "limit": limit,
            "offset": offset,
            "disclaimer": "Potential events for human review only. Not legal findings.",
        }

    @app.get("/api/v1/events/{event_id}")
    def get_event(event_id: str, user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        event = db.event(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="unknown event")
        return {"event": event, "evidence": db.evidence_for(event_id)}

    @app.post("/api/v1/events/{event_id}/review")
    def review_event(
        event_id: str,
        payload: ReviewRequest,
        user: dict[str, Any] = Depends(require_role("admin", "operator")),
        _: None = Depends(require_csrf),
    ) -> dict[str, Any]:
        if db.event(event_id) is None:
            raise HTTPException(status_code=404, detail="unknown event")
        updated = db.update_review(event_id, payload.action, user["username"], payload.reason)
        db.audit(
            user["username"],
            "event_reviewed",
            "event",
            event_id,
            {"action": payload.action, "reason": payload.reason},
        )
        return {"ok": True, "event": updated}

    # --------------------------------------------------------------- evidence
    @app.get("/api/v1/evidence/{event_id}/{filename}")
    def evidence_file(
        event_id: str, filename: str, user: dict[str, Any] = Depends(require_user)
    ) -> Response:
        rows = db.evidence_for(event_id)
        for row in rows:
            if Path(row["path"]).name != filename:
                continue
            try:
                content = evidence.read(row["path"])
            except ValueError as exc:
                raise HTTPException(status_code=403, detail="evidence path rejected") from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail="evidence file missing") from exc
            media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            return Response(
                content,
                media_type=media_type,
                headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
            )
        raise HTTPException(status_code=404, detail="evidence not found")

    # ---------------------------------------------------------------- metrics
    @app.get("/api/v1/metrics/summary")
    def metrics_summary(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        snapshot = db.stats()
        snapshot["queue_depth"] = sum(
            1 for _ in db.query("SELECT 1 FROM events WHERE review_status = 'PENDING_REVIEW'")
        )
        return snapshot

    @app.get("/api/v1/metrics/system")
    def metrics_system(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        manager: ProcessingManager = app.state.manager
        return {
            "hardware": hardware_info(),
            "process_ram_mb": round(read_process_ram_mb() or 0.0, 1),
            "uptime_s": round(time.time() - app.state.started_at, 1),
            "processing": manager.status,
            "db_path": str(database_path),
            "db_size_bytes": database_path.stat().st_size if database_path.exists() else 0,
            "modes": {
                "pipeline": "real detector + tracker + engine over a local video file",
                "synthetic": "deterministic synthetic observations through the real engine",
            },
        }

    @app.get("/api/v1/audit")
    def audit_log(
        limit: int = Query(default=50, ge=1, le=200),
        user: dict[str, Any] = Depends(require_role("admin")),
    ) -> dict[str, Any]:
        return {"entries": db.query("SELECT * FROM audit ORDER BY at DESC LIMIT ?", (limit,))}

    # ----------------------------------------------------------- frontend/SPA
    if FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str) -> Response:
            if path.startswith("api/"):
                raise HTTPException(status_code=404, detail="unknown API route")
            candidate = (FRONTEND_DIST / path).resolve()
            if FRONTEND_DIST.resolve() in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")
    else:

        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse(
                {
                    "service": "QORGAU AI control center",
                    "frontend": "not built - run: cd frontend && npm install && npm run build",
                    "api": "/api/v1/health",
                }
            )

    return app
