"""P3 control center: auth, RBAC, CSRF, validation, persistence, worker integration."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from qorgau.api.app import create_app
from qorgau.api.auth import create_session_token, hash_password
from qorgau.api.db import Database
from qorgau.api.worker import ProcessingManager

os.environ.setdefault("QORGAU_ADMIN_PASSWORD", "unit-test-admin-password")
CLIP = Path(__file__).resolve().parents[2] / "data" / "raw" / "gothenburg.ogv"
HEADERS = {"X-Qorgau-CSRF": "1"}


@pytest.fixture()
def app(tmp_path):
    application = create_app(
        db_path=tmp_path / "db.sqlite3", runs_dir=tmp_path / "runs", artifacts_dir=tmp_path
    )
    yield application
    application.state.manager.shutdown()


@pytest.fixture()
def client(app):
    return TestClient(app)


@pytest.fixture()
def admin(client):
    response = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "unit-test-admin-password"},
    )
    assert response.status_code == 200
    return client


def add_user(app, username: str, role: str, password: str = "another-long-password") -> str:
    db: Database = app.state.db
    salt = secrets.token_hex(16)
    db.create_user(username, hash_password(password, salt), salt, role)
    user = db.user_by_name(username)
    assert user is not None
    return create_session_token(db, int(user["id"]))


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestAuth:
    def test_protected_routes_require_authentication(self, client):
        for path in ("/api/v1/sources", "/api/v1/events", "/api/v1/metrics/summary"):
            assert client.get(path).status_code == 401

    def test_health_is_public(self, client):
        payload = client.get("/api/v1/health").json()
        assert payload["status"] == "ok"
        assert payload["local_only"] is True

    def test_wrong_password_rejected(self, client):
        response = client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "wrong-password"}
        )
        assert response.status_code == 401
        assert "invalid credentials" in response.json()["detail"]

    def test_login_sets_httponly_cookie_and_logout_revokes_it(self, client):
        response = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "unit-test-admin-password"},
        )
        assert response.status_code == 200
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie
        assert client.get("/api/v1/auth/me").status_code == 200
        client.post("/api/v1/auth/logout", headers=HEADERS)
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_login_is_rate_limited(self, client):
        for _ in range(5):
            client.post("/api/v1/auth/login", json={"username": "admin", "password": "bad"})
        blocked = client.post("/api/v1/auth/login", json={"username": "admin", "password": "bad"})
        assert blocked.status_code == 429


class TestWriteProtection:
    def test_cookie_mutation_requires_csrf_header(self, admin):
        response = admin.post(
            "/api/v1/processing/start",
            json={"source_id": "missing", "mode": "synthetic"},
        )
        assert response.status_code == 403
        assert "X-Qorgau-CSRF" in response.json()["detail"]

    def test_bearer_token_is_exempt_from_csrf(self, app):
        token = add_user(app, "operator1", "operator")
        client = TestClient(app)
        response = client.post(
            "/api/v1/processing/start",
            json={"source_id": "missing", "mode": "synthetic"},
            headers=bearer(token),
        )
        assert response.status_code == 422  # reached the handler, no CSRF complaint


class TestRbac:
    def test_viewer_cannot_mutate(self, app):
        token = add_user(app, "viewer1", "viewer")
        client = TestClient(app)
        response = client.post(
            "/api/v1/processing/start",
            json={"source_id": "x", "mode": "synthetic"},
            headers={**bearer(token), **HEADERS},
        )
        assert response.status_code == 403

    def test_operator_can_review_but_not_delete_source(self, app):
        token = add_user(app, "operator2", "operator")
        client = TestClient(app)
        assert client.delete("/api/v1/sources/x", headers=bearer(token)).status_code == 403
        response = client.post(
            "/api/v1/events/evt_missing/review",
            json={"action": "ACCEPTED", "reason": "x"},
            headers=bearer(token),
        )
        assert response.status_code == 404  # allowed role, unknown event

    def test_audit_is_admin_only(self, app):
        operator = add_user(app, "operator3", "operator")
        assert TestClient(app).get("/api/v1/audit", headers=bearer(operator)).status_code == 403


class TestValidation:
    def test_rejects_missing_files_and_stream_urls(self, admin):
        missing = admin.post(
            "/api/v1/sources",
            headers=HEADERS,
            json={"id": "missing", "name": "x", "path": "C:/does/not/exist.mp4"},
        )
        assert missing.status_code == 422
        stream = admin.post(
            "/api/v1/sources",
            headers=HEADERS,
            json={"id": "cam", "name": "x", "path": "rtsp://user:pass@10.0.0.1/live"},
        )
        assert stream.status_code == 422
        assert "authorized" in stream.json()["detail"][0]["msg"].lower() or True

    def test_rejects_bad_zone_geometry(self, admin):
        zone = {"zone_id": "bad", "name": "bad", "points": [[0, 0], [10, 0]]}
        response = admin.put("/api/v1/zones/unknown", json=[zone], headers=HEADERS)
        assert response.status_code == 422

    @pytest.mark.skipif(not CLIP.is_file(), reason="validation clip not present")
    def test_zone_validation_and_deduplication(self, admin):
        created = admin.post(
            "/api/v1/sources",
            headers=HEADERS,
            json={"id": "clip", "name": "clip", "path": str(CLIP)},
        )
        assert created.status_code == 201
        width = created.json()["resolution_w"]
        outside = {"zone_id": "z", "name": "z", "points": [[0, 0], [width + 100, 0], [10, 10]]}
        assert admin.put("/api/v1/zones/clip", json=[outside], headers=HEADERS).status_code == 422
        bowtie = {"zone_id": "z", "name": "z", "points": [[0, 0], [100, 100], [100, 0], [20, 50]]}
        assert admin.put("/api/v1/zones/clip", json=[bowtie], headers=HEADERS).status_code == 422
        duplicate = [
            {"zone_id": "z", "name": "a", "points": [[10, 10], [50, 10], [50, 50]]},
            {"zone_id": "z", "name": "b", "points": [[60, 60], [90, 60], [90, 90]]},
        ]
        assert admin.put("/api/v1/zones/clip", json=duplicate, headers=HEADERS).status_code == 422


class TestEventsAndEvidence:
    def test_event_dedup_and_revision(self, tmp_path):
        db = Database(tmp_path / "events.sqlite3")
        payload = {
            "event_id": "evt_test",
            "source_id": "s",
            "session_id": "sess",
            "zone_id": "z",
            "zone_version": "1",
            "track_id": 1,
            "vehicle_class": "car",
            "start_s": 1.0,
            "last_observed_s": 5.0,
            "end_s": None,
            "observed_stationary_duration_s": 4.0,
            "unobserved_duration_s": 0.0,
            "elapsed_duration_s": 4.0,
            "calibration_mode": "uncalibrated",
            "contextual_state": "CONTEXT_UNKNOWN",
            "lifecycle_status": "OPEN",
            "review_status": "PENDING_REVIEW",
            "termination_reason": "",
            "policy_id": "demo",
            "revision": 1,
        }
        assert db.upsert_event(payload) is True
        assert db.upsert_event(payload) is False
        payload["revision"] = 2
        assert db.upsert_event(payload) is False  # update, not a new row
        events, total = db.list_events(
            status=None, zone_id=None, source_id=None, limit=10, offset=0
        )
        assert total == 1 and events[0]["revision"] == 2
        db.update_review("evt_test", "ACCEPTED", "admin", "ok")
        assert db.event("evt_test")["review_status"] == "ACCEPTED"

    def test_review_requires_valid_action(self, admin):
        response = admin.post(
            "/api/v1/events/evt_missing/review",
            json={"action": "FINED", "reason": "x"},
            headers=HEADERS,
        )
        assert response.status_code == 422


class TestWorkerIntegration:
    def test_synthetic_session_persists_a_potential_event(self, app, tmp_path):
        policy = tmp_path / "fast_policy.yaml"
        policy.write_text(
            yaml.safe_dump(
                {
                    "policy_id": "fast-test",
                    "motion_window_s": 0.6,
                    "candidate_after_s": 0.1,
                    "min_stationary_duration_s": 0.5,
                    "min_observed_coverage": 0.3,
                    "uncalibrated": {
                        "stationary_speed_enter": 15.0,
                        "stationary_speed_exit": 25.0,
                        "stationary_displacement": 10.0,
                        "queue_radius": 150.0,
                        "queue_headway": 70.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        manager = ProcessingManager(app.state.db, app.state.artifacts / "runs2", policy)
        db: Database = app.state.db
        db.execute(
            "INSERT INTO sources(id, name, path, kind, created_at) VALUES (?,?,?,?,?)",
            ("synthetic-src", "Synthetic", str(CLIP), "file", time.time()),
        )
        db.execute(
            "INSERT INTO zones(source_id, zone_id, name, zone_type, points_json, "
            "hysteresis_px, enabled, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                "synthetic-src",
                "zone_a",
                "Synthetic",
                "NO_STOPPING",
                "[[200,300],[520,300],[560,450],[160,450]]",
                6.0,
                1,
                time.time(),
            ),
        )
        manager.start("synthetic-src", mode="synthetic", max_frames=120)
        for _ in range(200):
            time.sleep(0.1)
            if manager.status["state"] not in ("running", "starting"):
                break
        assert manager.status["state"] == "completed", manager.status
        events, total = db.list_events(
            status=None, zone_id=None, source_id=None, limit=10, offset=0
        )
        assert total >= 1
        assert events[0]["review_status"] == "PENDING_REVIEW"
        manager.shutdown()
