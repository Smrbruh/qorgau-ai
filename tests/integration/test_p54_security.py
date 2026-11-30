"""Defensive local policy, integrity, and recovery regressions."""

from __future__ import annotations

import hashlib
import json
import secrets
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qorgau.api import audit_chain
from qorgau.api.app import create_app
from qorgau.api.auth import create_session_token
from qorgau.api.db import Database
from qorgau.api.evidence import EvidenceStore
from qorgau.api.perimeter import MAX_BODY_BYTES, LoginAttempts
from qorgau.api.security_cli import _backup

CSRF = {"X-Qorgau-CSRF": "1"}


@pytest.fixture()
def application(tmp_path):
    return create_app(artifacts_dir=tmp_path, trusted_hosts=("localhost",))


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def evidence_fixture(db: Database, root: Path) -> tuple[str, Path]:
    db.execute(
        "INSERT INTO events(event_id,source_id,session_id,zone_id,zone_version,track_id,"
        "vehicle_class,start_s,last_observed_s,observed_duration_s,unobserved_duration_s,"
        "elapsed_duration_s,calibration_mode,contextual_state,lifecycle,review_status,"
        "termination_reason,policy_id,revision,payload_json,created_at,updated_at) "
        "VALUES ('fixture','source','run_fixture','zone','1',1,'car',0,1,1,0,1,"
        "'uncalibrated','CONTEXT_UNKNOWN','OPEN','PENDING_REVIEW','','demo',1,'{}',1,1)"
    )
    store = EvidenceStore(db, root)
    store.write(store.root / "run_fixture", "fixture", b'{"fixture":true}')
    path = Path(db.evidence_for("fixture")[0]["path"])
    return f"/api/v1/evidence/fixture/{path.name}", path


def test_host_origin_headers_and_bounded_request(application):
    with TestClient(application, base_url="http://localhost") as client:
        path = "/api/v1/health"
        assert client.get(path, headers={"Host": "other.localhost"}).status_code == 400
        response = client.get(path)
        assert response.status_code == 200
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        login = "/api/v1/auth/login"
        assert client.post(login, headers={"Origin": "http://localhost:9999"}).status_code == 403
        assert client.post(login, headers={"Origin": "http://localhost"}).status_code == 422
        assert client.post(login, content=b" " * (MAX_BODY_BYTES + 1)).status_code == 413


def test_cookie_policy_expiry_revocation_and_admin_role(tmp_path):
    app = create_app(artifacts_dir=tmp_path, trusted_hosts=("localhost",), secure_cookies=True)
    db = app.state.db
    with TestClient(app, base_url="https://localhost") as client:
        user = db.user_by_name("admin")
        salt = secrets.token_hex(16)
        password = secrets.token_urlsafe(18)
        legacy = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 260000).hex()
        db.execute(
            "UPDATE users SET password_hash=?, salt=? WHERE id=?", (legacy, salt, user["id"])
        )
        response = client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": password}
        )
        assert response.status_code == 200
        assert all(
            flag in response.headers["set-cookie"]
            for flag in ("HttpOnly", "Secure", "SameSite=strict")
        )
        assert db.user_by_name("admin")["password_hash"].startswith("pbkdf2-sha256$600000$")
        assert client.get("/api/v1/security/status").json()["audit"]["ok"]
        assert client.post("/api/v1/auth/logout").status_code == 403
        assert client.post("/api/v1/auth/logout", headers=CSRF).status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 401
        token = create_session_token(db, user["id"])
        assert client.post("/api/v1/auth/logout", headers=bearer(token)).status_code == 200
        assert client.get("/api/v1/auth/me", headers=bearer(token)).status_code == 401
        viewer = db.create_user("viewer", legacy, salt, "viewer")
        token = create_session_token(db, viewer)
        assert client.get("/api/v1/security/status", headers=bearer(token)).status_code == 403
        assert (
            client.post(
                "/api/v1/events/absent/review", headers=bearer(token), json={"action": "ACCEPTED"}
            ).status_code
            == 403
        )
        db.execute("UPDATE auth_tokens SET expires_at=?", (time.time() - 1,))
        assert client.get("/api/v1/auth/me", headers=bearer(token)).status_code == 401


def test_rate_tracker_bounds_peers_and_attempts():
    limiter = LoginAttempts(2, 60, peers=2)
    reservation = limiter.reserve("peer-a")
    assert reservation is not None and limiter.reserve("peer-a") is not None
    assert limiter.reserve("peer-a") is None
    assert limiter.reserve("peer-b") is not None and limiter.reserve("peer-c") is None
    limiter.success("peer-a", reservation)
    assert limiter.reserve("peer-a") is not None


def test_local_bundle_serves_known_assets_without_range_processing(tmp_path, monkeypatch):
    import qorgau.api.app as app_module

    root = tmp_path / "frontend"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_bytes(b"<h1>Local bundle</h1>")
    asset = b'export const name = "QORGAU";'
    (root / "assets" / "bundle.js").write_bytes(asset)
    monkeypatch.setattr(app_module, "FRONTEND_DIST", root)
    app = create_app(artifacts_dir=tmp_path / "runtime")
    with TestClient(app) as client:
        assert client.get("/").content == b"<h1>Local bundle</h1>"
        reply = client.get("/assets/bundle.js", headers={"Range": "bytes=0-5"})
        assert reply.status_code == 200 and reply.content == asset
        assert client.get("/assets/absent.js").status_code == 404


def test_audit_migration_rollback_and_restore(tmp_path):
    db_path = tmp_path / "old.sqlite3"
    with sqlite3.connect(db_path) as legacy:
        from qorgau.api.db import SCHEMA

        legacy.executescript(SCHEMA)
        legacy.execute(
            "INSERT INTO audit(actor,action,object_type,object_id,at) VALUES ('a','b','c','d',1)"
        )
    db = Database(db_path)
    original = audit_chain.verify(db_path)
    assert original["ok"] and original["entries"] == 1
    with pytest.raises(RuntimeError), db.connect() as conn:
        db.audit("operator", "example", "source", "demo", conn=conn)
        raise RuntimeError("rollback")
    assert audit_chain.verify(db_path) == original
    url, _ = evidence_fixture(db, tmp_path / "runs")
    out = tmp_path / "restore-bundle"
    _backup(db_path, tmp_path / "runs", out)
    restored = create_app(db_path=out / "control_center.sqlite3", artifacts_dir=out)
    with TestClient(restored) as client:
        admin = restored.state.db.user_by_name("admin")
        token = create_session_token(restored.state.db, admin["id"])
        assert client.get(url, headers=bearer(token)).json() == {"fixture": True}
        assert audit_chain.verify(restored.state.db.path)["ok"]
    db.execute("UPDATE audit SET action='edited local fixture' WHERE id=1")
    assert audit_chain.verify(db_path)["issue"] == "entry_mismatch"


def test_evidence_rejects_corruption_and_foreign_event(application, tmp_path):
    db = application.state.db
    url, path = evidence_fixture(db, tmp_path / "runs")
    token = create_session_token(db, db.user_by_name("admin")["id"])
    with TestClient(application, base_url="http://localhost") as client:
        assert client.get(url, headers=bearer(token)).status_code == 200
        wrong = url.replace("/fixture/", "/different-event/")
        assert client.get(wrong, headers=bearer(token)).status_code == 404
        path.write_bytes(b'{"fixture":null}')
        assert client.get(url, headers=bearer(token)).status_code == 409
        assert client.get("/api/v1/security/status", headers=bearer(token)).json()["evidence"] == {
            "checked": 1,
            "failures": 1,
            "total": 1,
        }
        other = tmp_path / "other.json"
        other.write_bytes(b"local test data")
        path.unlink()
        try:
            path.symlink_to(other)
        except OSError:
            pytest.skip("local Windows policy disallows creating symlinks")
        assert client.get(url, headers=bearer(token)).status_code == 403


def test_optional_ed25519_checkpoint_accepts_valid_append(tmp_path):
    git_openssl = Path("C:/Program Files/Git/usr/bin/openssl.exe")
    openssl = shutil.which("openssl") or (str(git_openssl) if git_openssl.is_file() else None)
    if not openssl:
        pytest.skip("OpenSSL executable unavailable")
    db = Database(tmp_path / "db" / "db.sqlite3")
    db.audit("operator", "one", "source", "test")
    key = tmp_path / "test-private.pem"
    public = tmp_path / "test-public.pem"
    subprocess.run([openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
    subprocess.run([openssl, "pkey", "-in", str(key), "-pubout", "-out", str(public)], check=True)
    checkpoint = tmp_path / "checkpoint.json"
    cli = [sys.executable, "-m", "qorgau", "security"]
    common = ["--db", str(db.path), "--openssl", openssl]
    subprocess.run(
        [
            *cli,
            "audit-checkpoint",
            *common,
            "--output",
            str(checkpoint),
            "--private-key",
            str(key),
        ],
        check=True,
        capture_output=True,
    )
    db.audit("operator", "two", "source", "test")
    verify_args = [
        *cli,
        "audit-verify",
        *common,
        "--checkpoint",
        str(checkpoint),
        "--public-key",
        str(public),
    ]
    result = subprocess.run(verify_args, capture_output=True, check=True)
    assert json.loads(result.stdout)["entries"] == 2
    db.execute("DELETE FROM audit WHERE id = 1")
    assert subprocess.run(verify_args, capture_output=True).returncode == 1
