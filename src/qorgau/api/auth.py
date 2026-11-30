"""Local authentication, RBAC and CSRF guard.

Passwords are PBKDF2-HMAC-SHA256 with per-user salts. Session tokens are random
256-bit values; only their SHA-256 is stored, so a database read cannot recover a
usable token. There is no password recovery, no email, no external identity
provider - this is a local control center.

Roles: ``admin`` (all), ``operator`` (run pipelines, review events, edit zones),
``viewer`` (read-only). Every mutation is audited by the route that performs it.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from collections.abc import Callable
from typing import Any

from fastapi import Depends, HTTPException, Request, status

from .db import Database

__all__ = [
    "ROLES",
    "hash_password",
    "verify_password",
    "create_session_token",
    "resolve_user",
    "require_user",
    "require_role",
    "require_csrf",
    "ensure_admin",
    "SESSION_COOKIE",
]

SESSION_COOKIE = "qorgau_session"
ROLES = ("admin", "operator", "viewer")
_PBKDF2_ITERATIONS = 260_000


def hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return digest.hex()


def verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    candidate = hash_password(password, salt_hex)
    return hmac.compare_digest(candidate, expected_hash)


def create_session_token(db: Database, user_id: int, ttl_hours: int = 12) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.time()
    db.execute(
        "INSERT INTO auth_tokens(token_hash, user_id, created_at, expires_at) VALUES (?,?,?,?)",
        (token_hash, user_id, now, now + ttl_hours * 3600),
    )
    return token


def _token_from_request(request: Request) -> tuple[str | None, bool]:
    """Return (token, used_bearer)."""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip(), True
    cookie = request.cookies.get(SESSION_COOKIE)
    return (cookie, False) if cookie else (None, False)


def resolve_user(request: Request) -> dict[str, Any]:
    app = request.app
    db: Database = app.state.db
    token, _ = _token_from_request(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="authentication required"
        )
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    row = db.query_one(
        "SELECT t.token_hash, t.expires_at, u.* FROM auth_tokens t "
        "JOIN users u ON u.id = t.user_id WHERE t.token_hash = ?",
        (token_hash,),
    )
    if row is None or row["expires_at"] < time.time() or row["disabled"]:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="session expired")
    return dict(row)


def require_user(request: Request) -> dict[str, Any]:
    return resolve_user(request)


def require_role(*roles: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    if not roles:
        raise ValueError("at least one role is required")

    def dependency(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        if user["role"] not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"role '{user['role']}' may not perform this action",
            )
        return user

    return dependency


def require_csrf(request: Request) -> None:
    """Cookie-authenticated mutations must carry an explicit header.

    Bearer-token clients are exempt because browsers do not attach them
    automatically. This blocks classic cross-site form posts against the local API.
    """
    _, used_bearer = _token_from_request(request)
    if used_bearer:
        return
    if request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"} and (
        request.headers.get("x-qorgau-csrf") != "1"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="missing X-Qorgau-CSRF header",
        )


def ensure_admin(db: Database) -> str | None:
    """Create the initial admin from ``QORGAU_ADMIN_PASSWORD``.

    Returns the generated password when one had to be generated, so the caller can
    print it once. No password is hardcoded anywhere.
    """
    if db.count_users() > 0:
        return None
    password = os.environ.get("QORGAU_ADMIN_PASSWORD")
    generated = False
    if not password:
        password = secrets.token_urlsafe(12)
        generated = True
    salt = secrets.token_hex(16)
    db.create_user("admin", hash_password(password, salt), salt, "admin")
    db.audit("system", "bootstrap", "user", "admin", {"generated_password": generated})
    return password if generated else None
