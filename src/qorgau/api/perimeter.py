"""Same-origin local HTTP boundary and bounded login attempts."""

from __future__ import annotations

import threading
import time
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
MAX_BODY_BYTES = 512 * 1024
_UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}
_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' "
    "'unsafe-inline'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


class Perimeter:
    def __init__(self, app: ASGIApp, hosts: tuple[str, ...], https_origin: bool) -> None:
        self.app = app
        self.hosts = {host.lower() for host in hosts}
        self.https_origin = https_origin

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secured_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                outgoing = MutableHeaders(scope=message)
                for key, value in _HEADERS.items():
                    outgoing[key] = value
                if scope["path"].startswith("/api/"):
                    outgoing["Cache-Control"] = "no-store"
            await send(message)

        async def reject(status: int, detail: str) -> None:
            await JSONResponse({"detail": detail}, status)(scope, receive, secured_send)

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        raw_host = hosts[0].lower() if len(hosts) == 1 else ""
        try:
            host = urlsplit(f"//{raw_host}")
            port = host.port
            rendered = f"[{host.hostname}]" if ":" in (host.hostname or "") else host.hostname
            valid_host = host.hostname in self.hosts and raw_host in {
                rendered,
                f"{rendered}:{port}",
            }
        except ValueError:
            valid_host = False
        if not valid_host:
            await reject(400, "untrusted host")
            return
        if scope["method"] in _UNSAFE:
            origins = headers.getlist("origin")
            scheme = "https" if self.https_origin else scope["scheme"]
            if (origins and origins != [f"{scheme}://{raw_host}"]) or (
                headers.get("sec-fetch-site") == "cross-site"
            ):
                await reject(403, "untrusted origin")
                return
            body = bytearray()
            while True:
                frame = await receive()
                if frame["type"] == "http.disconnect":
                    return
                body.extend(frame.get("body", b""))
                if len(body) > MAX_BODY_BYTES:
                    await reject(413, "request body exceeds limit")
                    return
                if not frame.get("more_body", False):
                    break

            original_receive, pending = receive, True

            async def buffered_receive() -> Message:
                nonlocal pending
                if pending:
                    pending = False
                    return {"type": "http.request", "body": bytes(body)}
                return await original_receive()

            receive = buffered_receive
        await self.app(scope, receive, secured_send)


class LoginAttempts:
    def __init__(self, limit: int, window: int, peers: int = 1024) -> None:
        self._limit, self._window, self._peers = limit, window, peers
        self._attempts: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def reserve(self, peer: str) -> float | None:
        with self._lock:
            now = time.monotonic()
            if len(self._attempts) >= self._peers:
                self._attempts = {
                    key: attempts
                    for key, attempts in self._attempts.items()
                    if now - attempts[-1] < self._window
                }
                if peer not in self._attempts and len(self._attempts) >= self._peers:
                    return None
            attempts = [t for t in self._attempts.get(peer, []) if now - t < self._window]
            if len(attempts) >= self._limit:
                return None
            self._attempts[peer] = [*attempts, now]
            return now

    def success(self, peer: str, reserved: float) -> None:
        with self._lock:
            attempts = self._attempts.get(peer, [])
            if reserved in attempts:
                attempts.remove(reserved)
            if not attempts:
                self._attempts.pop(peer, None)
