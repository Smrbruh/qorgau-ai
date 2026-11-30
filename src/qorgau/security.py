"""Credential redaction and small security helpers.

The project never logs RTSP/HTTP credentials. Every user-supplied URL passes
through :func:`redact_url` before it reaches a log line, an error message, a
JSONL record or an artifact filename.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

__all__ = [
    "NETWORK_SCHEMES",
    "SENSITIVE_QUERY_KEYS",
    "redact_url",
    "is_network_scheme",
    "describe_source",
]

NETWORK_SCHEMES = frozenset({"rtsp", "rtsps", "rtmp", "http", "https", "srt", "udp", "tcp"})

SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "auth",
        "apikey",
        "api_key",
        "key",
        "password",
        "passwd",
        "pwd",
        "secret",
        "signature",
        "sig",
        "session",
        "sessionid",
    }
)

_PASSWORD_IN_USERINFO = re.compile(r"(?P<user>[^:/@\s]+):(?P<password>[^@/\s]*)@")


def is_network_scheme(spec: str) -> bool:
    """True when ``spec`` looks like a network stream URL rather than a path."""
    if "://" not in spec:
        return False
    scheme = spec.split("://", 1)[0].strip().lower()
    return scheme in NETWORK_SCHEMES


def redact_url(url: str) -> str:
    """Return ``url`` with userinfo passwords and sensitive query values masked.

    Non-URL strings are returned unchanged. The redaction is deliberately
    conservative: it keeps scheme, host, port and path so that operators can
    still identify the camera, while removing everything that authenticates.
    """
    if not url or "://" not in url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparsable-url>"

    netloc = parts.netloc
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        userinfo = _PASSWORD_IN_USERINFO.sub(r"\g<user>:***@", userinfo + "@")[:-1]
        netloc = f"{userinfo}@{host}"
    elif parts.password:
        netloc = netloc.replace(parts.password, "***")

    query = parts.query
    if query:
        pairs = []
        for pair in query.split("&"):
            key, sep, value = pair.partition("=")
            if key.lower() in SENSITIVE_QUERY_KEYS:
                pairs.append(f"{key}{sep}***")
            else:
                pairs.append(pair)
        query = "&".join(pairs)

    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def describe_source(spec: str) -> str:
    """Safe human-readable source label: redacted URL or filesystem path."""
    return redact_url(spec) if is_network_scheme(spec) else spec
