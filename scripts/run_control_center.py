#!/usr/bin/env python
"""Run the local QORGAU AI control center.

    python scripts/run_control_center.py --port 8080

The first start creates the ``admin`` account. Set ``QORGAU_ADMIN_PASSWORD`` to
choose the password; otherwise a random one is printed once. Nothing is downloaded,
no telemetry is sent, and the server binds to loopback unless ``--allow-remote`` is
given explicitly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from qorgau.api.app import create_app
except ModuleNotFoundError:  # pragma: no cover - fresh clone
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from qorgau.api.app import create_app


def main() -> int:
    parser = argparse.ArgumentParser(description="QORGAU AI local control center")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--db", default=None)
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--trusted-host", action="append", default=[])
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        print("refusing non-loopback bind without --allow-remote", file=sys.stderr)
        return 2
    import uvicorn

    from qorgau.api.perimeter import LOOPBACK_HOSTS

    if args.host not in LOOPBACK_HOSTS and not args.trusted_host:
        print("remote binding requires --trusted-host", file=sys.stderr)
        return 2
    app = create_app(db_path=args.db, trusted_hosts=(*LOOPBACK_HOSTS, *args.trusted_host))
    if app.state.generated_password:
        print(
            "initial admin created: username 'admin'\n"
            f"  password: {app.state.generated_password}\n"
            "Change it after first login. This is printed once.",
            file=sys.stderr,
        )
    print(f"control center: http://{args.host}:{args.port}")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
        proxy_headers=False,
        timeout_keep_alive=5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
