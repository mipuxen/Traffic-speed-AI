"""Start the local dashboard.

    trafficspeed-dashboard --db stats.sqlite

Prints a one-time access token to stderr. Binds to 127.0.0.1 unless --lan is
given together with --host; LAN mode still requires the token.
"""

from __future__ import annotations

import argparse
import ipaddress
import secrets
import sys

from ..storage.aggregates import AggregateStore
from .app import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed-dashboard")
    parser.add_argument("--db", default="trafficspeed-stats.sqlite", help="aggregate statistics database")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lan", action="store_true", help="allow a non-loopback --host (authenticated)")
    args = parser.parse_args(argv)

    ip = ipaddress.ip_address(args.host)
    if not ip.is_loopback and not args.lan:
        print("refusing to bind to a non-loopback address without --lan", file=sys.stderr)
        return 2
    if args.lan and not (ip.is_private or ip.is_loopback):
        print("--lan only allows private network addresses", file=sys.stderr)
        return 2

    import uvicorn

    token = secrets.token_urlsafe(32)
    hosts = ("127.0.0.1", "localhost") if ip.is_loopback else ("127.0.0.1", "localhost", args.host)
    app = create_app(AggregateStore(args.db), token, allowed_hosts=hosts)
    print(f"dashboard: http://{args.host}:{args.port}/  access token: {token}", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False, server_header=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
