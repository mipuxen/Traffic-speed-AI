"""Local dashboard API.

Security defaults:
- Binds to 127.0.0.1 (see serve.py); LAN access needs an explicit flag.
- Every /api route needs a bearer token generated at start-up.
- Host header must be loopback (or an explicitly allowed LAN host).
- No CORS: browsers on other origins cannot call the API.
- Strict security headers and a same-origin Content Security Policy.
- Serves only bundled local assets; no CDN, fonts, analytics or telemetry.
"""

from __future__ import annotations

import secrets
import time
from collections import deque
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..storage.aggregates import AggregateStore

STATIC = Path(__file__).parent / "static"
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class FailedAuthLimiter:
    """Refuse requests for a while after repeated bad tokens."""

    def __init__(self, max_failures: int = 10, window_s: float = 60.0) -> None:
        self.max_failures, self.window_s = max_failures, window_s
        self.failures: deque[float] = deque()

    def blocked(self, now: float) -> bool:
        while self.failures and now - self.failures[0] > self.window_s:
            self.failures.popleft()
        return len(self.failures) >= self.max_failures

    def record(self, now: float) -> None:
        self.failures.append(now)


def create_app(
    store: AggregateStore,
    token: str,
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost"),
    status: dict | None = None,
) -> FastAPI:
    if len(token) < 32:
        raise ValueError("token must be at least 32 characters")
    app = FastAPI(title="TrafficSpeed AI", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    limiter = FailedAuthLimiter()
    app.state.status = dict(status or {})

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers[key] = value
        return response

    def require_token(request: Request) -> None:
        now = time.monotonic()
        if limiter.blocked(now):
            raise HTTPException(status_code=429, detail="too many failed attempts")
        auth = request.headers.get("authorization", "")
        supplied = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not secrets.compare_digest(supplied.encode(), token.encode()):
            limiter.record(now)
            raise HTTPException(status_code=401, detail="invalid token")

    @app.get("/api/health", dependencies=[Depends(require_token)])
    def health() -> dict:
        return {"ok": True, "local_only": True, **app.state.status}

    @app.get("/api/summary", dependencies=[Depends(require_token)])
    def summary() -> dict:
        return store.summary()

    @app.post("/api/clear", dependencies=[Depends(require_token)])
    def clear() -> dict:
        store.clear()
        return {"cleared": True}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/static/{name}")
    def static(name: str):
        allowed = {"app.js": "text/javascript", "style.css": "text/css", "logo.svg": "image/svg+xml"}
        if name not in allowed:  # fixed allowlist: no path traversal possible
            return JSONResponse({"detail": "not found"}, status_code=404)
        return FileResponse(STATIC / name, media_type=allowed[name])

    return app
