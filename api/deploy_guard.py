"""Protection for a hosted demo: access code, rate limits, a daily model-call budget, upload types.

Everything here is inert unless configured through environment variables, so local use and the
test suite behave exactly as before:

    MEDGUARD_ACCESS_CODE   shared demo access code; when set, every /api route except
                           /api/health and /api/auth/* needs a signed session cookie
    MEDGUARD_RATE_LIMIT    "1" to enable per-client rate limits (always on with an access code)
    MEDGUARD_DAILY_LLM_CAP model-calling requests allowed per UTC day across all users (default 400;
                           Gemini's free tier allows about 500 requests a day)

The access code and cookie key never leave the server and are never logged.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

COOKIE = "mg_session"
SESSION_DAYS = 7
ALLOWED_FORMATS = {"PNG", "JPEG"}
OPEN_PATHS = {"/api/health", "/api/auth/status", "/api/auth/login"}

# (window seconds, max requests) per client; several windows per route
LIMITS = {
    "/api/chat": [(60, 12), (86400, 150)],
    "/api/assess": [(60, 30), (86400, 600)],
    "/api/text/assess": [(60, 60)],
    "/api/auth/login": [(600, 10)],
}


def access_code() -> str | None:
    c = os.environ.get("MEDGUARD_ACCESS_CODE", "").strip()
    return c or None


def rate_limits_on() -> bool:
    return access_code() is not None or os.environ.get("MEDGUARD_RATE_LIMIT") == "1"


def _key() -> bytes:
    return hashlib.sha256(("medguard-session:" + (access_code() or "")).encode()).digest()


def issue_token() -> str:
    body = f"{int(time.time())}.{secrets.token_urlsafe(12)}"
    return body + "." + hmac.new(_key(), body.encode(), hashlib.sha256).hexdigest()


def valid_token(tok: str | None) -> bool:
    if not tok or tok.count(".") != 2:
        return False
    body, sig = tok.rsplit(".", 1)
    if not hmac.compare_digest(sig, hmac.new(_key(), body.encode(), hashlib.sha256).hexdigest()):
        return False
    try:
        return time.time() - int(body.split(".")[0]) < SESSION_DAYS * 86400
    except ValueError:
        return False


def client_id(request: Request) -> str:
    tok = request.cookies.get(COOKIE)
    if tok and valid_token(tok):
        return "s:" + tok.rsplit(".", 1)[0]
    # One trusted proxy sits in front (the host's ingress) and appends the real peer last;
    # earlier entries are whatever the caller sent, so they must not pick the rate-limit bucket.
    fwd = request.headers.get("x-forwarded-for", "")
    return "ip:" + (fwd.split(",")[-1].strip() if fwd else (request.client.host if request.client else "?"))


class Limiter:
    def __init__(self):
        self.lock = threading.Lock()
        self.hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self.day, self.llm_today = None, 0

    def check(self, route: str, who: str) -> str | None:
        rules = LIMITS.get(route)
        if not rules:
            return None
        now = time.time()
        with self.lock:
            q = self.hits[(route, who)]
            longest = max(w for w, _ in rules)
            while q and now - q[0] > longest:
                q.popleft()
            for window, n in rules:
                if sum(1 for t in q if now - t <= window) >= n:
                    span = "minute" if window <= 60 else "10 minutes" if window <= 600 else "day"
                    return f"Too many requests: at most {n} per {span} for this demo. Please wait and try again."
            q.append(now)
        return None

    def take_llm_budget(self) -> bool:
        cap = int(os.environ.get("MEDGUARD_DAILY_LLM_CAP", "400"))
        today = datetime.now(timezone.utc).date()
        with self.lock:
            if self.day != today:
                self.day, self.llm_today = today, 0
            if self.llm_today >= cap:
                return False
            self.llm_today += 1
            return True


LIMITER = Limiter()


def _deny(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"detail": {"code": code, "message": message}}, status_code=status)


async def guard(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/"):
        if access_code() is not None and path not in OPEN_PATHS:
            if not valid_token(request.cookies.get(COOKIE)):
                return _deny(401, "auth_required", "Enter the demo access code to use this deployment.")
            if request.method == "POST" and request.headers.get("x-medguard") != "1":
                return _deny(403, "bad_origin", "Requests must come from the MedGuard web app.")
        if rate_limits_on():
            msg = LIMITER.check(path, client_id(request))
            if msg:
                return _deny(429, "rate_limited", msg)
            if path == "/api/chat" and not LIMITER.take_llm_budget():
                return _deny(429, "daily_budget_exhausted",
                             "This demo has used its model-call budget for today (UTC). Try again tomorrow; the gates "
                             "still work in the Image Reliability Lab.")
    return await call_next(request)


def check_image_format(data: bytes) -> None:
    """Accept PNG and JPEG only (the formats of the scans the gate was trained on)."""
    try:
        fmt = Image.open(io.BytesIO(data)).format
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, {"code": "unreadable_image", "message": "The file could not be read as an image."})
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, {"code": "unsupported_format", "message": f"{fmt} images are not supported; upload PNG or JPEG."})


def secure_cookie(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
