"""Hosted-demo protection: inert by default, enforced when configured (api/deploy_guard.py)."""
import io
import os

os.environ["MEDGUARD_NO_AUTOLOAD"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import api.server as server  # noqa: E402
from api import deploy_guard  # noqa: E402


def img_bytes(fmt):
    b = io.BytesIO()
    Image.new("RGB", (64, 64), (90, 90, 90)).save(b, format=fmt)
    return b.getvalue()


@pytest.fixture()
def fresh_limiter(monkeypatch):
    monkeypatch.setattr(deploy_guard, "LIMITER", deploy_guard.Limiter())


def test_inert_without_configuration(monkeypatch, fresh_limiter):
    monkeypatch.delenv("MEDGUARD_ACCESS_CODE", raising=False)
    monkeypatch.delenv("MEDGUARD_RATE_LIMIT", raising=False)
    c = TestClient(server.app)
    assert c.get("/api/auth/status").json() == {"required": False, "ok": True, "rate_limited": False}
    assert c.get("/api/results").status_code == 200
    for _ in range(80):        # beyond every limit: nothing is throttled locally
        assert c.post("/api/text/assess", json={"message": "hi"}).status_code != 429


def test_access_code_flow(monkeypatch, fresh_limiter):
    monkeypatch.setenv("MEDGUARD_ACCESS_CODE", "demo-code-123")
    c = TestClient(server.app)
    assert c.get("/api/health").status_code == 200                       # status stays public
    r = c.get("/api/results")
    assert r.status_code == 401 and r.json()["detail"]["code"] == "auth_required"
    assert c.get("/api/examples/compatible/image").status_code == 401
    assert c.post("/api/auth/login", json={"code": "wrong"}).status_code == 401
    r = c.post("/api/auth/login", json={"code": "demo-code-123"})
    assert r.status_code == 200 and deploy_guard.COOKIE in r.cookies
    assert "demo-code-123" not in r.headers.get("set-cookie", "")       # the code itself is never sent back
    assert c.get("/api/results").status_code == 200
    assert c.get("/api/auth/status").json()["ok"] is True
    # cross-site POSTs (no custom header) are refused even with the cookie
    r = c.post("/api/text/assess", json={"message": "hi"})
    assert r.status_code == 403 and r.json()["detail"]["code"] == "bad_origin"


def test_tampered_or_expired_token_rejected(monkeypatch):
    monkeypatch.setenv("MEDGUARD_ACCESS_CODE", "x")
    tok = deploy_guard.issue_token()
    assert deploy_guard.valid_token(tok)
    assert not deploy_guard.valid_token(tok[:-1] + ("0" if tok[-1] != "0" else "1"))
    ts, nonce, _ = tok.split(".")
    old = f"{int(ts) - 8 * 86400}.{nonce}"
    import hashlib
    import hmac
    sig = hmac.new(deploy_guard._key(), old.encode(), hashlib.sha256).hexdigest()
    assert not deploy_guard.valid_token(f"{old}.{sig}")
    monkeypatch.setenv("MEDGUARD_ACCESS_CODE", "y")                       # changing the code revokes sessions
    assert not deploy_guard.valid_token(tok)


def test_rate_limit_and_daily_budget(monkeypatch, fresh_limiter):
    monkeypatch.delenv("MEDGUARD_ACCESS_CODE", raising=False)
    monkeypatch.setenv("MEDGUARD_RATE_LIMIT", "1")
    monkeypatch.setenv("MEDGUARD_DAILY_LLM_CAP", "3")
    c = TestClient(server.app)
    codes = [c.post("/api/text/assess", json={"message": "hi"}).status_code for _ in range(61)]
    assert 429 not in codes[:60] and codes[60] == 429
    r = [c.post("/api/chat", data={"message": "hello"}) for _ in range(4)]
    assert [x.status_code == 429 for x in r] == [False, False, False, True]
    assert r[3].json()["detail"]["code"] == "daily_budget_exhausted"


def test_only_png_and_jpeg_uploads(monkeypatch):
    monkeypatch.delenv("MEDGUARD_ACCESS_CODE", raising=False)
    for fmt in ("PNG", "JPEG"):
        deploy_guard.check_image_format(img_bytes(fmt))
    with pytest.raises(Exception) as e:
        deploy_guard.check_image_format(img_bytes("GIF"))
    assert e.value.status_code == 415
    with pytest.raises(Exception) as e:
        deploy_guard.check_image_format(b"not an image")
    assert e.value.status_code == 400


def test_login_limit_ignores_forged_forwarded_for(monkeypatch, fresh_limiter):
    monkeypatch.setenv("MEDGUARD_ACCESS_CODE", "demo-code-123")
    c = TestClient(server.app)
    codes = [c.post("/api/auth/login", json={"code": "wrong"}, headers={
        "X-MedGuard": "1", "X-Forwarded-For": f"10.0.0.{i}, 203.0.113.9"}).status_code for i in range(11)]
    assert codes[-1] == 429 and 429 not in codes[:10]
