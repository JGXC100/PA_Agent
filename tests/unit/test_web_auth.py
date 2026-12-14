"""Tests for PA Agent Web adaptive authentication, cookie signing, rate limiting, and bind safety."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pa_agent.web.app import create_app
from pa_agent.web.auth import (
    SESSION_COOKIE_NAME,
    AuthService,
    UnsafeBindConfigError,
    resolve_auth_config,
)


class _ManualClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_local_open_mode_allows_loopback_without_password(tmp_path: Path) -> None:
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="",
        session_secret="",
        secret_path=tmp_path / ".web_secret",
    )
    assert cfg.mode == "local_open"
    assert cfg.auth_required is False

    app = create_app(auth_config=cfg)
    with TestClient(app) as client:
        status_resp = client.get("/api/auth/status")
        assert status_resp.status_code == 200
        assert status_resp.json() == {
            "auth_required": False,
            "authenticated": True,
            "auth_mode": "local_open",
        }

        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["auth_mode"] == "local_open"

        sources = client.get("/api/market/sources")
        assert sources.status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.50"])
def test_non_loopback_without_password_refuses_startup_unless_overridden(
    host: str, tmp_path: Path
) -> None:
    with pytest.raises(UnsafeBindConfigError, match="PA_WEB_PASSWORD"):
        resolve_auth_config(
            host=host,
            password="",
            allow_unauthenticated_lan=False,
            secret_path=tmp_path / ".web_secret",
        )

    overridden = resolve_auth_config(
        host=host,
        password="",
        allow_unauthenticated_lan=True,
        secret_path=tmp_path / ".web_secret",
    )
    assert overridden.mode == "lan_unauthenticated"
    assert overridden.auth_required is False


def test_non_loopback_with_password_enforces_password_mode(tmp_path: Path) -> None:
    cfg = resolve_auth_config(
        host="0.0.0.0",
        password="s3cr3t-password",
        secret_path=tmp_path / ".web_secret",
    )
    assert cfg.mode == "password"
    assert cfg.auth_required is True


def test_secret_file_persisted_with_0600_and_survives_restart(tmp_path: Path) -> None:
    secret_file = tmp_path / "nested" / ".web_secret"
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="my-strong-password",
        session_secret="",
        secret_path=secret_file,
    )
    svc1 = AuthService(cfg)
    token = svc1.issue_session_token()

    assert secret_file.is_file()
    if os.name == "posix":
        mode = stat.S_IMODE(secret_file.stat().st_mode)
        assert mode == 0o600

    # New AuthService instance loads the same secret and validates previously issued cookie
    svc2 = AuthService(cfg)
    assert svc2.verify_session_token(token) is True
    assert svc2.verify_session_token(token + "tampered") is False


def test_password_mode_blocks_protected_routes_and_supports_cookie_lifecycle(
    tmp_path: Path,
) -> None:
    clock = _ManualClock()
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="correct-horse-battery",
        session_secret="fixed-test-secret",
        secret_path=tmp_path / ".web_secret",
        session_ttl_s=3600,
    )
    auth_service = AuthService(cfg, time_fn=clock, monotonic_fn=clock)
    app = create_app(auth_service=auth_service)

    with TestClient(app) as client:
        # Unauthenticated status and health are exempt
        assert client.get("/api/health").status_code == 200
        status_before = client.get("/api/auth/status")
        assert status_before.status_code == 200
        assert status_before.json() == {
            "auth_required": True,
            "authenticated": False,
            "auth_mode": "password",
        }

        # Protected API returns uniform 401 envelope
        blocked = client.get("/api/market/sources")
        assert blocked.status_code == 401
        err = blocked.json()["error"]
        assert err["code"] == "unauthorized"
        assert isinstance(err["message"], str) and err["message"]

        # Wrong password -> 401
        bad_login = client.post("/api/auth/login", json={"password": "wrong"})
        assert bad_login.status_code == 401
        assert bad_login.json()["error"]["code"] == "invalid_credentials"

        # Valid login over HTTP sets HttpOnly SameSite=Lax cookie (no Secure on plain HTTP)
        ok_login = client.post(
            "/api/auth/login",
            json={"password": "correct-horse-battery"},
        )
        assert ok_login.status_code == 200
        assert ok_login.json() == {"authenticated": True}
        set_cookie = ok_login.headers.get("set-cookie", "")
        assert f"{SESSION_COOKIE_NAME}=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=lax" in set_cookie.lower()
        assert "secure" not in set_cookie.lower()

        # Authenticated session passes status & protected routes
        assert client.get("/api/auth/status").json()["authenticated"] is True
        assert client.get("/api/market/sources").status_code == 200

        # Expired session is rejected
        clock.advance(3601)
        assert client.get("/api/market/sources").status_code == 401

        # Re-login and logout clears access
        relogin = client.post("/api/auth/login", json={"password": "correct-horse-battery"})
        assert relogin.status_code == 200
        assert client.get("/api/market/sources").status_code == 200

        logout = client.post("/api/auth/logout")
        assert logout.status_code == 200
        assert logout.json() == {"authenticated": False}
        assert client.get("/api/market/sources").status_code == 401

    # Reverse-proxy HTTPS automatically marks cookie Secure
    with TestClient(app, base_url="https://testserver") as https_client:
        https_login = https_client.post(
            "/api/auth/login",
            json={"password": "correct-horse-battery"},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert https_login.status_code == 200
        https_cookie = https_login.headers.get("set-cookie", "")
        assert "secure" in https_cookie.lower()
        assert https_client.get("/api/market/sources").status_code == 200


def test_login_rate_limiting_blocks_after_repeated_failures_and_recovers(
    tmp_path: Path,
) -> None:
    clock = _ManualClock()
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="secret",
        session_secret="rate-limit-secret",
        secret_path=tmp_path / ".web_secret",
        max_login_failures=5,
        lockout_base_s=30,
    )
    auth_service = AuthService(cfg, time_fn=clock, monotonic_fn=clock)
    app = create_app(auth_service=auth_service)

    with TestClient(app) as client:
        for _ in range(5):
            r = client.post("/api/auth/login", json={"password": "wrong"})
            assert r.status_code == 401

        # 6th attempt hits rate limit even with correct password
        limited = client.post("/api/auth/login", json={"password": "secret"})
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limited"
        assert int(limited.headers["Retry-After"]) >= 1

        # After backoff window elapses, valid login succeeds and resets failures
        clock.advance(31)
        ok = client.post("/api/auth/login", json={"password": "secret"})
        assert ok.status_code == 200
        assert ok.json() == {"authenticated": True}


def test_spoofed_x_forwarded_for_cannot_bypass_lockout_by_default(
    tmp_path: Path,
) -> None:
    clock = _ManualClock()
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="secret",
        session_secret="xff-default-secret",
        secret_path=tmp_path / ".web_secret",
        max_login_failures=5,
        lockout_base_s=30,
    )
    assert cfg.trust_proxy_headers is False
    auth_service = AuthService(cfg, time_fn=clock, monotonic_fn=clock)
    app = create_app(auth_service=auth_service)

    with TestClient(app) as client:
        for idx in range(5):
            r = client.post(
                "/api/auth/login",
                json={"password": "wrong"},
                headers={"X-Forwarded-For": f"198.51.100.{idx + 1}"},
            )
            assert r.status_code == 401

        # 6th attempt with yet another spoofed X-Forwarded-For MUST still be rate limited
        limited = client.post(
            "/api/auth/login",
            json={"password": "secret"},
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limited"


def test_trust_proxy_headers_respects_rightmost_non_trusted_hop_and_env_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _ManualClock()
    monkeypatch.setenv("PA_WEB_TRUST_PROXY", "1")
    cfg = resolve_auth_config(
        host="0.0.0.0",
        password="secret",
        session_secret="xff-trusted-secret",
        secret_path=tmp_path / ".web_secret",
        max_login_failures=5,
        lockout_base_s=30,
    )
    assert cfg.trust_proxy_headers is True
    auth_service = AuthService(cfg, time_fn=clock, monotonic_fn=clock)
    app = create_app(auth_service=auth_service)

    with TestClient(app) as client:
        # Attacker rotates the leftmost spoofed hop, while proxy appends real IP 203.0.113.10
        for idx in range(5):
            r = client.post(
                "/api/auth/login",
                json={"password": "wrong"},
                headers={"X-Forwarded-For": f"10.0.0.{idx}, 203.0.113.10"},
            )
            assert r.status_code == 401

        # Same real client IP is locked out even with a new spoofed leftmost hop
        blocked = client.post(
            "/api/auth/login",
            json={"password": "secret"},
            headers={"X-Forwarded-For": "1.2.3.4, 203.0.113.10"},
        )
        assert blocked.status_code == 429

        # A distinct real client IP behind the proxy is not blocked
        other_client = client.post(
            "/api/auth/login",
            json={"password": "secret"},
            headers={"X-Forwarded-For": "203.0.113.20"},
        )
        assert other_client.status_code == 200
        assert other_client.json() == {"authenticated": True}


def test_rate_limiter_prunes_expired_buckets_and_caps_tracked_keys(tmp_path: Path) -> None:
    clock = _ManualClock()
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="secret",
        session_secret="bounded-secret",
        secret_path=tmp_path / ".web_secret",
        max_login_failures=3,
        lockout_base_s=30,
        lockout_max_s=60,
        max_rate_limit_keys=10,
        rate_limit_ttl_s=120,
    )
    svc = AuthService(cfg, time_fn=clock, monotonic_fn=clock)

    # Rotating IPs cannot grow memory unboundedly beyond max_rate_limit_keys
    for i in range(50):
        svc.record_login_failure(f"203.0.113.{i}")
    assert svc.tracked_rate_limit_count <= 10

    # Advancing past TTL prunes expired buckets cleanly
    clock.advance(121)
    svc.record_login_failure("198.51.100.1")
    assert svc.tracked_rate_limit_count == 1
    assert svc.check_rate_limit("203.0.113.49") is None


def test_cli_refuses_unsafe_lan_bind_without_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pa_agent.web.cli import main as web_main

    monkeypatch.delenv("PA_WEB_PASSWORD", raising=False)
    rc = web_main(["--host", "0.0.0.0", "--port", "8000"])
    assert rc != 0
    captured = capsys.readouterr()
    assert "PA_WEB_PASSWORD" in captured.err
    assert "--allow-unauthenticated-lan" in captured.err


def test_spa_fallback_serves_html_for_ui_routes_and_json_404_for_unknown_api(
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><div id='root'>PA</div>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="pw",
        session_secret="sec",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(auth_config=cfg, static_dir=dist_dir)

    with TestClient(app) as client:
        # Static SPA routes stay accessible so login screen can render
        root = client.get("/")
        assert root.status_code == 200
        assert "<div id='root'>PA</div>" in root.text

        nested = client.get("/history")
        assert nested.status_code == 200
        assert "<div id='root'>PA</div>" in nested.text

        asset = client.get("/assets/app.js")
        assert asset.status_code == 200
        assert "console.log('ok')" in asset.text

        # Unmatched /api/* returns 401 unauthenticated, and 404 JSON envelope once logged in
        assert client.get("/api/nonexistent").status_code == 401
        assert client.post("/api/auth/login", json={"password": "pw"}).status_code == 200
        missing_api = client.get("/api/nonexistent")
        assert missing_api.status_code == 404
        assert missing_api.json()["error"]["code"] == "not_found"
