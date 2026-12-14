"""End-to-end smoke tests for PA Agent Web Platform (T7).

Covers:
1. Single-process SPA + static asset serving, missing-dist hint page, JSON 404
   on unknown /api/* paths, and path traversal rejection.
2. Full PA_WEB_PASSWORD authentication lifecycle across all 7 API route groups.
3. ``pa-agent-web`` CLI options (``--host``, ``--port``, ``--reload``,
   ``--allow-unauthenticated-lan``, ``--static-dir``) and bind-safety guards.
4. Multi-stage Qt-free ``Dockerfile``, ``.dockerignore``, and ``docker-compose.yml``
   packaging verification.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from pa_agent.web.app import create_app
from pa_agent.web.auth import SESSION_COOKIE_NAME, resolve_auth_config
from pa_agent.web.routes.settings import SettingsService
from pa_agent.web.store import WebStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_dist_bundle(tmp_path: Path) -> Path:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>PA_WEB_SPA</div></body></html>",
        encoding="utf-8",
    )
    (assets_dir / "index-abc123.js").write_text("console.log('pa-web');", encoding="utf-8")
    (assets_dir / "index-abc123.css").write_text("body{color:#fff}", encoding="utf-8")
    (dist_dir / "favicon.ico").write_bytes(b"\x00\x00\x01\x00")
    return dist_dir


def test_single_process_spa_serves_all_five_routes_assets_and_json_404_for_api(
    tmp_path: Path,
) -> None:
    dist_dir = _make_dist_bundle(tmp_path)
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="",
        session_secret="smoke-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(auth_config=cfg, static_dir=dist_dir)

    with TestClient(app) as client:
        for route in (
            "/",
            "/history",
            "/scanner",
            "/backtest",
            "/settings",
            "/nested/client/route",
        ):
            resp = client.get(route)
            assert resp.status_code == 200, f"SPA route {route} returned {resp.status_code}"
            assert "text/html" in resp.headers.get("content-type", "")
            assert "PA_WEB_SPA" in resp.text
            assert "no-cache" in resp.headers.get("cache-control", "").lower()

        head_resp = client.head("/")
        assert head_resp.status_code == 200

        js = client.get("/assets/index-abc123.js")
        assert js.status_code == 200
        assert "pa-web" in js.text

        css = client.get("/assets/index-abc123.css")
        assert css.status_code == 200
        assert "body{color:#fff}" in css.text

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert fav.content == b"\x00\x00\x01\x00"

        # Missing static asset under /assets/ must return 404 (never HTML fallback)
        missing_asset = client.get("/assets/does-not-exist.js")
        assert missing_asset.status_code == 404
        assert "PA_WEB_SPA" not in missing_asset.text

        # Unmatched /api and /api/* always return uniform JSON 404 envelope
        for bad_api in ("/api", "/api/", "/api/nonexistent", "/api/v1/unknown/path"):
            resp = client.get(bad_api)
            assert resp.status_code == 404, f"{bad_api} returned {resp.status_code}"
            assert "application/json" in resp.headers.get("content-type", "")
            body = resp.json()
            assert body["error"]["code"] == "not_found"


def test_static_serving_rejects_path_traversal_and_symlink_escape(tmp_path: Path) -> None:
    dist_dir = _make_dist_bundle(tmp_path)
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    # Symlink inside dist_dir pointing outside static root
    escape_link = dist_dir / "escape_link.txt"
    try:
        os.symlink(outside_secret, escape_link)
        has_symlink = True
    except OSError:
        has_symlink = False

    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="",
        session_secret="smoke-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(auth_config=cfg, static_dir=dist_dir)

    with TestClient(app) as client:
        for attack_path in (
            "/%2e%2e/outside_secret.txt",
            "/nested/%2e%2e/%2e%2e/outside_secret.txt",
            "/assets/%2e%2e/outside_secret.txt",
            "/..%5coutside_secret.txt",
        ):
            resp = client.get(attack_path)
            assert resp.status_code in {400, 403, 404}, (
                f"Traversal path {attack_path!r} unexpectedly returned {resp.status_code}"
            )
            assert "TOP_SECRET_VALUE" not in resp.text

        if has_symlink:
            sym_resp = client.get("/escape_link.txt")
            assert sym_resp.status_code in {400, 403, 404}
            assert "TOP_SECRET_VALUE" not in sym_resp.text


def test_missing_frontend_dist_serves_developer_hint_while_keeping_api_functional(
    tmp_path: Path,
) -> None:
    missing_dist = tmp_path / "not_built_yet"
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password="",
        session_secret="smoke-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(auth_config=cfg, static_dir=missing_dist)

    with TestClient(app) as client:
        for ui_route in ("/", "/history", "/settings"):
            resp = client.get(ui_route)
            assert resp.status_code == 503
            assert "text/html" in resp.headers.get("content-type", "")
            assert "npm run build" in resp.text
            assert "/api/health" in resp.text

        # API routes still work normally even when web/dist is missing
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        bad_api = client.get("/api/does-not-exist")
        assert bad_api.status_code == 404
        assert bad_api.json()["error"]["code"] == "not_found"


def test_cli_supports_static_dir_override_and_enforces_bind_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pa_agent.web import cli

    dist_dir = _make_dist_bundle(tmp_path)
    captured_runs: list[tuple[object, dict[str, object]]] = []

    def _fake_uvicorn_run(app: object, **kwargs: object) -> None:
        captured_runs.append((app, kwargs))

    monkeypatch.setattr(cli.uvicorn, "run", _fake_uvicorn_run)

    # 1. Refuses 0.0.0.0 without password
    monkeypatch.delenv("PA_WEB_PASSWORD", raising=False)
    rc_refused = cli.main(["--host", "0.0.0.0", "--port", "8000"])
    assert rc_refused == 2
    assert not captured_runs
    err_out = capsys.readouterr().err
    assert "PA_WEB_PASSWORD" in err_out
    assert "--allow-unauthenticated-lan" in err_out

    # 2. Invalid port rejected cleanly
    rc_bad_port = cli.main(["--host", "127.0.0.1", "--port", "70000"])
    assert rc_bad_port == 2
    assert not captured_runs

    # 3. Accepts 0.0.0.0 with PA_WEB_PASSWORD and --static-dir override
    monkeypatch.setenv("PA_WEB_PASSWORD", "vps-strong-secret")
    rc_ok = cli.main(
        ["--host", "0.0.0.0", "--port", "8088", "--static-dir", str(dist_dir)]
    )
    assert rc_ok == 0
    assert len(captured_runs) == 1
    app_obj, run_kwargs = captured_runs[0]
    assert run_kwargs["host"] == "0.0.0.0"
    assert run_kwargs["port"] == 8088
    with TestClient(app_obj) as client:  # type: ignore[arg-type]
        assert client.get("/").status_code == 200
        assert "PA_WEB_SPA" in client.get("/").text
        assert client.get("/api/auth/status").json()["auth_mode"] == "password"

    # 4. Accepts 0.0.0.0 without password when --allow-unauthenticated-lan is passed
    captured_runs.clear()
    monkeypatch.delenv("PA_WEB_PASSWORD", raising=False)
    rc_lan = cli.main(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--allow-unauthenticated-lan",
            "--static-dir",
            str(dist_dir),
        ]
    )
    assert rc_lan == 0
    assert len(captured_runs) == 1
    lan_app, _ = captured_runs[0]
    with TestClient(lan_app) as client:  # type: ignore[arg-type]
        assert client.get("/api/auth/status").json()["auth_mode"] == "lan_unauthenticated"

    # 5. --reload passes static-dir through env to create_app_from_env()
    captured_runs.clear()
    rc_reload = cli.main(
        ["--host", "127.0.0.1", "--port", "8001", "--reload", "--static-dir", str(dist_dir)]
    )
    assert rc_reload == 0
    assert len(captured_runs) == 1
    target_str, reload_kwargs = captured_runs[0]
    assert target_str == "pa_agent.web.cli:create_app_from_env"
    assert reload_kwargs["factory"] is True
    assert reload_kwargs["reload"] is True
    reloaded_app = cli.create_app_from_env()
    with TestClient(reloaded_app) as client:  # type: ignore[arg-type]
        assert "PA_WEB_SPA" in client.get("/scanner").text


def test_password_auth_lifecycle_protects_all_seven_api_route_groups(
    tmp_path: Path,
) -> None:
    """E2E auth smoke: 401 before login -> login cookie -> all 7 groups OK -> logout -> 401."""
    dist_dir = _make_dist_bundle(tmp_path)
    records_dir = tmp_path / "records" / "pending"
    records_dir.mkdir(parents=True)
    web_store = WebStore(db_path=tmp_path / "logs" / "web_index.db")

    cfg = resolve_auth_config(
        host="0.0.0.0",
        password="e2e-vps-password",
        session_secret="e2e-session-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(
        auth_config=cfg,
        web_store=web_store,
        records_dir=records_dir,
        static_dir=dist_dir,
    )
    app.state.settings_service = SettingsService(
        settings_path=tmp_path / "config" / "settings.json"
    )

    protected_probes: tuple[tuple[str, str, int], ...] = (
        ("GET", "/api/market/sources", 200),
        ("GET", "/api/settings", 200),
        ("GET", "/api/analysis/runs/nonexistent-id", 404),
        ("GET", "/api/records", 200),
        ("GET", "/api/scanner/jobs", 200),
        ("GET", "/api/backtest/jobs", 200),
    )

    with TestClient(app) as client:
        # 1. Public health, auth/status, and SPA routes remain accessible before login
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["auth_mode"] == "password"

        status_before = client.get("/api/auth/status")
        assert status_before.status_code == 200
        assert status_before.json() == {
            "auth_required": True,
            "authenticated": False,
            "auth_mode": "password",
        }

        for spa_route in ("/", "/history", "/scanner", "/backtest", "/settings"):
            assert client.get(spa_route).status_code == 200

        # 2. All 6 protected API route groups + /api return uniform 401 when unauthenticated
        for method, path, _expected in protected_probes:
            resp = client.request(method, path)
            assert resp.status_code == 401, f"{method} {path} should require auth"
            assert resp.json()["error"]["code"] == "unauthorized"

        assert client.get("/api").status_code == 401
        assert client.get("/api/unknown").status_code == 401

        # 3. Login establishes HttpOnly SameSite=Lax cookie
        login_resp = client.post("/api/auth/login", json={"password": "e2e-vps-password"})
        assert login_resp.status_code == 200
        assert login_resp.json() == {"authenticated": True}
        set_cookie = login_resp.headers.get("set-cookie", "")
        assert f"{SESSION_COOKIE_NAME}=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=lax" in set_cookie.lower()

        assert client.get("/api/auth/status").json()["authenticated"] is True

        # 4. Authorized requests reach every single route group cleanly
        for method, path, expected_status in protected_probes:
            resp = client.request(method, path)
            assert resp.status_code == expected_status, (
                f"Authorized {method} {path} returned {resp.status_code}: {resp.text}"
            )

        # Settings endpoint masks secrets and never returns raw API key field
        settings_body = client.get("/api/settings").json()
        assert "has_api_key" in settings_body["provider"]
        assert "api_key" not in settings_body["provider"]

        # 5. Logout invalidates cookie and re-locks all protected groups
        logout_resp = client.post("/api/auth/logout")
        assert logout_resp.status_code == 200
        assert logout_resp.json() == {"authenticated": False}
        assert client.get("/api/auth/status").json()["authenticated"] is False

        for method, path, _expected in protected_probes:
            resp = client.request(method, path)
            assert resp.status_code == 401, f"{method} {path} should be locked after logout"


def test_docker_packaging_files_are_qt_free_multistage_and_mount_persistent_volumes() -> None:
    """Structural verification of .dockerignore, multi-stage Dockerfile, and docker-compose.yml."""
    dockerignore_path = REPO_ROOT / ".dockerignore"
    dockerfile_path = REPO_ROOT / "Dockerfile"
    compose_path = REPO_ROOT / "docker-compose.yml"

    assert dockerignore_path.is_file(), "Missing .dockerignore"
    assert dockerfile_path.is_file(), "Missing Dockerfile"
    assert compose_path.is_file(), "Missing docker-compose.yml"

    # 1. Verify .dockerignore excludes secrets, local runtime state, and build artifacts
    ignore_lines = {
        line.strip()
        for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_pattern in (
        ".git",
        ".venv",
        "web/node_modules",
        "web/dist",
        "logs/*",
        "records/*",
        "experience/*",
        "trade_records/*",
        "config/settings.json",
        "config/secret.key",
        "config/.web_secret",
        "__pycache__",
    ):
        assert required_pattern in ignore_lines, (
            f".dockerignore missing required exclusion: {required_pattern!r}"
        )
    assert "README.md" not in ignore_lines, "pyproject.toml requires README.md during pip install"
    assert "prompt_engineering" not in ignore_lines
    assert "prompt_engineering/" not in ignore_lines

    # 2. Verify multi-stage Qt-free Dockerfile
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    dockerfile_lower = dockerfile_text.lower()
    from_lines = [
        line.strip()
        for line in dockerfile_text.splitlines()
        if line.strip().upper().startswith("FROM ")
    ]
    assert len(from_lines) >= 2, f"Expected multi-stage Dockerfile, got {from_lines}"
    assert "node:22-slim" in from_lines[0].lower()
    assert "python:3.11-slim" in from_lines[1].lower()

    assert "npm ci" in dockerfile_text
    assert "npm run build" in dockerfile_text
    assert ".[web]" in dockerfile_text
    assert "COPY --from=" in dockerfile_text and "/app/web/dist" in dockerfile_text
    assert "prompt_engineering" in dockerfile_text
    assert "EXPOSE 8000" in dockerfile_text
    assert "HEALTHCHECK" in dockerfile_text
    assert "http://127.0.0.1:8000/api/health" in dockerfile_text
    assert "pa-agent-web" in dockerfile_text
    assert "--host" in dockerfile_text and "0.0.0.0" in dockerfile_text

    for forbidden_qt in ("pyqt6", "pyqtgraph", "libqt", "qt6", ".[desktop]", ".[dev]"):
        assert forbidden_qt not in dockerfile_lower, (
            f"Dockerfile must stay strictly Qt-free; found {forbidden_qt!r}"
        )

    for runtime_dir in (
        "config",
        "records/pending",
        "experience",
        "logs/scanner",
        "logs/backtest",
        "trade_records",
    ):
        assert runtime_dir in dockerfile_text, (
            f"Dockerfile should create runtime mount directory {runtime_dir!r}"
        )

    # 3. Verify docker-compose.yml YAML syntax, volumes, restart policy, and env vars
    compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(compose_data, dict)
    services = compose_data.get("services")
    assert isinstance(services, dict) and services, "docker-compose.yml must define services"
    svc = next(iter(services.values()))
    assert svc.get("restart") == "unless-stopped"

    ports = [str(p) for p in svc.get("ports", [])]
    assert "${PA_WEB_PORT:-8000}:8000" in ports, f"Expected 8000 port mapping, got {ports}"

    volumes = set(svc.get("volumes", []))
    for expected_mount in (
        "./config:/app/config",
        "./records:/app/records",
        "./experience:/app/experience",
        "./logs:/app/logs",
        "./trade_records:/app/trade_records",
    ):
        assert expected_mount in volumes, (
            f"docker-compose.yml missing volume mount {expected_mount!r}"
        )

    env = svc.get("environment", {})
    if isinstance(env, dict):
        env_keys = set(env.keys())
        tz_val = str(env.get("TZ", ""))
    else:
        env_keys = {str(item).split("=", 1)[0] for item in env}
        tz_val = " ".join(str(item) for item in env)

    assert "PA_WEB_PASSWORD" in env_keys
    assert "PA_WEB_SESSION_SECRET" in env_keys
    assert "TZ" in env_keys and "Asia/Shanghai" in tz_val

