"""Integration tests for Web Settings REST API, secret custody, validation, and probes."""
from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import pa_agent.util.logging as logging_module
from pa_agent.ai.provider import ProviderProbeResult
from pa_agent.config.settings import (
    AIProviderSettings,
    FeishuSettings,
    GeneralSettings,
    PushPlusSettings,
    Settings,
    TushareSettings,
    load_settings,
    save_settings,
)
from pa_agent.data.kline_adjust import get_kline_adjust, set_kline_adjust
from pa_agent.notify import NotifyTestResult
from pa_agent.security import ENCRYPTED_PREFIX
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.routes.settings import SettingsService


def _make_seeded_settings(path: Path) -> Settings:
    s = Settings(
        provider=AIProviderSettings(
            model="mimo-v2.5-pro",
            base_url="https://api.xiaomimimo.com/v1",
            api_key="sk-seeded-api-key-9876",
            thinking=True,
            reasoning_effort="medium",
            context_window=256_000,
        ),
        general=GeneralSettings(
            analysis_bar_count=120,
            kline_adjust="qfq",
            decision_stance="balanced",
            decision_flow_default_zoom_pct=420,
            stream_pane_font_pt=15,
        ),
        feishu=FeishuSettings(
            enabled=True,
            webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/feishu-hook-secret-1234",
            secret="feishu-sign-secret-5678",
            app_id="cli_demo_app",
            app_secret="feishu-app-secret-4321",
            notify_on_order_only=True,
        ),
        pushplus=PushPlusSettings(
            enabled=True,
            token="pushplus-live-token-2468",
        ),
        tushare=TushareSettings(
            token="tushare-live-token-1357",
        ),
    )
    save_settings(s, path)
    return s


def _create_test_app(
    tmp_path: Path,
    *,
    settings_path: Path | None = None,
    ai_probe_fn: Any = None,
    feishu_test_fn: Any = None,
    pushplus_test_fn: Any = None,
    password: str = "",
):
    cfg = resolve_auth_config(
        host="127.0.0.1",
        password=password,
        session_secret="settings-test-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(auth_config=cfg, static_dir=None)
    app.state.settings_service = SettingsService(
        settings_path=settings_path or (tmp_path / "settings.json"),
        ai_probe_fn=ai_probe_fn,
        feishu_test_fn=feishu_test_fn,
        pushplus_test_fn=pushplus_test_fn,
    )
    return app


def test_get_settings_returns_masked_credentials_and_resolved_provider_profile(
    tmp_path: Path,
) -> None:
    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    app = _create_test_app(tmp_path, settings_path=settings_path)

    with TestClient(app) as client:
        resp = client.get("/api/settings")

    assert resp.status_code == 200
    raw_body = resp.text
    for secret in (
        "sk-seeded-api-key-9876",
        "feishu-hook-secret-1234",
        "feishu-sign-secret-5678",
        "feishu-app-secret-4321",
        "pushplus-live-token-2468",
        "tushare-live-token-1357",
    ):
        assert secret not in raw_body

    data = resp.json()
    assert data["provider"]["model"] == "mimo-v2.5-pro"
    assert data["provider"]["base_url"] == "https://api.xiaomimimo.com/v1"
    assert data["provider"]["has_api_key"] is True
    assert data["provider"]["api_key_masked"] == "sk-****9876"
    assert "api_key" not in data["provider"]

    profile = data["provider_profile"]
    assert profile["provider_id"] == "mimo"
    assert profile["display_name"] == "MiMo"
    assert profile["preserve_assistant_reasoning"] is True
    assert profile["uses_mimo_reasoning_cache"] is True
    assert profile["max_output_tokens"] > 0
    assert "MiMo" in profile["status_label"]

    assert len(data["provider_presets"]) >= 5
    assert any(p["id"] == "deepseek" for p in data["provider_presets"])

    assert data["feishu"]["has_webhook_url"] is True
    assert data["feishu"]["webhook_url_masked"] == "https://open.feishu.cn/****1234"
    assert "webhook_url" not in data["feishu"]
    assert data["feishu"]["has_secret"] is True
    assert data["feishu"]["secret_masked"] == "****5678"
    assert "secret" not in data["feishu"]
    assert data["feishu"]["app_id"] == "cli_demo_app"
    assert data["feishu"]["has_app_secret"] is True
    assert data["feishu"]["app_secret_masked"] == "****4321"

    assert data["pushplus"]["enabled"] is True
    assert data["pushplus"]["has_token"] is True
    assert data["pushplus"]["token_masked"] == "****2468"

    assert data["tushare"]["has_token"] is True
    assert data["tushare"]["token_masked"] == "****1357"


def test_put_settings_preserves_secrets_on_blank_or_masked_and_desktop_fields(
    tmp_path: Path,
) -> None:
    prev_adjust = get_kline_adjust()
    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    app = _create_test_app(tmp_path, settings_path=settings_path)

    try:
        with TestClient(app) as client:
            initial = client.get("/api/settings").json()
            resp = client.put(
                "/api/settings",
                json={
                    "provider": {
                        "model": "deepseek-reasoner",
                        "base_url": "https://api.deepseek.com",
                        "api_key": initial["provider"]["api_key_masked"],
                        "thinking": True,
                        "reasoning_effort": "high",
                    },
                    "general": {
                        "analysis_bar_count": 180,
                        "kline_adjust": "hfq",
                        "decision_stance": "aggressive",
                    },
                    "validation": {
                        "normalization_mode": "strict",
                    },
                    "feishu": {
                        "enabled": True,
                        "webhook_url": "",
                        "secret": initial["feishu"]["secret_masked"],
                        "app_secret": "   ",
                    },
                    "pushplus": {
                        "enabled": True,
                        "token": initial["pushplus"]["token_masked"],
                    },
                },
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["provider_profile"]["provider_id"] == "deepseek"
        assert body["provider"]["has_api_key"] is True
        assert body["provider"]["api_key_masked"] == "sk-****9876"
        assert body["general"]["kline_adjust"] == "hfq"
        assert body["general"]["analysis_bar_count"] == 180
        assert body["general"]["decision_stance"] == "aggressive"
        assert body["validation"]["normalization_mode"] == "strict"

        # Hot-applied in process immediately without restart.
        assert get_kline_adjust() == "hfq"

        # Reload via shared desktop loader: all previous secrets and desktop-only fields preserved.
        reloaded = load_settings(settings_path)
        assert reloaded.provider.api_key == "sk-seeded-api-key-9876"
        assert (
            reloaded.feishu.webhook_url
            == "https://open.feishu.cn/open-apis/bot/v2/hook/feishu-hook-secret-1234"
        )
        assert reloaded.feishu.secret == "feishu-sign-secret-5678"
        assert reloaded.feishu.app_secret == "feishu-app-secret-4321"
        assert reloaded.pushplus.token == "pushplus-live-token-2468"
        assert reloaded.tushare.token == "tushare-live-token-1357"
        assert reloaded.general.decision_flow_default_zoom_pct == 420
        assert reloaded.general.stream_pane_font_pt == 15
    finally:
        set_kline_adjust(prev_adjust)


def test_put_settings_encrypts_new_secrets_on_disk_hot_updates_logging_and_supports_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_file = tmp_path / "pa_agent.log"
    monkeypatch.setattr(logging_module, "LOG_FILE_PATH", log_file)
    for name in ("", "urllib3", "openai", "httpx"):
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            lg.removeHandler(h)
    logging_module.configure_logging(api_key="")

    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    app = _create_test_app(tmp_path, settings_path=settings_path)

    new_api_key = "sk-rotated-web-secret-7788"
    new_feishu_secret = "feishu-new-sign-6655"
    new_pp_token = "pushplus-new-token-3344"

    with TestClient(app) as client:
        resp = client.put(
            "/api/settings",
            json={
                "provider": {
                    "model": "deepseek-flash",
                    "base_url": "https://api.deepseek.com",
                    "api_key": new_api_key,
                },
                "feishu": {
                    "secret": new_feishu_secret,
                    "clear_app_secret": True,
                },
                "pushplus": {
                    "enabled": True,
                    "token": new_pp_token,
                },
            },
        )

    assert resp.status_code == 200
    assert new_api_key not in resp.text
    assert new_feishu_secret not in resp.text
    assert new_pp_token not in resp.text
    data = resp.json()
    assert data["provider"]["api_key_masked"] == "sk-****7788"
    assert data["feishu"]["secret_masked"] == "****6655"
    assert data["feishu"]["has_app_secret"] is False
    assert data["pushplus"]["token_masked"] == "****3344"

    # Disk file stores encrypted values only; secret.key has 0600 perms.
    disk_raw = settings_path.read_text(encoding="utf-8")
    assert new_api_key not in disk_raw
    assert new_feishu_secret not in disk_raw
    assert new_pp_token not in disk_raw
    disk_json = json.loads(disk_raw)
    assert disk_json["provider"]["api_key"].startswith(ENCRYPTED_PREFIX)
    assert disk_json["feishu"]["secret"].startswith(ENCRYPTED_PREFIX)
    assert disk_json["pushplus"]["token"].startswith(ENCRYPTED_PREFIX)
    key_file = tmp_path / "secret.key"
    assert key_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600

    reloaded = load_settings(settings_path)
    assert reloaded.provider.api_key == new_api_key
    assert reloaded.feishu.secret == new_feishu_secret
    assert reloaded.feishu.app_secret == ""
    assert reloaded.pushplus.token == new_pp_token

    # Log formatter hot-updated to redact rotated secrets.
    logging.getLogger("pa_agent.web.routes.settings").error(
        "probe fail key=%s sec=%s pp=%s", new_api_key, new_feishu_secret, new_pp_token
    )
    for h in logging.getLogger().handlers:
        h.flush()
    log_text = log_file.read_text(encoding="utf-8")
    assert new_api_key not in log_text
    assert new_feishu_secret not in log_text
    assert new_pp_token not in log_text


def test_put_settings_rejects_invalid_inputs_and_masks_secrets_in_errors(
    tmp_path: Path,
) -> None:
    settings_path = tmp_path / "settings.json"
    save_settings(Settings(), settings_path)
    app = _create_test_app(tmp_path, settings_path=settings_path)

    secret_in_bad_req = "sk-must-not-echo-9999"
    bad_hook = "ftp://evil.example.com/secret-hook-8888"

    with TestClient(app) as client:
        # 1. Invalid base_url
        r1 = client.put(
            "/api/settings",
            json={
                "provider": {
                    "model": "deepseek-flash",
                    "base_url": "not-a-valid-url",
                    "api_key": secret_in_bad_req,
                }
            },
        )
        assert r1.status_code == 422
        assert r1.json()["error"]["code"] == "invalid_provider_config"
        assert secret_in_bad_req not in r1.text

        # 2. Out-of-range bar count (Pydantic validation error must not leak api_key)
        r2 = client.put(
            "/api/settings",
            json={
                "provider": {"api_key": secret_in_bad_req},
                "general": {"analysis_bar_count": 999999},
            },
        )
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "validation_error"
        assert secret_in_bad_req not in r2.text

        # 3. Invalid Feishu webhook URL scheme
        r3 = client.put(
            "/api/settings",
            json={"feishu": {"webhook_url": bad_hook}},
        )
        assert r3.status_code == 422
        assert r3.json()["error"]["code"] == "invalid_feishu_webhook"
        assert bad_hook not in r3.text

        # 4. Enabling PushPlus without token
        r4 = client.put(
            "/api/settings",
            json={"pushplus": {"enabled": True, "token": ""}},
        )
        assert r4.status_code == 422
        assert r4.json()["error"]["code"] == "missing_pushplus_token"

        # 5. Swapped model and base_url rejected with shared hint
        r5 = client.put(
            "/api/settings",
            json={
                "provider": {
                    "model": "https://api.deepseek.com",
                    "base_url": "deepseek-flash",
                }
            },
        )
        assert r5.status_code == 422
        assert "填反" in r5.json()["error"]["message"]

        # 6. Malformed provider payload containing api_key scrubs api_key in 422 detail
        r6 = client.put(
            "/api/settings",
            json={
                "provider": {
                    "api_key": secret_in_bad_req,
                    "unexpected_extra": "boom",
                }
            },
        )
        assert r6.status_code == 422
        assert secret_in_bad_req not in r6.text


def test_post_test_ai_uses_saved_or_draft_provider_and_masks_secret(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    seen_providers: list[AIProviderSettings] = []

    def _fake_probe(provider_cfg: AIProviderSettings) -> ProviderProbeResult:
        seen_providers.append(provider_cfg)
        return ProviderProbeResult(
            ok=True,
            provider_id="mimo",
            display_name="MiMo",
            model=provider_cfg.model,
            latency_ms=142,
            reply_preview="OK",
            message=f"连接成功 (leak check {provider_cfg.api_key})",
        )

    app = _create_test_app(tmp_path, settings_path=settings_path, ai_probe_fn=_fake_probe)

    with TestClient(app) as client:
        # 0. Bodyless POST probes currently persisted decrypted settings.
        r0 = client.post("/api/settings/test-ai")
        assert r0.status_code == 200
        assert r0.json()["ok"] is True

        # 1. Empty payload probes currently persisted decrypted settings.
        r1 = client.post("/api/settings/test-ai", json={})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["ok"] is True
        assert d1["latency_ms"] == 142
        assert "sk-seeded-api-key-9876" not in r1.text
        assert seen_providers[-1].api_key == "sk-seeded-api-key-9876"

        # 2. Draft override with masked key falls back to saved key without modifying disk.
        r2 = client.post(
            "/api/settings/test-ai",
            json={
                "model": "deepseek-flash",
                "base_url": "https://api.deepseek.com",
                "api_key": "sk-****9876",
            },
        )
        assert r2.status_code == 200
        assert seen_providers[-1].model == "deepseek-flash"
        assert seen_providers[-1].api_key == "sk-seeded-api-key-9876"
        assert load_settings(settings_path).provider.model == "mimo-v2.5-pro"


def test_post_test_notify_dispatches_feishu_and_pushplus_and_masks_secrets(
    tmp_path: Path,
) -> None:
    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    feishu_calls: list[tuple[str, str]] = []
    pushplus_calls: list[str] = []

    def _fake_feishu(*, webhook_url: str, secret: str) -> NotifyTestResult:
        feishu_calls.append((webhook_url, secret))
        return NotifyTestResult(
            ok=True,
            channel="feishu",
            latency_ms=88,
            message=f"ok url={webhook_url} sec={secret}",
        )

    def _fake_pushplus(*, token: str) -> NotifyTestResult:
        pushplus_calls.append(token)
        return NotifyTestResult(
            ok=False,
            channel="pushplus",
            latency_ms=55,
            error_code="900",
            message=f"bad token={token}",
        )

    app = _create_test_app(
        tmp_path,
        settings_path=settings_path,
        feishu_test_fn=_fake_feishu,
        pushplus_test_fn=_fake_pushplus,
    )

    with TestClient(app) as client:
        rf = client.post("/api/settings/test-notify", json={"channel": "feishu"})
        assert rf.status_code == 200
        assert rf.json()["ok"] is True
        assert rf.json()["channel"] == "feishu"
        assert "feishu-hook-secret-1234" not in rf.text
        assert "feishu-sign-secret-5678" not in rf.text
        assert feishu_calls == [
            (
                "https://open.feishu.cn/open-apis/bot/v2/hook/feishu-hook-secret-1234",
                "feishu-sign-secret-5678",
            )
        ]

        rp = client.post("/api/settings/test-notify", json={"channel": "pushplus"})
        assert rp.status_code == 200
        assert rp.json()["ok"] is False
        assert rp.json()["error_code"] == "900"
        assert "pushplus-live-token-2468" not in rp.text
        assert pushplus_calls == ["pushplus-live-token-2468"]

        # Unsupported channel returns 422.
        bad = client.post("/api/settings/test-notify", json={"channel": "sms"})
        assert bad.status_code == 422


def test_settings_endpoints_require_auth_when_password_mode_enabled(tmp_path: Path) -> None:
    app = _create_test_app(tmp_path, password="strong-password")
    with TestClient(app) as client:
        assert client.get("/api/settings").status_code == 401
        assert client.put("/api/settings", json={}).status_code == 401
        assert client.post("/api/settings/test-ai", json={}).status_code == 401
        assert client.post("/api/settings/test-notify", json={"channel": "feishu"}).status_code == 401

        assert client.post("/api/auth/login", json={"password": "strong-password"}).status_code == 200
        assert client.get("/api/settings").status_code == 200


def test_secret_masking_active_at_startup_before_visiting_settings_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup eagerly configures logging and masks all configured secrets + PA_WEB_PASSWORD."""
    from pa_agent.data.base import DataSourceError
    from pa_agent.web.errors import sanitize_error_text
    from pa_agent.web.market import MarketService

    # 1. sanitize_error_text delegates to redact_secrets (longest-first + short secrets)
    assert "abc" not in sanitize_error_text("short=abc", secrets=("abc",))
    longest = sanitize_error_text(
        "tok=sk-secret-key-full-9999",
        secrets=("sk-secret", "sk-secret-key-full-9999"),
    )
    assert "sk-secret-key-full-9999" not in longest
    assert "full-9999" not in longest

    log_file = tmp_path / "startup_masked.log"
    monkeypatch.setattr(logging_module, "LOG_FILE_PATH", log_file)
    for name in ("", "urllib3", "openai", "httpx"):
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            lg.removeHandler(h)

    settings_path = tmp_path / "settings.json"
    _make_seeded_settings(settings_path)
    web_password = "vps-startup-password-7777"

    class _LeakySource:
        def supported_timeframes(self) -> list[str]:
            return ["1d"]

        def connect(self) -> None:
            raise DataSourceError(
                "upstream failed key=sk-seeded-api-key-9876 "
                "hook=https://open.feishu.cn/open-apis/bot/v2/hook/feishu-hook-secret-1234 "
                f"pw={web_password}"
            )

        def disconnect(self) -> None:
            pass

    cfg = resolve_auth_config(
        host="127.0.0.1",
        password=web_password,
        session_secret="startup-mask-secret",
        secret_path=tmp_path / ".web_secret",
    )
    app = create_app(
        auth_config=cfg,
        settings_path=settings_path,
        market_service=MarketService(source_factory=lambda _k: _LeakySource()),  # type: ignore[arg-type,return-value]
        static_dir=None,
    )

    with TestClient(app) as client:
        # Login without EVER calling /api/settings
        assert client.post("/api/auth/login", json={"password": web_password}).status_code == 200

        # Error handler must redact all secrets even though /api/settings was never visited
        resp = client.get(
            "/api/market/klines",
            params={"source": "ashare", "symbol": "000001", "tf": "1d", "bars": 20},
        )
        assert resp.status_code == 502
        for secret in (
            "sk-seeded-api-key-9876",
            "feishu-hook-secret-1234",
            web_password,
        ):
            assert secret not in resp.text

        # Logger MaskingFormatter must already redact all secrets + PA_WEB_PASSWORD
        logging.getLogger("pa_agent.web.startup_test").error(
            "leak api=%s hook=%s sec=%s app=%s pp=%s ts=%s pw=%s",
            "sk-seeded-api-key-9876",
            "https://open.feishu.cn/open-apis/bot/v2/hook/feishu-hook-secret-1234",
            "feishu-sign-secret-5678",
            "feishu-app-secret-4321",
            "pushplus-live-token-2468",
            "tushare-live-token-1357",
            web_password,
        )
        for h in logging.getLogger().handlers:
            h.flush()

    log_text = log_file.read_text(encoding="utf-8")
    for secret in (
        "sk-seeded-api-key-9876",
        "feishu-hook-secret-1234",
        "feishu-sign-secret-5678",
        "feishu-app-secret-4321",
        "pushplus-live-token-2468",
        "tushare-live-token-1357",
        web_password,
    ):
        assert secret not in log_text


def test_put_settings_rejects_selecting_mt5_while_preserving_existing_desktop_mt5(
    tmp_path: Path,
) -> None:
    """Web settings reject selecting Windows-only mt5, yet preserve existing desktop mt5 on unrelated saves."""
    settings_path = tmp_path / "settings.json"
    desktop_settings = Settings()
    desktop_settings.general.last_data_source = "mt5"
    save_settings(desktop_settings, settings_path)
    app = _create_test_app(tmp_path, settings_path=settings_path)

    with TestClient(app) as client:
        # 1. Explicitly selecting mt5 via PUT /api/settings is rejected with 422
        rejected = client.put(
            "/api/settings",
            json={"general": {"last_data_source": "mt5"}},
        )
        assert rejected.status_code == 422

        # 2. Saving unrelated fields without touching last_data_source preserves desktop mt5
        unrelated = client.put(
            "/api/settings",
            json={"general": {"analysis_bar_count": 160}},
        )
        assert unrelated.status_code == 200
        assert unrelated.json()["general"]["analysis_bar_count"] == 160
        assert unrelated.json()["general"]["last_data_source"] == "mt5"
        assert load_settings(settings_path).general.last_data_source == "mt5"

        # 3. Switching to a supported web data source succeeds
        switched = client.put(
            "/api/settings",
            json={"general": {"last_data_source": "ashare"}},
        )
        assert switched.status_code == 200
        assert switched.json()["general"]["last_data_source"] == "ashare"
        assert load_settings(settings_path).general.last_data_source == "ashare"
