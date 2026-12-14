"""Unit tests for Qt-free Feishu and PushPlus live test message helpers."""
from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from unittest.mock import patch

import pytest

from pa_agent.config.settings import Settings
from pa_agent.notify import NotifyTestResult
from pa_agent.notify.feishu_notifier import send_test_message as send_feishu_test_message
from pa_agent.notify.pushplus_notifier import send_test_message as send_pushplus_test_message


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def test_feishu_test_message_rejects_missing_or_invalid_webhook() -> None:
    calls: list[dict[str, Any]] = []

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        calls.append({"url": url, **kwargs})
        return _FakeResponse({"code": 0})

    s = Settings()
    s.feishu.webhook_url = ""
    res_empty = send_feishu_test_message(settings=s, http_post=_fake_post)
    assert isinstance(res_empty, NotifyTestResult)
    assert res_empty.ok is False
    assert res_empty.channel == "feishu"
    assert res_empty.error_code == "missing_config"
    assert not calls

    res_bad = send_feishu_test_message(webhook_url="not-a-url", http_post=_fake_post)
    assert res_bad.ok is False
    assert res_bad.error_code == "missing_config"
    assert not calls


def test_feishu_test_message_signs_payload_and_succeeds() -> None:
    captured: list[dict[str, Any]] = []

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        captured.append({"url": url, **kwargs})
        return _FakeResponse({"StatusCode": 0, "StatusMessage": "success"})

    hook = "https://open.feishu.cn/open-apis/bot/v2/hook/secret-uuid-9876"
    secret = "my-feishu-sign-secret"
    res = send_feishu_test_message(webhook_url=hook, secret=secret, http_post=_fake_post)

    assert res.ok is True
    assert res.channel == "feishu"
    assert res.error_code is None
    assert len(captured) == 1
    assert captured[0]["url"] == hook
    body = captured[0]["json"]
    assert body["msg_type"] == "text"
    ts = body["timestamp"]
    expected_sign = base64.b64encode(
        hmac.new(f"{ts}\n{secret}".encode(), digestmod=hashlib.sha256).digest()
    ).decode("utf-8")
    assert body["sign"] == expected_sign


@pytest.mark.parametrize(
    ("code", "expected_hint"),
    [
        (19021, "签名校验失败"),
        (19024, "关键词校验失败"),
        (19022, "IP 校验失败"),
    ],
)
def test_feishu_test_message_surfaces_known_error_hints(code: int, expected_hint: str) -> None:
    def _fake_post(_url: str, **_kwargs: Any) -> _FakeResponse:
        return _FakeResponse({"code": code, "msg": "bot error"})

    res = send_feishu_test_message(
        webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/abc-1234",
        http_post=_fake_post,
    )
    assert res.ok is False
    assert res.error_code == str(code)
    assert expected_hint in res.message


def test_feishu_test_message_masks_webhook_and_secret_on_exception() -> None:
    hook = "https://open.feishu.cn/open-apis/bot/v2/hook/super-secret-hook-9999"
    secret = "feishu-signing-secret-8888"

    def _boom(_url: str, **_kwargs: Any) -> _FakeResponse:
        raise RuntimeError(f"POST {hook} failed with sign secret={secret}")

    res = send_feishu_test_message(webhook_url=hook, secret=secret, http_post=_boom)
    assert res.ok is False
    assert res.error_code == "request_failed"
    assert hook not in res.message
    assert secret not in res.message
    assert "super-secret-hook" not in res.message


def test_pushplus_test_message_rejects_missing_token() -> None:
    s = Settings()
    s.pushplus.token = ""
    with patch.dict("os.environ", {}, clear=True):
        res = send_pushplus_test_message(settings=s)
    assert res.ok is False
    assert res.channel == "pushplus"
    assert res.error_code == "missing_config"


def test_pushplus_test_message_success_and_error_redaction() -> None:
    token = "pp-live-secret-token-4321"
    captured: list[dict[str, Any]] = []

    def _ok_post(url: str, **kwargs: Any) -> _FakeResponse:
        captured.append({"url": url, **kwargs})
        return _FakeResponse({"code": 200, "msg": "请求成功"})

    ok_res = send_pushplus_test_message(token=token, http_post=_ok_post)
    assert ok_res.ok is True
    assert ok_res.channel == "pushplus"
    assert captured[0]["json"]["token"] == token

    def _err_post(_url: str, **_kwargs: Any) -> _FakeResponse:
        return _FakeResponse({"code": 900, "msg": f"无效 token: {token}"})

    err_res = send_pushplus_test_message(token=token, http_post=_err_post)
    assert err_res.ok is False
    assert err_res.error_code == "900"
    assert token not in err_res.message

    def _boom(_url: str, **_kwargs: Any) -> _FakeResponse:
        raise ConnectionError(f"timeout sending token={token}")

    boom_res = send_pushplus_test_message(token=token, http_post=_boom)
    assert boom_res.ok is False
    assert boom_res.error_code == "request_failed"
    assert token not in boom_res.message
