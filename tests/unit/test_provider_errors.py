"""Tests for provider quota (402) detection and retry policy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pa_agent.ai.adjudicator import (
    RetrySession,
    Stage2Request,
    StageAdjudicator,
    StageRejected,
)
from pa_agent.ai.provider_errors import (
    PROVIDER_QUOTA_USER_MESSAGE,
    is_provider_quota_exhausted,
)
from pa_agent.config.settings import ValidationSettings


@dataclass
class _StubReply:
    content: str
    reasoning_content: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    usage: Any = None


def test_is_provider_quota_exhausted_openclaw_message():
    text = "402 您的积分已用完，可通过购买或参与活动获取更多积分(错误码: 402)"
    assert is_provider_quota_exhausted(text)


def test_is_provider_quota_exhausted_negative():
    assert not is_provider_quota_exhausted('{"decision": {}}')
    assert not is_provider_quota_exhausted("Response is plain text, not JSON")


def test_adjudicator_category_e_for_402_plain_text():
    adjudicator = StageAdjudicator()
    text = "402 您的积分已用完，可通过购买或参与活动获取更多积分(错误码: 402)"
    result = adjudicator.adjudicate(text, Stage2Request())
    assert isinstance(result, StageRejected)
    assert result.category == "e"
    assert result.user_message == PROVIDER_QUOTA_USER_MESSAGE
    assert any(d.kind == "provider_quota" and d.retryability == "never" for d in result.diagnostics)
    assert "provider:quota_exhausted" in result.to_record_exception()["invalid_fields"]


def test_should_not_retry_category_e():
    calls = 0

    def _call_model(_msgs: list[dict[str, Any]]) -> _StubReply:
        nonlocal calls
        calls += 1
        return _StubReply(content="unexpected")

    adjudicator = StageAdjudicator(
        ValidationSettings(retry_enabled=True, retry_max=3, retry_stage2=True)
    )
    text = "402 您的积分已用完，可通过购买或参与活动获取更多积分(错误码: 402)"
    result = adjudicator.adjudicate(
        text,
        Stage2Request(),
        retry=RetrySession(messages=[{"role": "user", "content": "go"}], call_model=_call_model),
    )
    assert isinstance(result, StageRejected)
    assert result.category == "e"
    assert calls == 0
    assert result.attempts == 1


def test_should_still_retry_category_d_non_quota():
    calls = 0

    def _call_model(_msgs: list[dict[str, Any]]) -> _StubReply:
        nonlocal calls
        calls += 1
        return _StubReply(content="still plain text")

    adjudicator = StageAdjudicator(
        ValidationSettings(retry_enabled=True, retry_max=2, retry_stage2=True)
    )
    result = adjudicator.adjudicate(
        "Response is plain text, not JSON",
        Stage2Request(),
        retry=RetrySession(messages=[{"role": "user", "content": "go"}], call_model=_call_model),
    )
    assert isinstance(result, StageRejected)
    assert result.category == "d"
    assert calls == 2
    assert result.attempts == 3


def test_call_error_type_is_typed_literal_matching_headlines():
    from typing import get_args, get_type_hints

    from pa_agent.ai.provider_errors import (
        CALL_ERROR_HEADLINES,
        CallError,
        CallErrorType,
    )

    literal_values = set(get_args(CallErrorType))
    assert literal_values == set(CALL_ERROR_HEADLINES)
    assert get_type_hints(CallError)["type"] == CallErrorType


def test_format_call_error_dialog_for_quota_and_category_e():
    from pa_agent.ai.provider_errors import (
        CALL_ERROR_HEADLINES,
        PROVIDER_QUOTA_USER_MESSAGE,
        format_call_error_dialog,
    )

    by_type = format_call_error_dialog({"type": "quota_exhausted", "message": ""})
    assert by_type is not None
    assert by_type.title == "分析调用失败"
    assert by_type.headline == CALL_ERROR_HEADLINES["quota_exhausted"]
    assert by_type.detail == PROVIDER_QUOTA_USER_MESSAGE
    assert by_type.status_message == PROVIDER_QUOTA_USER_MESSAGE
    assert "402" in by_type.note

    by_cat = format_call_error_dialog(
        {"type": "validation_error", "category": "e", "message": "额度耗尽"}
    )
    assert by_cat is not None
    assert by_cat.title == "分析调用失败"
    assert by_cat.headline == CALL_ERROR_HEADLINES["quota_exhausted"]
    assert by_cat.detail == "额度耗尽"
    assert by_cat.status_message == "额度耗尽"


def test_format_call_error_dialog_for_other_call_errors_and_non_call_errors():
    from pa_agent.ai.provider_errors import (
        CALL_ERROR_HEADLINES,
        format_call_error_dialog,
    )

    info = format_call_error_dialog(
        {
            "type": "rate_limited",
            "message": "请求被限流",
            "error_summary": "429 tpm exceeded",
        }
    )
    assert info is not None
    assert info.title == "分析调用失败"
    assert info.headline == f"分析失败：{CALL_ERROR_HEADLINES['rate_limited']}"
    assert info.detail == "429 tpm exceeded"
    assert info.status_message == info.headline
    assert CALL_ERROR_HEADLINES["rate_limited"] in info.note

    assert format_call_error_dialog({"type": "validation_error", "category": "b"}) is None
    assert format_call_error_dialog(None) is None

