"""Tests for provider quota (402) detection and retry policy."""
from __future__ import annotations

from pa_agent.ai.json_validator import JsonValidator, ValidationError
from pa_agent.ai.provider_errors import (
    PROVIDER_QUOTA_USER_MESSAGE,
    is_provider_quota_exhausted,
)
from pa_agent.ai.retry_policy import max_retries_for_category, should_retry


class _Settings:
    retry_enabled = True
    retry_max = 3
    retry_max_semantic = 1
    retry_stage2 = True


def test_is_provider_quota_exhausted_openclaw_message():
    text = "402 您的积分已用完，可通过购买或参与活动获取更多积分(错误码: 402)"
    assert is_provider_quota_exhausted(text)


def test_is_provider_quota_exhausted_negative():
    assert not is_provider_quota_exhausted('{"decision": {}}')
    assert not is_provider_quota_exhausted("Response is plain text, not JSON")


def test_validator_category_e_for_402_plain_text():
    validator = JsonValidator()
    text = "402 您的积分已用完，可通过购买或参与活动获取更多积分(错误码: 402)"
    result = validator.validate("stage2", text)
    assert isinstance(result, ValidationError)
    assert result.category == "e"
    assert result.message == PROVIDER_QUOTA_USER_MESSAGE
    assert "provider:quota_exhausted" in result.invalid_fields


def test_should_not_retry_category_e():
    assert max_retries_for_category("e", _Settings()) == 0
    assert not should_retry("e", [], [], attempt=0, settings=_Settings())


def test_should_still_retry_category_d_non_quota():
    assert should_retry("d", [], [], attempt=0, settings=_Settings())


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

