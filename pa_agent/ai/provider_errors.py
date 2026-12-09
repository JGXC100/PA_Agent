"""Classify AI provider failures: call errors and quota text in model output."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

PROVIDER_QUOTA_USER_MESSAGE = "当前 API 额度不足，请充值或更换 API"

_QUOTA_MARKERS: tuple[str, ...] = (
    "402",
    "积分已用完",
    "积分不足",
    "错误码: 402",
    "错误码:402",
    "insufficient quota",
    "quota exceeded",
    "payment required",
    "out of credits",
)


def is_provider_quota_exhausted(text: str | None) -> bool:
    """True when *text* looks like a provider 402 quota / billing response."""
    raw = (text or "").strip()
    if not raw:
        return False
    lower = raw.lower()
    if "402" in raw and ("积分" in raw or "quota" in lower or "credit" in lower):
        return True
    return any(marker.lower() in lower for marker in _QUOTA_MARKERS)


# ── Output truncation classification ──────────────────────────────────────────

_TRUNCATION_KEYWORDS: tuple[str, ...] = (
    "被截断",
    "未闭合对象",
    "正文 content 为空",
    "思考占满输出额度",
    "思考在输出阶段",
)


def detect_truncation_hint(exc_info: Mapping[str, Any] | None) -> str | None:
    """Return a 300-char diagnostic key when *exc_info* indicates output truncation, else None."""
    if not isinstance(exc_info, Mapping):
        return None
    msg = str(exc_info.get("message") or "")
    if not msg:
        return None
    if any(token in msg for token in _TRUNCATION_KEYWORDS):
        return msg[:300]
    return None


# ── Call failures ─────────────────────────────────────────────────────────────

CallErrorType = Literal[
    "network_error",
    "rate_limited",
    "quota_exhausted",
    "auth_error",
    "server_error",
    "provider_error",
]

#: User-facing headline per call-failure type (recorded in ``exception.type``).
CALL_ERROR_HEADLINES: dict[CallErrorType, str] = {
    "network_error": "网络连接失败或超时",
    "rate_limited": "请求被限流（429）",
    "quota_exhausted": "当前 API 额度不足（402）",
    "auth_error": "API 鉴权失败（401/403）",
    "server_error": "服务商服务端错误（5xx）",
    "provider_error": "AI 调用失败",
}

_SUMMARY_LIMIT = 500


@dataclass(frozen=True)
class CallError:
    """Classified failure of a single call to the configured model."""

    type: CallErrorType
    status_code: int | None
    summary: str

    @property
    def headline(self) -> str:
        return CALL_ERROR_HEADLINES.get(self.type, CALL_ERROR_HEADLINES["provider_error"])


@dataclass(frozen=True)
class CallErrorDialogInfo:
    """User-facing strings for a classified AI call failure."""

    title: str
    headline: str
    detail: str
    status_message: str
    note: str


def format_call_error_dialog(exc_info: Mapping[str, Any] | None) -> CallErrorDialogInfo | None:
    """Return dialog text when *exc_info* describes a provider call failure, else None."""
    if not isinstance(exc_info, Mapping):
        return None
    exc_type = str(exc_info.get("type") or "")
    category = str(exc_info.get("category") or "")
    msg = str(exc_info.get("message") or "")
    if exc_type == "quota_exhausted" or category == "e":
        detail = msg or PROVIDER_QUOTA_USER_MESSAGE
        return CallErrorDialogInfo(
            title="分析调用失败",
            headline=CALL_ERROR_HEADLINES["quota_exhausted"],
            detail=detail,
            status_message=detail,
            note=(
                "【说明】当前 API 额度不足（402），程序不会自动重试。"
                "请充值或更换 API 后重新「提交分析」。\n"
            ),
        )
    if exc_type in CALL_ERROR_HEADLINES:
        typed_headline = CALL_ERROR_HEADLINES[exc_type]  # type: ignore[index]
        headline = f"分析失败：{typed_headline}"
        detail = str(exc_info.get("error_summary") or msg or exc_type)
        return CallErrorDialogInfo(
            title="分析调用失败",
            headline=headline,
            detail=detail,
            status_message=headline,
            note=(
                f"【说明】{typed_headline}。程序只调用设置里配置的模型，"
                "失败时不会自动重试或切换模型；请稍后手动重新「提交分析」，"
                "或检查「AI 模型」设置。\n"
            ),
        )
    return None


def _status_code(exc: BaseException) -> int | None:
    for source in (exc, getattr(exc, "response", None)):
        code = getattr(source, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _is_network_failure(exc: BaseException) -> bool:
    try:
        import openai

        if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
            return True
    except ImportError:  # pragma: no cover - openai is a hard dependency
        pass
    try:
        import httpx

        if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
            return True
    except ImportError:  # pragma: no cover
        pass
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (10053, 10054, 10060):
        return True
    cause = exc.__cause__
    return cause is not None and cause is not exc and _is_network_failure(cause)


def _type_for_status(status: int) -> CallErrorType:
    if status == 429:
        return "rate_limited"
    if status == 402:
        return "quota_exhausted"
    if status in (401, 403):
        return "auth_error"
    if 500 <= status <= 599:
        return "server_error"
    return "provider_error"


def classify_call_error(exc: BaseException, *, api_key: str = "") -> CallError:
    """Classify a failed model call; *api_key* is masked out of the summary."""
    status = _status_code(exc)
    kind: CallErrorType
    if status is not None:
        kind = _type_for_status(status)
    elif _is_network_failure(exc):
        kind = "network_error"
    else:
        kind = "provider_error"
    summary = " ".join(str(exc).split()) or type(exc).__name__
    if api_key:
        from pa_agent.util.mask_secret import mask_secret

        summary = summary.replace(api_key, mask_secret(api_key))
    if len(summary) > _SUMMARY_LIMIT:
        summary = summary[: _SUMMARY_LIMIT - 1] + "…"
    return CallError(type=kind, status_code=status, summary=summary)
