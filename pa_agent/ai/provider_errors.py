"""Classify AI provider failures: call errors and quota text in model output."""
from __future__ import annotations

from dataclasses import dataclass

PROVIDER_QUOTA_USER_MESSAGE = "OpenClaw 积分不足，请充值或更换 API"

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
    """True when *text* looks like an OpenClaw / gateway 402 quota response."""
    raw = (text or "").strip()
    if not raw:
        return False
    lower = raw.lower()
    if "402" in raw and ("积分" in raw or "quota" in lower or "credit" in lower):
        return True
    return any(marker.lower() in lower for marker in _QUOTA_MARKERS)


# ── Call failures ─────────────────────────────────────────────────────────────

#: User-facing headline per call-failure type (recorded in ``exception.type``).
CALL_ERROR_HEADLINES: dict[str, str] = {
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

    type: str
    status_code: int | None
    summary: str

    @property
    def headline(self) -> str:
        return CALL_ERROR_HEADLINES.get(self.type, CALL_ERROR_HEADLINES["provider_error"])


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


def _type_for_status(status: int) -> str:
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
