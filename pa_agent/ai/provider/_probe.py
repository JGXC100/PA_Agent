"""Provider preset catalog and minimal connectivity probe (Qt-free)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal

from pa_agent.ai.provider._client import ClientFactory, LLMClient
from pa_agent.ai.provider._profile import ProviderId, resolve_provider_profile
from pa_agent.ai.provider_errors import (
    PROVIDER_QUOTA_USER_MESSAGE,
    CallErrorType,
    classify_call_error,
    is_provider_quota_exhausted,
)
from pa_agent.config.settings import AIProviderSettings, validate_provider_fields
from pa_agent.security.secrets import redact_secrets

logger = logging.getLogger(__name__)

ProviderProbeErrorType = Literal[
    "invalid_config",
    "missing_api_key",
    "network_error",
    "rate_limited",
    "quota_exhausted",
    "auth_error",
    "server_error",
    "provider_error",
]


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Curated OpenAI-compatible Provider Profile preset aligned with ``_profile.py``."""

    id: ProviderId
    name: str
    base_url: str
    default_model: str
    suggested_models: tuple[str, ...]
    default_context_window: int
    description: str


PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        id="deepseek",
        name="DeepSeek 官方",
        base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
        suggested_models=("deepseek-flash", "deepseek-reasoner", "deepseek-chat"),
        default_context_window=2_000_000,
        description="原生 DeepSeek 接口，支持自适应思考与 KV 前缀缓存链。",
    ),
    ProviderPreset(
        id="mimo",
        name="小米 MiMo",
        base_url="https://api.xiaomimimo.com/v1",
        default_model="mimo-v2.5-pro",
        suggested_models=("mimo-v2.5-pro", "mimo-v2-flash"),
        default_context_window=256_000,
        description="小米 MiMo 接口，支持多轮思考缓存回放。",
    ),
    ProviderPreset(
        id="packyapi",
        name="PackyAPI",
        base_url="https://www.packyapi.com/v1",
        default_model="claude-sonnet-4-6",
        suggested_models=("claude-sonnet-4-6", "claude-opus-4-6", "deepseek-reasoner"),
        default_context_window=200_000,
        description="支持 Claude 原生 Messages API 与 OpenAI 兼容模型。",
    ),
    ProviderPreset(
        id="yunwu",
        name="云雾 AI",
        base_url="https://yunwu.ai/v1",
        default_model="claude-sonnet-4-6",
        suggested_models=("claude-sonnet-4-6", "claude-opus-4-6", "deepseek-reasoner"),
        default_context_window=200_000,
        description="多模型聚合网关，支持 Claude 自适应思考。",
    ),
    ProviderPreset(
        id="ark",
        name="火山方舟 Ark",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        default_model="deepseek-v3-250324",
        suggested_models=("deepseek-v3-250324", "deepseek-r1-250528"),
        default_context_window=128_000,
        description="字节跳动火山方舟接口（可填写自定义 Endpoint ID）。",
    ),
    ProviderPreset(
        id="sensenova",
        name="商汤日日新 SenseNova",
        base_url="https://token.sensenova.cn/v1",
        default_model="deepseek-v4-flash",
        suggested_models=("deepseek-v4-flash", "glm-5"),
        default_context_window=128_000,
        description="商汤日日新 OpenAI 兼容接口。",
    ),
    ProviderPreset(
        id="minimax",
        name="MiniMax",
        base_url="https://api.minimax.io/v1",
        default_model="MiniMax-M1",
        suggested_models=("MiniMax-M1",),
        default_context_window=200_000,
        description="MiniMax 自适应思考协议接口。",
    ),
    ProviderPreset(
        id="bai",
        name="B.AI",
        base_url="https://api.b.ai/v1",
        default_model="deepseek-v4-flash",
        suggested_models=("deepseek-v4-flash",),
        default_context_window=200_000,
        description="B.AI 接口，支持 KV 缓存链与多轮思考回放。",
    ),
    ProviderPreset(
        id="kkai",
        name="KKAI",
        base_url="https://api.kkone.vip/v1",
        default_model="claude-sonnet-4-6",
        suggested_models=("claude-sonnet-4-6",),
        default_context_window=200_000,
        description="KKAI 中转代理接口。",
    ),
    ProviderPreset(
        id="openai_compat",
        name="自定义 OpenAI 兼容",
        base_url="",
        default_model="",
        suggested_models=(),
        default_context_window=128_000,
        description="任意兼容 OpenAI Chat Completions 协议的自建或第三方网关。",
    ),
)


def list_provider_presets() -> tuple[ProviderPreset, ...]:
    """Return the immutable catalog of supported Provider Profile presets."""
    return PROVIDER_PRESETS


@dataclass(frozen=True, slots=True)
class ProviderProbeResult:
    """Structured diagnostic result of a minimal AI connectivity probe."""

    ok: bool
    provider_id: ProviderId
    display_name: str
    model: str
    latency_ms: int
    reply_preview: str = ""
    error_type: ProviderProbeErrorType | None = None
    status_code: int | None = None
    message: str = ""


def _coerce_error_type(err_type: CallErrorType) -> ProviderProbeErrorType:
    return err_type


def probe_provider_connection(
    settings: AIProviderSettings,
    *,
    timeout_s: float = 20.0,
    client_factory: ClientFactory | None = None,
) -> ProviderProbeResult:
    """Verify configured Provider Profile connectivity via a minimal non-thinking call."""
    model = (settings.model or "").strip()
    base_url = (settings.base_url or "").strip()
    api_key = (settings.api_key or "").strip()
    profile = resolve_provider_profile(settings)
    secrets_to_mask = (api_key,) if api_key else ()

    if not model:
        return ProviderProbeResult(
            ok=False,
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            model=model,
            latency_ms=0,
            error_type="invalid_config",
            message="请先填写模型名称（model）。",
        )

    field_err = validate_provider_fields(model, base_url)
    if field_err:
        return ProviderProbeResult(
            ok=False,
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            model=model,
            latency_ms=0,
            error_type="invalid_config",
            message=redact_secrets(field_err, secrets_to_mask),
        )

    if not api_key:
        return ProviderProbeResult(
            ok=False,
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            model=model,
            latency_ms=0,
            error_type="missing_api_key",
            message="尚未配置 API Key，请填写或保存 API Key 后重试。",
        )

    normalized = settings.model_copy(
        update={
            "model": model,
            "base_url": base_url,
            "api_key": api_key,
        }
    )
    t0 = time.perf_counter()
    try:
        client = LLMClient(normalized, client_factory=client_factory)
        reply = client.chat(
            [{"role": "user", "content": "Reply with OK"}],
            thinking=False,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        classified = classify_call_error(exc, api_key=api_key)
        safe_summary = redact_secrets(classified.summary, secrets_to_mask)
        logger.warning(
            "Provider connectivity probe failed (%s / %s): %s",
            profile.provider_id,
            model,
            safe_summary,
        )
        return ProviderProbeResult(
            ok=False,
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            model=model,
            latency_ms=elapsed_ms,
            error_type=_coerce_error_type(classified.type),
            status_code=classified.status_code,
            message=f"{classified.headline}：{safe_summary}",
        )

    elapsed_ms = (
        int(reply.latency_ms) if reply.latency_ms > 0 else int((time.perf_counter() - t0) * 1000)
    )
    raw_preview = redact_secrets((reply.content or "").strip(), secrets_to_mask)
    if is_provider_quota_exhausted(raw_preview):
        return ProviderProbeResult(
            ok=False,
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            model=model,
            latency_ms=elapsed_ms,
            reply_preview=raw_preview[:120],
            error_type="quota_exhausted",
            status_code=402,
            message=PROVIDER_QUOTA_USER_MESSAGE,
        )

    preview = raw_preview[:120]
    return ProviderProbeResult(
        ok=True,
        provider_id=profile.provider_id,
        display_name=profile.display_name,
        model=model,
        latency_ms=elapsed_ms,
        reply_preview=preview,
        message=f"连接成功（{profile.display_name} · {model}，耗时 {elapsed_ms}ms）",
    )
