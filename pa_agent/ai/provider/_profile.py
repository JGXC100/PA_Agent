"""Provider Profile resolution, multi-turn formatting, and UI status labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from pa_agent.config.settings import AIProviderSettings

ProviderId = Literal[
    "deepseek",
    "minimax",
    "kkai",
    "yunwu",
    "packyapi",
    "ark",
    "sensenova",
    "bai",
    "mimo",
    "openai_compat",
]

ThinkingProtocol = Literal[
    "deepseek_native",
    "minimax_adaptive",
    "kkai_proxy",
    "packy_anthropic",
    "claude_adaptive",
    "claude_budget",
    "ark",
    "sensenova",
    "bai",
    "mimo",
    "openai_compat",
]

StatusLabelStyle = Literal["toolbar", "panel"]

_GLOBAL_MAX_OUTPUT_TOKENS = 384_000
_DEEPSEEK_MAX_OUTPUT_TOKENS = 393_216
_PACKY_CLAUDE_MAX_OUTPUT_TOKENS = 128_000
_SENSENOVA_GLM_MAX_OUTPUT_TOKENS = 131_072
_SENSENOVA_DEFAULT_MAX_OUTPUT_TOKENS = 65_536
_BAI_MAX_OUTPUT_TOKENS = 8_192
_ARK_MAX_OUTPUT_TOKENS = 32_768
_MIMO_DEFAULT_MAX_OUTPUT_TOKENS = 131_072
_MIMO_FLASH_MAX_OUTPUT_TOKENS = 65_536

_DEFAULT_REASONING_EFFORT = "medium"

_CLAUDE_ADAPTIVE_TOKENS: tuple[str, ...] = (
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
)


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Immutable resolved capability and protocol description for a provider."""

    provider_id: ProviderId
    display_name: str
    thinking_protocol: ThinkingProtocol
    max_output_tokens: int
    supports_kv_prefix_chain: bool
    preserve_assistant_reasoning: bool
    uses_mimo_reasoning_cache: bool
    uses_anthropic_messages_api: bool
    force_zero_temperature_without_thinking: bool
    uses_claude_adaptive_thinking: bool


def _extract_host(base_url: str) -> str:
    raw = (base_url or "").strip().lower()
    if not raw:
        return ""
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    return (parsed.hostname or "").lower()


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _model_uses_claude_adaptive(model_lower: str) -> bool:
    return any(token in model_lower for token in _CLAUDE_ADAPTIVE_TOKENS)


def _claude_or_openai_protocol(model_lower: str) -> tuple[ThinkingProtocol, bool]:
    """Resolve Claude adaptive/budget vs generic OpenAI thinking protocol."""
    if _model_uses_claude_adaptive(model_lower):
        return "claude_adaptive", True
    if "claude" in model_lower:
        return "claude_budget", False
    return "openai_compat", False


def _mimo_profile(model_lower: str, *, is_deepseek_model: bool) -> ProviderProfile:
    return ProviderProfile(
        provider_id="mimo",
        display_name="MiMo",
        thinking_protocol="mimo",
        max_output_tokens=(
            _MIMO_FLASH_MAX_OUTPUT_TOKENS
            if "flash" in model_lower
            else _MIMO_DEFAULT_MAX_OUTPUT_TOKENS
        ),
        supports_kv_prefix_chain=is_deepseek_model,
        preserve_assistant_reasoning=True,
        uses_mimo_reasoning_cache=True,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )


def _deepseek_profile() -> ProviderProfile:
    return ProviderProfile(
        provider_id="deepseek",
        display_name="DeepSeek",
        thinking_protocol="deepseek_native",
        max_output_tokens=min(_DEEPSEEK_MAX_OUTPUT_TOKENS, _GLOBAL_MAX_OUTPUT_TOKENS),
        supports_kv_prefix_chain=True,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=False,
    )


def resolve_provider_profile(settings: AIProviderSettings | None) -> ProviderProfile:
    """Resolve the immutable Provider Profile from provider settings."""
    if settings is None:
        return ProviderProfile(
            provider_id="openai_compat",
            display_name="OpenAI",
            thinking_protocol="openai_compat",
            max_output_tokens=_GLOBAL_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=True,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    host = _extract_host(getattr(settings, "base_url", "") or "")
    model = (getattr(settings, "model", "") or "").strip().lower()
    is_deepseek_model = "deepseek" in model

    if _host_matches(host, "sensenova.cn"):
        return ProviderProfile(
            provider_id="sensenova",
            display_name="SenseNova",
            thinking_protocol="sensenova",
            max_output_tokens=(
                _SENSENOVA_GLM_MAX_OUTPUT_TOKENS
                if "glm" in model
                else _SENSENOVA_DEFAULT_MAX_OUTPUT_TOKENS
            ),
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "b.ai"):
        return ProviderProfile(
            provider_id="bai",
            display_name="B.AI",
            thinking_protocol="bai",
            max_output_tokens=_BAI_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=True,
            preserve_assistant_reasoning=True,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "volces.com") or "volcengine" in host:
        return ProviderProfile(
            provider_id="ark",
            display_name="Ark",
            thinking_protocol="ark",
            max_output_tokens=_ARK_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=False,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "packyapi.com"):
        is_claude = "claude" in model
        return ProviderProfile(
            provider_id="packyapi",
            display_name="PackyAPI",
            thinking_protocol="packy_anthropic" if is_claude else "openai_compat",
            max_output_tokens=(
                _PACKY_CLAUDE_MAX_OUTPUT_TOKENS
                if is_claude
                else _GLOBAL_MAX_OUTPUT_TOKENS
            ),
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=is_claude,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "minimax.io") or _host_matches(host, "minimax.com"):
        return ProviderProfile(
            provider_id="minimax",
            display_name="MiniMax",
            thinking_protocol="minimax_adaptive",
            max_output_tokens=_GLOBAL_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "kkone.vip"):
        return ProviderProfile(
            provider_id="kkai",
            display_name="KKAI",
            thinking_protocol="kkai_proxy",
            max_output_tokens=_GLOBAL_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=False,
        )

    if _host_matches(host, "yunwu.ai"):
        protocol, uses_adaptive = _claude_or_openai_protocol(model)
        return ProviderProfile(
            provider_id="yunwu",
            display_name="云雾",
            thinking_protocol=protocol,
            max_output_tokens=_GLOBAL_MAX_OUTPUT_TOKENS,
            supports_kv_prefix_chain=is_deepseek_model,
            preserve_assistant_reasoning=False,
            uses_mimo_reasoning_cache=False,
            uses_anthropic_messages_api=False,
            force_zero_temperature_without_thinking=True,
            uses_claude_adaptive_thinking=uses_adaptive,
        )

    if _host_matches(host, "deepseek.com"):
        return _deepseek_profile()

    if _host_matches(host, "xiaomimimo.com") or _host_matches(host, "mimo.xiaomi.com"):
        return _mimo_profile(model, is_deepseek_model=is_deepseek_model)

    # Model-name fallbacks only when base_url is not a recognized gateway.
    if "mimo" in model:
        return _mimo_profile(model, is_deepseek_model=is_deepseek_model)

    if is_deepseek_model:
        return _deepseek_profile()

    protocol, uses_adaptive = _claude_or_openai_protocol(model)
    return ProviderProfile(
        provider_id="openai_compat",
        display_name="OpenAI",
        thinking_protocol=protocol,
        max_output_tokens=_GLOBAL_MAX_OUTPUT_TOKENS,
        supports_kv_prefix_chain=False,
        preserve_assistant_reasoning=False,
        uses_mimo_reasoning_cache=False,
        uses_anthropic_messages_api=False,
        force_zero_temperature_without_thinking=True,
        uses_claude_adaptive_thinking=uses_adaptive,
    )


def supports_kv_prefix_chain(settings: AIProviderSettings | None) -> bool:
    """Whether Stage 2 may chain after Stage 1 messages for KV prefix caching."""
    return resolve_provider_profile(settings).supports_kv_prefix_chain


def format_assistant_turn(
    settings: AIProviderSettings | None,
    content: str,
    reasoning_content: str | None = None,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible assistant turn adapted to the active provider."""
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": content if content is not None else "",
    }
    if tool_calls:
        msg["tool_calls"] = tool_calls

    profile = resolve_provider_profile(settings)
    if profile.preserve_assistant_reasoning:
        reasoning = (reasoning_content or "").strip()
        if reasoning:
            msg["reasoning_content"] = reasoning
        elif profile.uses_mimo_reasoning_cache and tool_calls:
            msg["reasoning_content"] = ""
    return msg


def normalize_reasoning_effort(reasoning_effort: str | None) -> str:
    """Normalize blank or missing reasoning_effort to the canonical default."""
    cleaned = (reasoning_effort or "").strip().lower()
    return cleaned or _DEFAULT_REASONING_EFFORT


def format_provider_status_label(
    settings: AIProviderSettings | None,
    *,
    style: StatusLabelStyle = "toolbar",
) -> str:
    """Format a consistent provider/model/thinking status label for GUI views."""
    if style not in ("toolbar", "panel"):
        raise ValueError(f"Unsupported status label style: {style!r}")
    if settings is None:
        return ""

    profile = resolve_provider_profile(settings)
    thinking_on = bool(getattr(settings, "thinking", False))
    thinking_zh = "开" if thinking_on else "关"
    effort = (
        normalize_reasoning_effort(getattr(settings, "reasoning_effort", None))
        if thinking_on
        else "—"
    )
    model = (getattr(settings, "model", "") or "").strip()

    if style == "toolbar":
        head = f"{profile.display_name} 思考: {thinking_zh}"
    else:
        head = f"{profile.display_name}: 思考={thinking_zh}"

    parts: list[str]
    if profile.thinking_protocol == "minimax_adaptive":
        minimax_mode = "adaptive" if thinking_on else "disabled"
        parts = [f"{head} ({minimax_mode})"]
    elif profile.thinking_protocol in ("kkai_proxy", "packy_anthropic"):
        parts = [head, f"budget≈{effort}"]
    else:
        mode = "adaptive" if profile.uses_claude_adaptive_thinking else "effort"
        parts = [head, f"{mode}={effort}"]

    if model:
        parts.append(model)

    label = " · ".join(parts)
    if style == "panel" and profile.provider_id == "kkai":
        label = f"{label} (部分线路不回传 reasoning_content)"
    return label

