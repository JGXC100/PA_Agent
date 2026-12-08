"""Deep OpenAI-compatible LLM client driven by resolved Provider Profile."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, TYPE_CHECKING

from pa_agent.ai.provider._profile import ProviderProfile, resolve_provider_profile
from pa_agent.ai.provider._reasoning_cache import (
    ReasoningCache,
    accumulate_stream_tool_calls,
    patch_messages_for_mimo,
    response_message_dict,
    store_reasoning_from_response,
)
from pa_agent.util.mask_secret import mask_secret

if TYPE_CHECKING:
    from pa_agent.config.settings import AIProviderSettings
    from pa_agent.util.threading import CancelToken

try:
    from openai import OpenAI as _OpenAI  # type: ignore[import]
except ImportError as _exc:
    _OpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_IMPORT_ERROR: ImportError | None = _exc
else:
    _OPENAI_IMPORT_ERROR = None

logger = logging.getLogger(__name__)

ClientFactory = Callable[..., Any]

_EFFORT_TO_ADAPTIVE_OUTPUT: dict[str, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max",
    "xhigh": "max",
}

_PRACTICAL_UNLIMITED_THINKING_BUDGET = 384_000 - 1


def _adaptive_output_effort(reasoning_effort: str | None) -> str:
    key = (reasoning_effort or "medium").strip().lower()
    return _EFFORT_TO_ADAPTIVE_OUTPUT.get(key, "medium")


def _effort_budget_tokens(*, max_output: int) -> int:
    """Thinking budget; must stay below max_output (Anthropic/Packy rule)."""
    return min(_PRACTICAL_UNLIMITED_THINKING_BUDGET, max(1024, max_output - 1))


def _thinking_enabled(extra_body: dict[str, Any], effort: str | None) -> bool:
    if extra_body:
        if extra_body.get("chat_template_kwargs", {}).get("enable_thinking"):
            return True
        return extra_body.get("thinking", {}).get("type") in ("enabled", "adaptive")
    return effort is not None and effort != "none"


def _resolve_thinking_params(
    profile: ProviderProfile,
    model: str,
    *,
    thinking: bool,
    reasoning_effort: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Build (extra_body, reasoning_effort) solely from the resolved ProviderProfile."""
    protocol = profile.thinking_protocol

    if protocol == "sensenova":
        if thinking:
            return {"thinking": {"type": "enabled"}}, reasoning_effort or "medium"
        return {"thinking": {"type": "disabled"}}, None

    if protocol == "bai":
        effort = _adaptive_output_effort(reasoning_effort)
        if effort == "max":
            effort = "high"
        if thinking:
            return (
                {
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": effort},
                },
                effort,
            )
        return {"thinking": {"type": "disabled"}}, None

    if protocol == "ark":
        if thinking:
            effort = _adaptive_output_effort(reasoning_effort)
            if effort == "max":
                effort = "high"
            return {"thinking": {"type": "enabled"}}, effort
        return {"thinking": {"type": "disabled"}}, None

    if protocol == "deepseek_native":
        if thinking:
            return (
                {
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": _adaptive_output_effort(reasoning_effort)},
                },
                reasoning_effort or "medium",
            )
        return {"thinking": {"type": "disabled"}}, None

    if protocol == "minimax_adaptive":
        return (
            {
                "thinking": {"type": "adaptive" if thinking else "disabled"},
                "reasoning_split": True,
            },
            None,
        )

    if protocol == "mimo":
        return (
            {"chat_template_kwargs": {"enable_thinking": bool(thinking)}},
            (reasoning_effort or "medium") if thinking else None,
        )

    if not thinking:
        return {}, None

    budget = _effort_budget_tokens(max_output=profile.max_output_tokens)

    if protocol in ("packy_anthropic", "kkai_proxy"):
        return {"thinking": {"type": "enabled", "budget_tokens": budget}}, None

    if profile.uses_claude_adaptive_thinking:
        return (
            {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": _adaptive_output_effort(reasoning_effort)},
            },
            reasoning_effort or "medium",
        )

    if "claude" in (model or "").lower():
        return (
            {"thinking": {"type": "enabled", "budget_tokens": budget}},
            reasoning_effort or "medium",
        )

    return {}, reasoning_effort or "medium"


@dataclass
class AIUsage:
    """Token usage from a single API call."""

    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of prompt tokens served from KV cache (0.0-1.0)."""
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cached_prompt_tokens / self.prompt_tokens

    @property
    def cache_miss_tokens(self) -> int:
        """Prompt tokens that were NOT served from cache (billed at full rate)."""
        return max(0, self.prompt_tokens - self.cached_prompt_tokens)


@dataclass
class AIReply:
    """Structured response from a single AI API call."""

    content: str
    reasoning_content: str
    raw: dict[str, Any]
    usage: AIUsage
    request_id: str
    latency_ms: float


class CancelledError(Exception):
    """Raised when a cancel_token is set before or during an API call."""


@dataclass(frozen=True, slots=True)
class _PreparedRequest:
    api_messages: list[dict[str, Any]]
    create_kwargs: dict[str, Any]
    thinking_enabled: bool
    effort: str | None
    system_hoisted: bool


def _hoist_system_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Hoist role=system turns to top-level ``system`` for Anthropic-native routes."""
    system_parts: list[str] = []
    api_messages: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            text = msg.get("content", "")
            if isinstance(text, str) and text.strip():
                system_parts.append(text)
            continue
        api_messages.append(msg)
    system_param = "\n\n".join(system_parts) if system_parts else None
    return api_messages, system_param


def _extract_reasoning_text(obj: Any) -> str:
    """Extract reasoning text from an SDK message or streaming delta."""
    reasoning = getattr(obj, "reasoning_content", None)
    if reasoning:
        return str(reasoning)
    details = getattr(obj, "reasoning_details", None)
    if not details:
        return ""
    parts: list[str] = []
    for detail in details:
        text = (
            detail.get("text")
            if isinstance(detail, dict)
            else getattr(detail, "text", None)
        )
        if text:
            parts.append(str(text))
    return "".join(parts)


def _extract_cached_prompt_tokens(usage: Any) -> int:
    """Read KV-cache hit count from provider usage (DeepSeek or OpenAI-compat)."""
    if usage is None:
        return 0
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if hit is not None:
        return int(hit or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", 0)
        if cached:
            return int(cached)
    return 0


def _usage_from_sdk(usage: Any) -> AIUsage:
    """Build AIUsage from an SDK usage object."""
    if usage is None:
        return AIUsage()
    return AIUsage(
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        cached_prompt_tokens=_extract_cached_prompt_tokens(usage),
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
    )


class LLMClient:
    """Deep OpenAI-compatible client encapsulating provider wire protocols."""

    def __init__(
        self,
        settings: AIProviderSettings,
        logger_: logging.Logger | None = None,
        *,
        client_factory: ClientFactory | None = None,
    ) -> None:
        self._settings = settings
        self._log = logger_ or logger
        self._client_factory = client_factory
        self._profile = resolve_provider_profile(settings)
        self._mimo_cache: ReasoningCache | None = (
            ReasoningCache() if self._profile.uses_mimo_reasoning_cache else None
        )

    @property
    def profile(self) -> ProviderProfile:
        """Resolved immutable Provider Profile for this client instance."""
        return self._profile

    def _new_sdk_client(self) -> Any:
        factory = self._client_factory
        if factory is None:
            if _OpenAI is None:
                raise RuntimeError("openai package is not installed") from _OPENAI_IMPORT_ERROR
            factory = _OpenAI
        return factory(
            base_url=self._settings.base_url,
            api_key=self._settings.api_key,
            max_retries=0,
        )

    def _prepare_request(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None,
        reasoning_effort: str | None,
        timeout_s: float,
        stream: bool,
    ) -> _PreparedRequest:
        want_thinking = bool(
            thinking if thinking is not None else self._settings.thinking
        )
        raw_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else self._settings.reasoning_effort
        )
        thinking_extra, effort = _resolve_thinking_params(
            self._profile,
            self._settings.model or "",
            thinking=want_thinking,
            reasoning_effort=raw_effort,
        )
        thinking_on = _thinking_enabled(thinking_extra, effort)
        if self._profile.uses_anthropic_messages_api:
            api_messages, system_param = _hoist_system_messages(messages)
        else:
            api_messages, system_param = messages, None

        if self._mimo_cache is not None:
            api_messages = patch_messages_for_mimo(
                api_messages,
                model=self._settings.model or "",
                reasoning_cache=self._mimo_cache,
            )

        extra_body = dict(thinking_extra)
        if system_param:
            extra_body["system"] = system_param

        create_kwargs: dict[str, Any] = {
            "model": self._settings.model,
            "messages": api_messages,
            "timeout": timeout_s,
            "max_tokens": self._profile.max_output_tokens,
        }
        if extra_body:
            create_kwargs["extra_body"] = extra_body
        if effort is not None:
            create_kwargs["reasoning_effort"] = effort
        if not thinking_on and self._profile.force_zero_temperature_without_thinking:
            create_kwargs["temperature"] = 0
        if stream:
            create_kwargs["stream"] = True
            create_kwargs["stream_options"] = {"include_usage": True}
        return _PreparedRequest(
            api_messages=api_messages,
            create_kwargs=create_kwargs,
            thinking_enabled=thinking_on,
            effort=effort,
            system_hoisted=bool(system_param),
        )

    def _build_reply(
        self,
        *,
        api_messages: list[dict[str, Any]],
        content: str,
        reasoning_content: str,
        usage: AIUsage,
        request_id: str,
        model_name: str,
        latency_ms: float,
        tool_calls: Any = None,
    ) -> AIReply:
        if self._mimo_cache is not None:
            store_reasoning_from_response(
                api_messages,
                response_message_dict(content, reasoning_content, tool_calls),
                self._mimo_cache,
            )
        raw: dict[str, Any] = {
            "id": request_id,
            "model": model_name,
            "content": content,
            "reasoning_content": reasoning_content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "cached_prompt_tokens": usage.cached_prompt_tokens,
                "cache_miss_tokens": usage.cache_miss_tokens,
                "cache_hit_rate_pct": round(usage.cache_hit_rate * 100, 1),
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            "latency_ms": latency_ms,
        }
        if usage.prompt_tokens > 0:
            hit_rate = usage.cached_prompt_tokens / usage.prompt_tokens * 100
            self._log.info(
                "KV-cache: hit=%d miss=%d total_prompt=%d hit_rate=%.1f%%",
                usage.cached_prompt_tokens,
                usage.prompt_tokens - usage.cached_prompt_tokens,
                usage.prompt_tokens,
                hit_rate,
            )
        return AIReply(
            content=content,
            reasoning_content=reasoning_content,
            raw=raw,
            usage=usage,
            request_id=request_id,
            latency_ms=latency_ms,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        context_window: int | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        """Send messages to the configured provider and return a structured reply."""
        del context_window
        if cancel_token is not None and cancel_token.is_set():
            raise CancelledError("Request cancelled before API call")

        prepared = self._prepare_request(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
            stream=False,
        )
        masked_key = mask_secret(self._settings.api_key)
        self._log.debug(
            "LLMClient.chat: model=%s thinking=%s effort=%s max_tokens=%s "
            "system_hoisted=%s key=...%s msgs=%d",
            self._settings.model,
            prepared.thinking_enabled,
            prepared.effort,
            self._profile.max_output_tokens,
            prepared.system_hoisted,
            masked_key[-4:] if len(masked_key) >= 4 else "****",
            len(prepared.api_messages),
        )

        client = self._new_sdk_client()
        t0 = time.monotonic()
        try:
            response = client.chat.completions.create(**prepared.create_kwargs)
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            self._log.error("LLMClient API error after %.0f ms: %s", latency_ms, exc)
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        msg = response.choices[0].message
        content = msg.content or ""
        reasoning_content = _extract_reasoning_text(msg)
        usage = _usage_from_sdk(getattr(response, "usage", None))
        request_id = getattr(response, "id", "") or ""
        model_name = getattr(response, "model", "") or ""

        self._log.debug(
            "LLMClient.chat done: latency=%.0f ms tokens=%d/%d",
            latency_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
        )

        return self._build_reply(
            api_messages=prepared.api_messages,
            content=content,
            reasoning_content=reasoning_content,
            usage=usage,
            request_id=request_id,
            model_name=model_name,
            latency_ms=latency_ms,
            tool_calls=getattr(msg, "tool_calls", None),
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Callable[[str], None] | None = None,
        on_content_token: Callable[[str], None] | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        """Stream messages to the configured provider, invoking callbacks per token."""
        if cancel_token is not None and cancel_token.is_set():
            raise CancelledError("Request cancelled before API call")

        prepared = self._prepare_request(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
            stream=True,
        )
        self._log.info(
            "LLMClient.stream_chat: model=%s thinking=%s reasoning_effort=%s "
            "max_tokens=%s system_hoisted=%s msgs=%d",
            self._settings.model,
            prepared.thinking_enabled,
            prepared.effort,
            self._profile.max_output_tokens,
            prepared.system_hoisted,
            len(prepared.api_messages),
        )
        client = self._new_sdk_client()
        t0 = time.monotonic()
        reasoning_content = ""
        content = ""
        request_id = ""
        model_name = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cached_tokens = 0
        stream_tool_calls: dict[int, dict[str, Any]] = {}

        try:
            try:
                stream = client.chat.completions.create(**prepared.create_kwargs)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 400:
                    raise
                self._log.debug("stream_options not supported; retrying without it")
                kwargs_no_so = dict(prepared.create_kwargs)
                kwargs_no_so.pop("stream_options", None)
                stream = client.chat.completions.create(**kwargs_no_so)
            for chunk in stream:
                if cancel_token is not None and cancel_token.is_set():
                    raise CancelledError("Request cancelled during streaming")

                chunk_usage_obj = getattr(chunk, "usage", None)
                if chunk_usage_obj is not None:
                    cu = _usage_from_sdk(chunk_usage_obj)
                    prompt_tokens = cu.prompt_tokens or prompt_tokens
                    completion_tokens = cu.completion_tokens or completion_tokens
                    total_tokens = cu.total_tokens or total_tokens
                    cached_tokens = cu.cached_prompt_tokens or cached_tokens

                if not getattr(chunk, "choices", None):
                    continue

                request_id = request_id or (getattr(chunk, "id", "") or "")
                model_name = model_name or (getattr(chunk, "model", "") or "")

                delta = getattr(chunk.choices[0], "delta", None)
                if delta is None:
                    continue

                r = _extract_reasoning_text(delta)
                if r:
                    reasoning_content += r
                    if on_reasoning_token is not None:
                        on_reasoning_token(r)
                delta_content = getattr(delta, "content", None)
                if delta_content:
                    content += delta_content
                    if on_content_token is not None:
                        on_content_token(delta_content)
                delta_tc = getattr(delta, "tool_calls", None)
                if delta_tc:
                    accumulate_stream_tool_calls(stream_tool_calls, delta_tc)
        except CancelledError:
            raise
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            self._log.error("LLMClient stream error after %.0f ms: %s", latency_ms, exc)
            raise

        latency_ms = (time.monotonic() - t0) * 1000
        usage = AIUsage(
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        self._log.info(
            "LLMClient.stream_chat done: latency=%.0f ms "
            "reasoning_chars=%d content_chars=%d thinking=%s effort=%s",
            latency_ms,
            len(reasoning_content),
            len(content),
            prepared.thinking_enabled,
            prepared.effort,
        )
        if not content.strip():
            self._log.warning(
                "API returned empty content (model=%s base_url=%s). "
                "Check raw response tab; ensure model ID and provider route match.",
                self._settings.model,
                self._settings.base_url,
            )
        if prepared.thinking_enabled and len(reasoning_content) < 80:
            self._log.warning(
                "Thinking enabled but reasoning_content is very short (%d chars); "
                "check model ID, provider route, and reasoning_effort=%s.",
                len(reasoning_content),
                prepared.effort,
            )
        return self._build_reply(
            api_messages=prepared.api_messages,
            content=content,
            reasoning_content=reasoning_content,
            usage=usage,
            request_id=request_id,
            model_name=model_name,
            latency_ms=latency_ms,
            tool_calls=[
                stream_tool_calls[idx] for idx in sorted(stream_tool_calls)
            ]
            if stream_tool_calls
            else None,
        )
