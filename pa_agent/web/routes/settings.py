"""Web Settings REST API, Provider Profile custody, and live test probes (``/api/settings/*``)."""
from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from pa_agent.ai.provider import (
    ProviderId,
    ProviderProbeErrorType,
    ProviderProbeResult,
    ThinkingProtocol,
    format_provider_status_label,
    list_provider_presets,
    probe_provider_connection,
    resolve_provider_profile,
)
from pa_agent.config.paths import SETTINGS_JSON_PATH
from pa_agent.config.settings import (
    AIProviderSettings,
    DataSourceKind,
    DecisionStance,
    KronosDevice,
    KronosModelSize,
    NormalizationMode,
    ReasoningEffort,
    Settings,
    collect_settings_secrets,
    load_settings,
    save_settings,
    validate_feishu_webhook_url,
    validate_kronos_hf_endpoint,
    validate_kronos_local_model_dir,
    validate_provider_fields,
)
from pa_agent.data.kline_adjust import apply_kline_adjust_from_settings
from pa_agent.notify import NotifyChannel, NotifyTestResult
from pa_agent.notify.feishu_notifier import send_test_message as send_feishu_test_message
from pa_agent.notify.pushplus_notifier import (
    resolve_pushplus_token,
)
from pa_agent.notify.pushplus_notifier import (
    send_test_message as send_pushplus_test_message,
)
from pa_agent.security import (
    is_masked_placeholder,
    mask_credential_display,
    redact_secrets,
)
from pa_agent.util.logging import update_api_key, update_masked_secrets
from pa_agent.web.errors import WebAPIError

logger = logging.getLogger(__name__)

KlineAdjustMode = Literal["qfq", "hfq", "none"]
WebSettingsDataSourceKind = Literal[
    "tradingview", "ashare", "akshare", "eastmoney_futures", "tushare"
]

AIProbeFn = Callable[[AIProviderSettings], ProviderProbeResult]
FeishuTestFn = Callable[..., NotifyTestResult]
PushPlusTestFn = Callable[..., NotifyTestResult]


# ── Local Pydantic v2 Schemas (T2-scoped to minimize parallel merge conflicts) ─


class ProviderProfileOut(BaseModel):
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
    status_label: str


class ProviderPresetOut(BaseModel):
    id: ProviderId
    name: str
    base_url: str
    default_model: str
    suggested_models: list[str]
    default_context_window: int
    description: str


class ProviderSettingsOut(BaseModel):
    model: str
    base_url: str
    has_api_key: bool
    api_key_masked: str
    thinking: bool
    reasoning_effort: ReasoningEffort
    context_window: int


class GeneralSettingsOut(BaseModel):
    analysis_bar_count: int
    last_data_source: DataSourceKind
    kline_adjust: KlineAdjustMode
    last_tradingview_exchange: str
    last_symbol: str
    last_timeframe: str
    incremental_max_new_bars: int
    decision_stance: DecisionStance
    decision_confidence_threshold: int
    enable_next_bar_prediction: bool
    structure_flip_cooldown_bars: int


class ValidationSettingsOut(BaseModel):
    normalization_mode: NormalizationMode
    stage1_coherence_checks: bool
    stage2_coherence_checks: bool
    trace_semantic_checks: bool
    strict_bar_by_bar_features: bool
    disable_truncation_repair: bool
    retry_enabled: bool
    retry_max: int
    retry_max_semantic: int
    retry_stage2: bool


class PromptSettingsOut(BaseModel):
    stage2_load_full_strategy_library: bool
    experience_max_entries: int
    experience_max_chars_per_entry: int
    stage1_inject_pattern_briefs: bool


class FeishuSettingsOut(BaseModel):
    enabled: bool
    has_webhook_url: bool
    webhook_url_masked: str
    has_secret: bool
    secret_masked: str
    app_id: str
    has_app_secret: bool
    app_secret_masked: str
    notify_on_order_only: bool


class PushPlusSettingsOut(BaseModel):
    enabled: bool
    has_token: bool
    token_masked: str
    has_env_token: bool


class TushareSettingsOut(BaseModel):
    has_token: bool
    token_masked: str


class KronosSettingsOut(BaseModel):
    model_size: KronosModelSize
    device: KronosDevice
    lookback: int
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    inject_into_analysis: bool
    hf_endpoint: str
    local_model_dir: str


class SettingsResponse(BaseModel):
    provider: ProviderSettingsOut
    provider_profile: ProviderProfileOut
    provider_presets: list[ProviderPresetOut]
    general: GeneralSettingsOut
    validation: ValidationSettingsOut
    prompt: PromptSettingsOut
    feishu: FeishuSettingsOut
    pushplus: PushPlusSettingsOut
    tushare: TushareSettingsOut
    kronos: KronosSettingsOut


class ProviderSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    thinking: bool | None = None
    reasoning_effort: ReasoningEffort | None = None
    context_window: int | None = Field(default=None, ge=1024, le=10_000_000)


class GeneralSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis_bar_count: int | None = Field(default=None, ge=2, le=5000)
    last_data_source: WebSettingsDataSourceKind | None = None
    kline_adjust: KlineAdjustMode | None = None
    last_tradingview_exchange: str | None = None
    last_symbol: str | None = None
    last_timeframe: str | None = None
    incremental_max_new_bars: int | None = Field(default=None, ge=0, le=500)
    decision_stance: DecisionStance | None = None
    decision_confidence_threshold: int | None = Field(default=None, ge=0, le=100)
    enable_next_bar_prediction: bool | None = None
    structure_flip_cooldown_bars: int | None = Field(default=None, ge=1, le=50)


class ValidationSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normalization_mode: NormalizationMode | None = None
    stage1_coherence_checks: bool | None = None
    stage2_coherence_checks: bool | None = None
    trace_semantic_checks: bool | None = None
    strict_bar_by_bar_features: bool | None = None
    disable_truncation_repair: bool | None = None
    retry_enabled: bool | None = None
    retry_max: int | None = Field(default=None, ge=0, le=5)
    retry_max_semantic: int | None = Field(default=None, ge=0, le=3)
    retry_stage2: bool | None = None


class PromptSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage2_load_full_strategy_library: bool | None = None
    experience_max_entries: int | None = Field(default=None, ge=0, le=10)
    experience_max_chars_per_entry: int | None = Field(default=None, ge=100, le=4000)
    stage1_inject_pattern_briefs: bool | None = None


class FeishuSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    webhook_url: str | None = None
    clear_webhook_url: bool = False
    secret: str | None = None
    clear_secret: bool = False
    app_id: str | None = None
    app_secret: str | None = None
    clear_app_secret: bool = False
    notify_on_order_only: bool | None = None


class PushPlusSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    token: str | None = None
    clear_token: bool = False


class TushareSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str | None = None
    clear_token: bool = False


class KronosSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_size: KronosModelSize | None = None
    device: KronosDevice | None = None
    lookback: int | None = Field(default=None, ge=10, le=2048)
    pred_len: int | None = Field(default=None, ge=1, le=120)
    sample_count: int | None = Field(default=None, ge=1, le=30)
    temperature: float | None = Field(default=None, gt=0.0, le=5.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    inject_into_analysis: bool | None = None
    hf_endpoint: str | None = None
    local_model_dir: str | None = None


class SettingsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: ProviderSettingsPatch | None = None
    general: GeneralSettingsPatch | None = None
    validation: ValidationSettingsPatch | None = None
    prompt: PromptSettingsPatch | None = None
    feishu: FeishuSettingsPatch | None = None
    pushplus: PushPlusSettingsPatch | None = None
    tushare: TushareSettingsPatch | None = None
    kronos: KronosSettingsPatch | None = None


class TestAIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    thinking: bool | None = None
    reasoning_effort: ReasoningEffort | None = None
    context_window: int | None = Field(default=None, ge=1024, le=10_000_000)


class TestAIResponse(BaseModel):
    ok: bool
    provider_id: ProviderId
    display_name: str
    model: str
    latency_ms: int
    reply_preview: str = ""
    error_type: ProviderProbeErrorType | None = None
    status_code: int | None = None
    message: str


class TestNotifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: NotifyChannel
    webhook_url: str | None = None
    secret: str | None = None
    token: str | None = None


class TestNotifyResponse(BaseModel):
    ok: bool
    channel: NotifyChannel
    latency_ms: int
    message: str
    error_code: str | None = None


# ── Helpers ───────────────────────────────────────────────────────────────────


def _resolve_secret_update(
    existing: str,
    candidate: str | None,
    *,
    clear: bool = False,
    is_url: bool = False,
) -> str:
    """Apply secret-preserving semantics: blank or masked placeholders retain *existing*."""
    if clear:
        return ""
    if candidate is None:
        return existing
    cleaned = candidate.strip()
    existing_masked = mask_credential_display(existing, is_url=is_url)
    if is_masked_placeholder(
        cleaned,
        existing_secret=existing,
        existing_masked=existing_masked,
    ):
        return existing
    return cleaned


def _serialize_settings(settings: Settings) -> SettingsResponse:
    profile = resolve_provider_profile(settings.provider)
    presets = [
        ProviderPresetOut(
            id=preset.id,
            name=preset.name,
            base_url=preset.base_url,
            default_model=preset.default_model,
            suggested_models=list(preset.suggested_models),
            default_context_window=preset.default_context_window,
            description=preset.description,
        )
        for preset in list_provider_presets()
    ]

    api_key = (settings.provider.api_key or "").strip()
    webhook_url = (settings.feishu.webhook_url or "").strip()
    feishu_secret = (settings.feishu.secret or "").strip()
    feishu_app_secret = (settings.feishu.app_secret or "").strip()
    pushplus_token = (settings.pushplus.token or "").strip()
    tushare_token = (settings.tushare.token or "").strip()
    has_env_pushplus = bool((os.environ.get("PUSHPLUS_TOKEN") or "").strip())

    return SettingsResponse(
        provider=ProviderSettingsOut(
            model=settings.provider.model,
            base_url=settings.provider.base_url,
            has_api_key=bool(api_key),
            api_key_masked=mask_credential_display(api_key),
            thinking=settings.provider.thinking,
            reasoning_effort=settings.provider.reasoning_effort,
            context_window=settings.provider.context_window,
        ),
        provider_profile=ProviderProfileOut(
            provider_id=profile.provider_id,
            display_name=profile.display_name,
            thinking_protocol=profile.thinking_protocol,
            max_output_tokens=profile.max_output_tokens,
            supports_kv_prefix_chain=profile.supports_kv_prefix_chain,
            preserve_assistant_reasoning=profile.preserve_assistant_reasoning,
            uses_mimo_reasoning_cache=profile.uses_mimo_reasoning_cache,
            uses_anthropic_messages_api=profile.uses_anthropic_messages_api,
            force_zero_temperature_without_thinking=profile.force_zero_temperature_without_thinking,
            uses_claude_adaptive_thinking=profile.uses_claude_adaptive_thinking,
            status_label=format_provider_status_label(settings.provider, style="panel"),
        ),
        provider_presets=presets,
        general=GeneralSettingsOut(
            analysis_bar_count=settings.general.analysis_bar_count,
            last_data_source=settings.general.last_data_source,
            kline_adjust=settings.general.kline_adjust,
            last_tradingview_exchange=settings.general.last_tradingview_exchange,
            last_symbol=settings.general.last_symbol,
            last_timeframe=settings.general.last_timeframe,
            incremental_max_new_bars=settings.general.incremental_max_new_bars,
            decision_stance=settings.general.decision_stance,
            decision_confidence_threshold=settings.general.decision_confidence_threshold,
            enable_next_bar_prediction=settings.general.enable_next_bar_prediction,
            structure_flip_cooldown_bars=settings.general.structure_flip_cooldown_bars,
        ),
        validation=ValidationSettingsOut(
            normalization_mode=settings.validation.normalization_mode,
            stage1_coherence_checks=settings.validation.stage1_coherence_checks,
            stage2_coherence_checks=settings.validation.stage2_coherence_checks,
            trace_semantic_checks=settings.validation.trace_semantic_checks,
            strict_bar_by_bar_features=settings.validation.strict_bar_by_bar_features,
            disable_truncation_repair=settings.validation.disable_truncation_repair,
            retry_enabled=settings.validation.retry_enabled,
            retry_max=settings.validation.retry_max,
            retry_max_semantic=settings.validation.retry_max_semantic,
            retry_stage2=settings.validation.retry_stage2,
        ),
        prompt=PromptSettingsOut(
            stage2_load_full_strategy_library=settings.prompt.stage2_load_full_strategy_library,
            experience_max_entries=settings.prompt.experience_max_entries,
            experience_max_chars_per_entry=settings.prompt.experience_max_chars_per_entry,
            stage1_inject_pattern_briefs=settings.prompt.stage1_inject_pattern_briefs,
        ),
        feishu=FeishuSettingsOut(
            enabled=settings.feishu.enabled,
            has_webhook_url=bool(webhook_url),
            webhook_url_masked=mask_credential_display(webhook_url, is_url=True),
            has_secret=bool(feishu_secret),
            secret_masked=mask_credential_display(feishu_secret),
            app_id=settings.feishu.app_id,
            has_app_secret=bool(feishu_app_secret),
            app_secret_masked=mask_credential_display(feishu_app_secret),
            notify_on_order_only=settings.feishu.notify_on_order_only,
        ),
        pushplus=PushPlusSettingsOut(
            enabled=settings.pushplus.enabled,
            has_token=bool(pushplus_token),
            token_masked=mask_credential_display(pushplus_token),
            has_env_token=has_env_pushplus,
        ),
        tushare=TushareSettingsOut(
            has_token=bool(tushare_token),
            token_masked=mask_credential_display(tushare_token),
        ),
        kronos=KronosSettingsOut(
            model_size=settings.kronos.model_size,
            device=settings.kronos.device,
            lookback=settings.kronos.lookback,
            pred_len=settings.kronos.pred_len,
            sample_count=settings.kronos.sample_count,
            temperature=settings.kronos.temperature,
            top_p=settings.kronos.top_p,
            inject_into_analysis=settings.kronos.inject_into_analysis,
            hf_endpoint=settings.kronos.hf_endpoint,
            local_model_dir=settings.kronos.local_model_dir,
        ),
    )


def _hot_apply_settings(
    settings: Settings,
    *,
    extra_secrets: Iterable[str] = (),
) -> None:
    """Apply runtime process settings immediately without restarting the server."""
    apply_kline_adjust_from_settings(settings)
    update_api_key(settings.provider.api_key)
    combined = (*collect_settings_secrets(settings), *extra_secrets)
    update_masked_secrets(combined)


class SettingsService:
    """Thread-safe settings persistence, custody, hot-reload, and live test probes."""

    def __init__(
        self,
        *,
        settings_path: Path = SETTINGS_JSON_PATH,
        ai_probe_fn: AIProbeFn | None = None,
        feishu_test_fn: FeishuTestFn | None = None,
        pushplus_test_fn: PushPlusTestFn | None = None,
        extra_secrets_fn: Callable[[], Iterable[str]] | None = None,
    ) -> None:
        self._settings_path = settings_path
        self._ai_probe_fn = ai_probe_fn or probe_provider_connection
        self._feishu_test_fn = feishu_test_fn or send_feishu_test_message
        self._pushplus_test_fn = pushplus_test_fn or send_pushplus_test_message
        self._extra_secrets_fn = extra_secrets_fn
        self._lock = threading.Lock()

    @property
    def settings_path(self) -> Path:
        return self._settings_path

    def _extra_secrets(self) -> tuple[str, ...]:
        if self._extra_secrets_fn is None:
            return ()
        try:
            return tuple(
                s.strip()
                for s in self._extra_secrets_fn()
                if isinstance(s, str) and s.strip()
            )
        except Exception:
            return ()

    def _sync_masked_secrets(self, settings: Settings) -> tuple[str, ...]:
        combined = tuple(
            dict.fromkeys(
                s
                for s in (*collect_settings_secrets(settings), *self._extra_secrets())
                if s
            )
        )
        update_api_key(settings.provider.api_key)
        update_masked_secrets(combined)
        return combined

    def load_current_settings(self) -> Settings:
        with self._lock:
            settings = load_settings(self._settings_path)
        self._sync_masked_secrets(settings)
        return settings

    def get_settings(self) -> SettingsResponse:
        settings = self.load_current_settings()
        return _serialize_settings(settings)

    def active_secrets(self) -> tuple[str, ...]:
        """Return currently configured secrets for centralized error/log masking."""
        try:
            with self._lock:
                settings = load_settings(self._settings_path)
            return tuple(
                dict.fromkeys(
                    s
                    for s in (*collect_settings_secrets(settings), *self._extra_secrets())
                    if s
                )
            )
        except Exception:
            return self._extra_secrets()

    def update_settings(self, patch: SettingsUpdateRequest) -> SettingsResponse:
        with self._lock:
            current = load_settings(self._settings_path)
            updated = current.model_copy(deep=True)

            candidate_secrets: list[str] = list(collect_settings_secrets(current))

            if patch.provider is not None:
                p = patch.provider
                if p.api_key and p.api_key.strip():
                    candidate_secrets.append(p.api_key.strip())
                next_model = (
                    p.model.strip() if p.model is not None else updated.provider.model.strip()
                )
                next_base_url = (
                    p.base_url.strip()
                    if p.base_url is not None
                    else updated.provider.base_url.strip()
                )
                field_err = validate_provider_fields(next_model, next_base_url)
                if field_err:
                    raise WebAPIError(
                        422,
                        "invalid_provider_config",
                        redact_secrets(field_err, candidate_secrets),
                    )
                updated.provider.model = next_model
                updated.provider.base_url = next_base_url
                updated.provider.api_key = _resolve_secret_update(
                    updated.provider.api_key,
                    p.api_key,
                    clear=p.clear_api_key,
                )
                if p.thinking is not None:
                    updated.provider.thinking = p.thinking
                if p.reasoning_effort is not None:
                    updated.provider.reasoning_effort = p.reasoning_effort
                if p.context_window is not None:
                    updated.provider.context_window = p.context_window

            if patch.general is not None:
                g = patch.general
                if g.analysis_bar_count is not None:
                    updated.general.analysis_bar_count = g.analysis_bar_count
                if g.last_data_source is not None:
                    updated.general.last_data_source = g.last_data_source
                if g.kline_adjust is not None:
                    updated.general.kline_adjust = g.kline_adjust
                if g.last_tradingview_exchange is not None:
                    updated.general.last_tradingview_exchange = g.last_tradingview_exchange.strip()
                if g.last_symbol is not None:
                    updated.general.last_symbol = g.last_symbol.strip()
                if g.last_timeframe is not None:
                    updated.general.last_timeframe = g.last_timeframe.strip()
                if g.incremental_max_new_bars is not None:
                    updated.general.incremental_max_new_bars = g.incremental_max_new_bars
                if g.decision_stance is not None:
                    updated.general.decision_stance = g.decision_stance
                if g.decision_confidence_threshold is not None:
                    updated.general.decision_confidence_threshold = (
                        g.decision_confidence_threshold
                    )
                if g.enable_next_bar_prediction is not None:
                    updated.general.enable_next_bar_prediction = g.enable_next_bar_prediction
                if g.structure_flip_cooldown_bars is not None:
                    updated.general.structure_flip_cooldown_bars = g.structure_flip_cooldown_bars

            if patch.validation is not None:
                v = patch.validation
                if v.normalization_mode is not None:
                    updated.validation.normalization_mode = v.normalization_mode
                if v.stage1_coherence_checks is not None:
                    updated.validation.stage1_coherence_checks = v.stage1_coherence_checks
                if v.stage2_coherence_checks is not None:
                    updated.validation.stage2_coherence_checks = v.stage2_coherence_checks
                if v.trace_semantic_checks is not None:
                    updated.validation.trace_semantic_checks = v.trace_semantic_checks
                if v.strict_bar_by_bar_features is not None:
                    updated.validation.strict_bar_by_bar_features = v.strict_bar_by_bar_features
                if v.disable_truncation_repair is not None:
                    updated.validation.disable_truncation_repair = v.disable_truncation_repair
                if v.retry_enabled is not None:
                    updated.validation.retry_enabled = v.retry_enabled
                if v.retry_max is not None:
                    updated.validation.retry_max = v.retry_max
                if v.retry_max_semantic is not None:
                    updated.validation.retry_max_semantic = v.retry_max_semantic
                if v.retry_stage2 is not None:
                    updated.validation.retry_stage2 = v.retry_stage2

            if patch.prompt is not None:
                pr = patch.prompt
                if pr.stage2_load_full_strategy_library is not None:
                    updated.prompt.stage2_load_full_strategy_library = (
                        pr.stage2_load_full_strategy_library
                    )
                if pr.experience_max_entries is not None:
                    updated.prompt.experience_max_entries = pr.experience_max_entries
                if pr.experience_max_chars_per_entry is not None:
                    updated.prompt.experience_max_chars_per_entry = (
                        pr.experience_max_chars_per_entry
                    )
                if pr.stage1_inject_pattern_briefs is not None:
                    updated.prompt.stage1_inject_pattern_briefs = pr.stage1_inject_pattern_briefs

            if patch.feishu is not None:
                f = patch.feishu
                for raw_secret in (f.webhook_url, f.secret, f.app_secret):
                    if raw_secret and raw_secret.strip():
                        candidate_secrets.append(raw_secret.strip())
                next_webhook = _resolve_secret_update(
                    updated.feishu.webhook_url,
                    f.webhook_url,
                    clear=f.clear_webhook_url,
                    is_url=True,
                )
                webhook_err = validate_feishu_webhook_url(next_webhook, allow_empty=True)
                if webhook_err:
                    raise WebAPIError(
                        422,
                        "invalid_feishu_webhook",
                        webhook_err,
                    )
                updated.feishu.webhook_url = next_webhook
                updated.feishu.secret = _resolve_secret_update(
                    updated.feishu.secret,
                    f.secret,
                    clear=f.clear_secret,
                )
                updated.feishu.app_secret = _resolve_secret_update(
                    updated.feishu.app_secret,
                    f.app_secret,
                    clear=f.clear_app_secret,
                )
                if f.enabled is not None:
                    updated.feishu.enabled = f.enabled
                if f.app_id is not None:
                    updated.feishu.app_id = f.app_id.strip()
                if f.notify_on_order_only is not None:
                    updated.feishu.notify_on_order_only = f.notify_on_order_only

            if patch.pushplus is not None:
                pp = patch.pushplus
                if pp.token and pp.token.strip():
                    candidate_secrets.append(pp.token.strip())
                updated.pushplus.token = _resolve_secret_update(
                    updated.pushplus.token,
                    pp.token,
                    clear=pp.clear_token,
                )
                if pp.enabled is not None:
                    updated.pushplus.enabled = pp.enabled
                if updated.pushplus.enabled and not resolve_pushplus_token(updated):
                    raise WebAPIError(
                        422,
                        "missing_pushplus_token",
                        "已启用 PushPlus 通知, 但尚未配置 Token (或设置环境变量 PUSHPLUS_TOKEN)。",
                    )

            if patch.tushare is not None:
                ts = patch.tushare
                if ts.token and ts.token.strip():
                    candidate_secrets.append(ts.token.strip())
                updated.tushare.token = _resolve_secret_update(
                    updated.tushare.token,
                    ts.token,
                    clear=ts.clear_token,
                )

            if patch.kronos is not None:
                kr = patch.kronos
                if kr.hf_endpoint is not None:
                    ep_err = validate_kronos_hf_endpoint(kr.hf_endpoint)
                    if ep_err:
                        raise WebAPIError(422, "invalid_kronos_config", ep_err)
                    updated.kronos.hf_endpoint = kr.hf_endpoint.strip()
                if kr.local_model_dir is not None:
                    dir_err = validate_kronos_local_model_dir(kr.local_model_dir)
                    if dir_err:
                        raise WebAPIError(422, "invalid_kronos_config", dir_err)
                    updated.kronos.local_model_dir = kr.local_model_dir.strip()
                if kr.model_size is not None:
                    updated.kronos.model_size = kr.model_size
                if kr.device is not None:
                    updated.kronos.device = kr.device
                if kr.lookback is not None:
                    updated.kronos.lookback = kr.lookback
                if kr.pred_len is not None:
                    updated.kronos.pred_len = kr.pred_len
                if kr.sample_count is not None:
                    updated.kronos.sample_count = kr.sample_count
                if kr.temperature is not None:
                    updated.kronos.temperature = kr.temperature
                if kr.top_p is not None:
                    updated.kronos.top_p = kr.top_p
                if kr.inject_into_analysis is not None:
                    updated.kronos.inject_into_analysis = kr.inject_into_analysis

            save_settings(updated, self._settings_path)
            _hot_apply_settings(updated, extra_secrets=self._extra_secrets())
            return _serialize_settings(updated)

    def test_ai(self, req: TestAIRequest) -> TestAIResponse:
        current = self.load_current_settings()
        effective = current.provider.model_copy(deep=True)
        if req.model is not None:
            effective.model = req.model.strip()
        if req.base_url is not None:
            effective.base_url = req.base_url.strip()
        if req.api_key is not None:
            effective.api_key = _resolve_secret_update(
                effective.api_key,
                req.api_key,
                clear=False,
            )
        if req.thinking is not None:
            effective.thinking = req.thinking
        if req.reasoning_effort is not None:
            effective.reasoning_effort = req.reasoning_effort
        if req.context_window is not None:
            effective.context_window = req.context_window

        secrets_to_mask = (
            *collect_settings_secrets(current),
            effective.api_key,
            req.api_key or "",
        )
        result = self._ai_probe_fn(effective)
        return TestAIResponse(
            ok=result.ok,
            provider_id=result.provider_id,
            display_name=result.display_name,
            model=result.model,
            latency_ms=result.latency_ms,
            reply_preview=redact_secrets(result.reply_preview, secrets_to_mask),
            error_type=result.error_type,
            status_code=result.status_code,
            message=redact_secrets(result.message, secrets_to_mask),
        )

    def test_notify(self, req: TestNotifyRequest) -> TestNotifyResponse:
        current = self.load_current_settings()
        secrets_to_mask: list[str] = list(collect_settings_secrets(current))

        if req.channel == "feishu":
            if req.webhook_url and req.webhook_url.strip():
                secrets_to_mask.append(req.webhook_url.strip())
            if req.secret and req.secret.strip():
                secrets_to_mask.append(req.secret.strip())
            webhook_url = _resolve_secret_update(
                current.feishu.webhook_url,
                req.webhook_url,
                is_url=True,
            )
            secret = _resolve_secret_update(current.feishu.secret, req.secret)
            result = self._feishu_test_fn(webhook_url=webhook_url, secret=secret)
        else:
            if req.token and req.token.strip():
                secrets_to_mask.append(req.token.strip())
            stored_or_env = resolve_pushplus_token(current)
            token = _resolve_secret_update(stored_or_env, req.token)
            result = self._pushplus_test_fn(token=token)

        return TestNotifyResponse(
            ok=result.ok,
            channel=result.channel,
            latency_ms=result.latency_ms,
            message=redact_secrets(result.message, secrets_to_mask),
            error_code=result.error_code,
        )


# ── Router ────────────────────────────────────────────────────────────────────

router = APIRouter(prefix="/api/settings", tags=["settings"])


def _get_settings_service(request: Request) -> SettingsService:
    svc = getattr(request.app.state, "settings_service", None)
    if isinstance(svc, SettingsService):
        return svc
    auth_svc = getattr(request.app.state, "auth_service", None)
    auth_cfg = getattr(auth_svc, "config", None) if auth_svc is not None else None
    web_pw = str(getattr(auth_cfg, "password", "") or "").strip() if auth_cfg is not None else ""
    created = SettingsService(
        extra_secrets_fn=(lambda: (web_pw,)) if web_pw else None,
    )
    request.app.state.settings_service = created
    return created


@router.get("", response_model=SettingsResponse)
async def get_settings_endpoint(request: Request) -> SettingsResponse:
    svc = _get_settings_service(request)
    return await asyncio.to_thread(svc.get_settings)


@router.put("", response_model=SettingsResponse)
async def put_settings_endpoint(
    body: SettingsUpdateRequest, request: Request
) -> SettingsResponse:
    svc = _get_settings_service(request)
    return await asyncio.to_thread(svc.update_settings, body)


@router.post("/test-ai", response_model=TestAIResponse)
async def test_ai_endpoint(
    request: Request, body: TestAIRequest | None = None
) -> TestAIResponse:
    svc = _get_settings_service(request)
    return await asyncio.to_thread(svc.test_ai, body or TestAIRequest())


@router.post("/test-notify", response_model=TestNotifyResponse)
async def test_notify_endpoint(
    body: TestNotifyRequest, request: Request
) -> TestNotifyResponse:
    svc = _get_settings_service(request)
    return await asyncio.to_thread(svc.test_notify, body)
