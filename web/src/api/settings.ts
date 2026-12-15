import { apiRequest } from './client';
import type { DecisionStance, NotifyChannel } from './types';

export type { DecisionStance, NotifyChannel };

export type ProviderId =
  | 'deepseek'
  | 'minimax'
  | 'kkai'
  | 'yunwu'
  | 'packyapi'
  | 'ark'
  | 'sensenova'
  | 'bai'
  | 'mimo'
  | 'openai_compat';

export type ThinkingProtocol =
  | 'deepseek_native'
  | 'minimax_adaptive'
  | 'kkai_proxy'
  | 'packy_anthropic'
  | 'claude_adaptive'
  | 'claude_budget'
  | 'ark'
  | 'sensenova'
  | 'bai'
  | 'mimo'
  | 'openai_compat';

export type ReasoningEffort = 'low' | 'medium' | 'high' | 'max';
export type KlineAdjustMode = 'qfq' | 'hfq' | 'none';
export type NormalizationMode = 'strict' | 'lenient';
export type KronosModelSize = 'mini' | 'small' | 'base';
export type KronosDevice = 'auto' | 'cuda' | 'mps' | 'cpu';
export type SettingsDataSourceKind =
  | 'mt5'
  | 'tradingview'
  | 'ashare'
  | 'akshare'
  | 'eastmoney_futures'
  | 'tushare';
export type WebSettingsDataSourceKind = Exclude<SettingsDataSourceKind, 'mt5'>;
export type ProviderProbeErrorType =
  | 'invalid_config'
  | 'missing_api_key'
  | 'network_error'
  | 'rate_limited'
  | 'quota_exhausted'
  | 'auth_error'
  | 'server_error'
  | 'provider_error';

export interface ProviderProfile {
  provider_id: ProviderId;
  display_name: string;
  thinking_protocol: ThinkingProtocol;
  max_output_tokens: number;
  supports_kv_prefix_chain: boolean;
  preserve_assistant_reasoning: boolean;
  uses_mimo_reasoning_cache: boolean;
  uses_anthropic_messages_api: boolean;
  force_zero_temperature_without_thinking: boolean;
  uses_claude_adaptive_thinking: boolean;
  status_label: string;
}

export interface ProviderPreset {
  id: ProviderId;
  name: string;
  base_url: string;
  default_model: string;
  suggested_models: string[];
  default_context_window: number;
  description: string;
}

export interface ProviderSettings {
  model: string;
  base_url: string;
  has_api_key: boolean;
  api_key_masked: string;
  thinking: boolean;
  reasoning_effort: ReasoningEffort;
  context_window: number;
}

export interface GeneralSettings {
  analysis_bar_count: number;
  last_data_source: SettingsDataSourceKind;
  kline_adjust: KlineAdjustMode;
  last_tradingview_exchange: string;
  last_symbol: string;
  last_timeframe: string;
  incremental_max_new_bars: number;
  decision_stance: DecisionStance;
  decision_confidence_threshold: number;
  enable_next_bar_prediction: boolean;
  structure_flip_cooldown_bars: number;
}

export interface ValidationSettings {
  normalization_mode: NormalizationMode;
  stage1_coherence_checks: boolean;
  stage2_coherence_checks: boolean;
  trace_semantic_checks: boolean;
  strict_bar_by_bar_features: boolean;
  disable_truncation_repair: boolean;
  retry_enabled: boolean;
  retry_max: number;
  retry_max_semantic: number;
  retry_stage2: boolean;
}

export interface PromptSettings {
  stage2_load_full_strategy_library: boolean;
  experience_max_entries: number;
  experience_max_chars_per_entry: number;
  stage1_inject_pattern_briefs: boolean;
}

export interface FeishuSettings {
  enabled: boolean;
  has_webhook_url: boolean;
  webhook_url_masked: string;
  has_secret: boolean;
  secret_masked: string;
  app_id: string;
  has_app_secret: boolean;
  app_secret_masked: string;
  notify_on_order_only: boolean;
}

export interface PushPlusSettings {
  enabled: boolean;
  has_token: boolean;
  token_masked: string;
  has_env_token: boolean;
}

export interface TushareSettings {
  has_token: boolean;
  token_masked: string;
}

export interface KronosSettings {
  model_size: KronosModelSize;
  device: KronosDevice;
  lookback: number;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  inject_into_analysis: boolean;
  hf_endpoint: string;
  local_model_dir: string;
}

export interface SettingsResponse {
  provider: ProviderSettings;
  provider_profile: ProviderProfile;
  provider_presets: ProviderPreset[];
  general: GeneralSettings;
  validation: ValidationSettings;
  prompt: PromptSettings;
  feishu: FeishuSettings;
  pushplus: PushPlusSettings;
  tushare: TushareSettings;
  kronos: KronosSettings;
}

export interface SettingsUpdateRequest {
  provider?: {
    model?: string;
    base_url?: string;
    api_key?: string;
    clear_api_key?: boolean;
    thinking?: boolean;
    reasoning_effort?: ReasoningEffort;
    context_window?: number;
  };
  general?: {
    analysis_bar_count?: number;
    last_data_source?: WebSettingsDataSourceKind;
    kline_adjust?: KlineAdjustMode;
    last_tradingview_exchange?: string;
    last_symbol?: string;
    last_timeframe?: string;
    incremental_max_new_bars?: number;
    decision_stance?: DecisionStance;
    decision_confidence_threshold?: number;
    enable_next_bar_prediction?: boolean;
    structure_flip_cooldown_bars?: number;
  };
  validation?: {
    normalization_mode?: NormalizationMode;
    stage1_coherence_checks?: boolean;
    stage2_coherence_checks?: boolean;
    trace_semantic_checks?: boolean;
    strict_bar_by_bar_features?: boolean;
    disable_truncation_repair?: boolean;
    retry_enabled?: boolean;
    retry_max?: number;
    retry_max_semantic?: number;
    retry_stage2?: boolean;
  };
  prompt?: {
    stage2_load_full_strategy_library?: boolean;
    experience_max_entries?: number;
    experience_max_chars_per_entry?: number;
    stage1_inject_pattern_briefs?: boolean;
  };
  feishu?: {
    enabled?: boolean;
    webhook_url?: string;
    clear_webhook_url?: boolean;
    secret?: string;
    clear_secret?: boolean;
    app_id?: string;
    app_secret?: string;
    clear_app_secret?: boolean;
    notify_on_order_only?: boolean;
  };
  pushplus?: {
    enabled?: boolean;
    token?: string;
    clear_token?: boolean;
  };
  tushare?: {
    token?: string;
    clear_token?: boolean;
  };
  kronos?: {
    model_size?: KronosModelSize;
    device?: KronosDevice;
    lookback?: number;
    pred_len?: number;
    sample_count?: number;
    temperature?: number;
    top_p?: number;
    inject_into_analysis?: boolean;
    hf_endpoint?: string;
    local_model_dir?: string;
  };
}

export interface TestAIRequest {
  model?: string;
  base_url?: string;
  api_key?: string;
  thinking?: boolean;
  reasoning_effort?: ReasoningEffort;
  context_window?: number;
}

export interface TestAIResponse {
  ok: boolean;
  provider_id: ProviderId;
  display_name: string;
  model: string;
  latency_ms: number;
  reply_preview: string;
  error_type: ProviderProbeErrorType | null;
  status_code: number | null;
  message: string;
}

export interface TestNotifyRequest {
  channel: NotifyChannel;
  webhook_url?: string;
  secret?: string;
  token?: string;
}

export interface TestNotifyResponse {
  ok: boolean;
  channel: NotifyChannel;
  latency_ms: number;
  message: string;
  error_code: string | null;
}

export function getSettings(signal?: AbortSignal): Promise<SettingsResponse> {
  return apiRequest<SettingsResponse>('/api/settings', { method: 'GET', signal });
}

export function updateSettings(payload: SettingsUpdateRequest): Promise<SettingsResponse> {
  return apiRequest<SettingsResponse>('/api/settings', {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
}

export function testAIConnection(payload?: TestAIRequest): Promise<TestAIResponse> {
  return apiRequest<TestAIResponse>('/api/settings/test-ai', {
    method: 'POST',
    body: JSON.stringify(payload ?? {}),
  });
}

export function testNotifyChannel(payload: TestNotifyRequest): Promise<TestNotifyResponse> {
  return apiRequest<TestNotifyResponse>('/api/settings/test-notify', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}
