import { apiRequest, subscribeSSE, type SubscribeSSEOptions } from './client';
import type { KronosDevice, KronosModelSize } from './settings';
import type { JobStatus, WebSourceKind } from './types';

export type { KronosDevice, KronosModelSize };

export type KronosBias = 'bullish' | 'bearish' | 'neutral';
export type KronosAlignmentStatus = 'aligned' | 'divergent' | 'neutral';
export type KronosForecastStage =
  | 'queued'
  | 'fetching_bars'
  | 'loading_model'
  | 'predicting'
  | 'completed'
  | 'cancelled'
  | 'failed';

export const KRONOS_HF_MIRROR_URL = 'https://hf-mirror.com';
export const KRONOS_INSTALL_COMMAND = 'pip install -e ".[kronos]"';

export interface KronosPredictedBar {
  step: number;
  time: number;
  ts_open_ms: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface KronosQuantilePoint {
  step: number;
  time: number;
  ts_open_ms: number;
  p10: number;
  p50: number;
  p90: number;
}

export interface KronosSummaryMetrics {
  bullish_probability_pct: number;
  expected_return_pct: number;
  mean_return_pct: number;
  p10_return_pct: number;
  p90_return_pct: number;
  predicted_high_p90: number;
  predicted_low_p10: number;
  next_bar_bullish_pct: number;
  next_bar_bearish_pct: number;
  next_bar_neutral_pct: number;
  dispersion_pct: number;
  bias: KronosBias;
}

export interface KronosForecastResult {
  source: string;
  symbol: string;
  exchange: string;
  timeframe: string;
  model_size: KronosModelSize;
  device: string;
  lookback_requested: number;
  lookback_used: number;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  latency_ms: number;
  generated_at_ms: number;
  k1_ts_open_ms: number;
  last_close: number;
  predicted_bars: KronosPredictedBar[];
  quantiles: KronosQuantilePoint[];
  summary: KronosSummaryMetrics;
  disclaimer: string;
}

export interface KronosAlignment {
  status: KronosAlignmentStatus;
  label: string;
  pa_direction: KronosBias;
  kronos_bias: KronosBias;
  detail: string;
}

export interface KronosStatusSnapshot {
  available: boolean;
  missing_packages: string[];
  install_hint: string;
  configured_device: KronosDevice;
  resolved_device: string;
  device_error: string | null;
  cuda_available: boolean;
  mps_available: boolean;
  loaded: boolean;
  loaded_model_size: KronosModelSize | null;
  loaded_device: string | null;
  loaded_weight_source: string | null;
  model_size: KronosModelSize;
  lookback: number;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  inject_into_analysis: boolean;
  hf_endpoint: string;
  local_model_dir: string;
  effective_weight_source: string;
}

export interface KronosPreloadRequest {
  model_size?: KronosModelSize;
  device?: KronosDevice;
  hf_endpoint?: string;
  local_model_dir?: string;
  timeout_s?: number;
}

export interface KronosPreloadResult {
  ok: boolean;
  model_size: KronosModelSize;
  resolved_device: string;
  weight_source: string;
  already_loaded: boolean;
  load_time_ms: number;
  message: string;
}

export interface KronosUnloadResult {
  ok: boolean;
  unloaded: boolean;
  previous_model_size: KronosModelSize | null;
  previous_device: string | null;
  message: string;
}

export interface KronosForecastRequest {
  source: WebSourceKind;
  symbol: string;
  exchange?: string;
  timeframe: string;
  pred_len?: number;
  sample_count?: number;
  lookback?: number;
  model_size?: KronosModelSize;
  temperature?: number;
  top_p?: number;
  force_refresh?: boolean;
  k1_ts_open_ms?: number;
}

export interface KronosForecastCreatedResponse {
  job_id: string;
  status: JobStatus;
  cached: boolean;
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  model_size: KronosModelSize;
  lookback: number;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  result: KronosForecastResult | null;
}

export interface KronosForecastJobResponse {
  job_id: string;
  status: JobStatus;
  current_stage: KronosForecastStage;
  cached: boolean;
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  model_size: KronosModelSize;
  lookback: number;
  lookback_used: number | null;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  created_at_ms: number;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  last_event_id: number;
  result: KronosForecastResult | null;
  error: Record<string, unknown> | null;
}

export interface KronosForecastCancelResponse {
  job_id: string;
  cancelled: boolean;
  status: JobStatus;
}

export function getKronosStatus(signal?: AbortSignal): Promise<KronosStatusSnapshot> {
  return apiRequest<KronosStatusSnapshot>('/api/kronos/status', { method: 'GET', signal });
}

export function preloadKronosModel(
  payload?: KronosPreloadRequest,
): Promise<KronosPreloadResult> {
  return apiRequest<KronosPreloadResult>('/api/kronos/preload', {
    method: 'POST',
    body: JSON.stringify(payload ?? {}),
  });
}

export function unloadKronosModel(): Promise<KronosUnloadResult> {
  return apiRequest<KronosUnloadResult>('/api/kronos/unload', {
    method: 'POST',
  });
}

export function startKronosForecast(
  payload: KronosForecastRequest,
  signal?: AbortSignal,
): Promise<KronosForecastCreatedResponse> {
  return apiRequest<KronosForecastCreatedResponse>('/api/kronos/forecasts', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  });
}

export function getKronosForecastJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<KronosForecastJobResponse> {
  return apiRequest<KronosForecastJobResponse>(
    `/api/kronos/forecasts/${encodeURIComponent(jobId)}`,
    { method: 'GET', signal },
  );
}

export function cancelKronosForecast(jobId: string): Promise<KronosForecastCancelResponse> {
  return apiRequest<KronosForecastCancelResponse>(
    `/api/kronos/forecasts/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
}

export function streamKronosForecast(
  jobId: string,
  options: SubscribeSSEOptions,
): Promise<void> {
  return subscribeSSE(`/api/kronos/forecasts/${encodeURIComponent(jobId)}/stream`, options);
}
