import { apiRequest, subscribeSSE, type SubscribeSSEOptions } from './client';
import type { WebSourceKind } from './types';

export type ScanTargetType = 'symbol' | 'symbols' | 'ashare_universe';
export type ScanMode = 'prefilter' | 'fast' | 'deep' | 'funnel';
export type FastAction = 'deep_dive' | 'watch' | 'skip';
export type PricingPreset =
  | 'deepseek_flash_offpeak'
  | 'deepseek_flash_std'
  | 'deepseek_pro_offpeak'
  | 'deepseek_pro_std';
export type DecisionStance =
  | 'conservative'
  | 'balanced'
  | 'aggressive'
  | 'extreme_aggressive';
export type JobStatus = 'queued' | 'running' | 'completed' | 'cancelled' | 'failed';
export type ScannerSortField =
  | 'rank'
  | 'score'
  | 'fast_score'
  | 'deep_confidence'
  | 'prefilter_score'
  | 'stage'
  | 'symbol';
export type SortDirection = 'asc' | 'desc';
export type ScannerExportFormat = 'csv' | 'md' | 'json';

export interface PrefilterResult {
  symbol: string;
  timeframe: string;
  passed: boolean;
  score: number;
  direction: string;
  always_in: string;
  zone: string;
  swing_structure: string;
  bar_count: number;
  last_bar_ts_ms: number;
  last_close: number;
  avg_amount_5d: number;
  reasons: string[];
  reject_reason: string;
  name: string;
}

export interface FastScanResult {
  symbol: string;
  timeframe: string;
  last_bar_ts_ms: number;
  cycle_position: string;
  direction: string;
  action: FastAction;
  score: number;
  setup_type: string;
  order_direction: string | null;
  entry_hint: number | null;
  stop_hint: number | null;
  tp1_hint: number | null;
  summary: string;
  key_signals: string[];
  prompt_tokens: number;
  cached_prompt_tokens: number;
  completion_tokens: number;
  cost_cny: number;
  from_cache: boolean;
  error: string;
}

export interface DeepScanResult {
  symbol: string;
  timeframe: string;
  last_bar_ts_ms: number;
  cycle_position: string;
  direction: string;
  order_type: string;
  order_direction: string | null;
  entry_price: number | null;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  take_profit_price_2: number | null;
  estimated_win_rate: number | null;
  trade_confidence: number | null;
  reasoning: string;
  record_id: string;
  prompt_tokens: number;
  cached_prompt_tokens: number;
  completion_tokens: number;
  cost_cny: number;
  from_cache: boolean;
  error: string;
}

export interface ScannerFunnelItem {
  symbol: string;
  timeframe: string;
  name: string;
  prefilter: PrefilterResult | null;
  fast: FastScanResult | null;
  deep: DeepScanResult | null;
  fetch_error: string;
  stage: 'deep' | 'fast' | 'prefilter' | 'fetch_error';
  effective_score: number;
  effective_direction: string;
  effective_action: string;
  effective_order_type: string;
}

export interface ScannerJobSummary {
  mode: ScanMode;
  source: WebSourceKind;
  timeframe: string;
  total_symbols: number;
  fetched_count: number;
  fetch_error_count?: number;
  prefilter_passed: number;
  fast_scanned: number;
  fast_from_cache: number;
  deep_analyzed: number;
  deep_from_cache: number;
  deep_actionable_orders: number;
  budget_stopped: boolean;
  total_prompt_tokens: number;
  total_cached_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  total_cost_cny: number;
  checkpoint_path?: string;
  can_resume?: boolean;
  interrupted?: boolean;
  error?: string;
}

export interface ScannerLiveProgress {
  stage: string;
  done: number;
  total: number;
  current_symbol: string;
  cost_cny: number;
  actionable_count: number;
  total_tokens: number;
  prompt_tokens?: number;
  cached_prompt_tokens?: number;
  completion_tokens?: number;
  total_symbols?: number;
  fetched_count?: number;
  fetch_error_count?: number;
  prefilter_passed?: number;
  fast_scanned?: number;
  fast_from_cache?: number;
  deep_analyzed?: number;
  deep_from_cache?: number;
}

export interface ScannerJobParams {
  target_type?: ScanTargetType;
  symbols?: string[];
  source?: WebSourceKind;
  timeframe?: string;
  mode?: ScanMode;
  bars_limit?: number;
  fast_bars?: number;
  decision_stance?: DecisionStance;
  long_only?: boolean;
  exclude_st?: boolean;
  skip_prefilter?: boolean | null;
  min_avg_amount_5d?: number;
  top_fast?: number | null;
  top_deep?: number;
  min_deep_score?: number;
  concurrency?: number;
  max_budget_cny?: number | null;
  pricing_preset?: PricingPreset;
  save_records?: boolean;
  limit?: number | null;
  resume_job_id?: string | null;
  checkpoint_path?: string;
}

export interface ScannerJobHeader {
  job_id: string;
  kind: string;
  status: JobStatus;
  created_at_ms: number;
  updated_at_ms: number;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  params: ScannerJobParams;
  summary: ScannerJobSummary;
  progress: ScannerLiveProgress | null;
  error: { code?: string; message?: string } | null;
}

export interface ScannerJobListResponse {
  total: number;
  limit: number;
  offset: number;
  jobs: ScannerJobHeader[];
}

export interface ScannerJobDetailResponse extends ScannerJobHeader {
  total_items: number;
  filtered_items: number;
  limit: number;
  offset: number;
  items: ScannerFunnelItem[];
}

export interface ScannerJobCreateRequest {
  target_type?: ScanTargetType;
  symbols?: string[];
  source?: WebSourceKind;
  timeframe?: string;
  mode?: ScanMode;
  bars_limit?: number;
  fast_bars?: number;
  decision_stance?: DecisionStance;
  long_only?: boolean;
  exclude_st?: boolean;
  skip_prefilter?: boolean | null;
  min_avg_amount_5d?: number;
  top_fast?: number | null;
  top_deep?: number;
  min_deep_score?: number;
  concurrency?: number;
  max_budget_cny?: number | null;
  pricing_preset?: PricingPreset;
  save_records?: boolean;
  limit?: number | null;
  resume_job_id?: string | null;
}

export interface ScannerJobCreateResponse {
  job_id: string;
  status: JobStatus;
  created_at_ms: number;
  checkpoint_path: string;
}

export interface ScannerCancelResponse {
  job_id: string;
  status: JobStatus;
  cancel_requested: boolean;
}

export interface ScannerResultQuery {
  action?: string;
  direction?: string;
  order_type?: string;
  min_score?: number | null;
  q?: string;
  sort_by?: ScannerSortField;
  sort_dir?: SortDirection;
  limit?: number;
  offset?: number;
}

export function createScannerJob(
  payload: ScannerJobCreateRequest,
  signal?: AbortSignal,
): Promise<ScannerJobCreateResponse> {
  return apiRequest<ScannerJobCreateResponse>('/api/scanner/jobs', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  });
}

export function listScannerJobs(
  params: { limit?: number; offset?: number } = {},
  signal?: AbortSignal,
): Promise<ScannerJobListResponse> {
  const qs = new URLSearchParams();
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  if (params.offset !== undefined) qs.set('offset', String(params.offset));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiRequest<ScannerJobListResponse>(`/api/scanner/jobs${suffix}`, {
    method: 'GET',
    signal,
  });
}

export function getScannerJob(
  jobId: string,
  query: ScannerResultQuery = {},
  signal?: AbortSignal,
): Promise<ScannerJobDetailResponse> {
  const qs = new URLSearchParams();
  if (query.action && query.action !== 'all') qs.set('action', query.action);
  if (query.direction && query.direction !== 'all') qs.set('direction', query.direction);
  if (query.order_type && query.order_type !== 'all') qs.set('order_type', query.order_type);
  if (query.min_score !== null && query.min_score !== undefined) {
    qs.set('min_score', String(query.min_score));
  }
  if (query.q && query.q.trim()) qs.set('q', query.q.trim());
  if (query.sort_by) qs.set('sort_by', query.sort_by);
  if (query.sort_dir) qs.set('sort_dir', query.sort_dir);
  if (query.limit !== undefined) qs.set('limit', String(query.limit));
  if (query.offset !== undefined) qs.set('offset', String(query.offset));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiRequest<ScannerJobDetailResponse>(
    `/api/scanner/jobs/${encodeURIComponent(jobId)}${suffix}`,
    {
      method: 'GET',
      signal,
    },
  );
}

export function cancelScannerJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<ScannerCancelResponse> {
  return apiRequest<ScannerCancelResponse>(
    `/api/scanner/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: 'POST',
      signal,
    },
  );
}

export function subscribeScannerStream(
  jobId: string,
  options: SubscribeSSEOptions,
): Promise<void> {
  return subscribeSSE(`/api/scanner/jobs/${encodeURIComponent(jobId)}/stream`, options);
}

export function getScannerExportUrl(jobId: string, format: ScannerExportFormat): string {
  return `/api/scanner/jobs/${encodeURIComponent(jobId)}/export?format=${encodeURIComponent(format)}`;
}
