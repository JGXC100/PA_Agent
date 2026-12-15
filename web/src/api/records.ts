import type { ProjectedAnalysisResult } from './analysis';
import { apiRequest, subscribeSSE, type SubscribeSSEOptions } from './client';
import type { KronosAlignment, KronosForecastResult } from './kronos';
import type {
  DecisionStance,
  JobStatus,
  MarketKlineBar,
  MarketProgramFeatures,
  WebSourceKind,
} from './types';

export type { DecisionStance, JobStatus };

export interface FollowupTurnItem {
  turn: number;
  ts_ms: number;
  user: string;
  ai_content: string;
  ai_reasoning: string | null;
  usage: {
    prompt_tokens?: number;
    cached_prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    cache_hit_rate_pct?: number;
    [key: string]: unknown;
  };
  cancelled: boolean;
}

export interface RecordListItem {
  record_id: string;
  symbol: string;
  timeframe: string;
  timestamp_ms: number;
  cycle_position: string;
  cycle_label: string;
  direction: string;
  trend_label: string;
  order_type: string;
  order_direction: string | null;
  trade_confidence: number | null;
  is_actionable: boolean;
  is_partial: boolean;
  followup_count: number;
  has_followups: boolean;
  suggested_source: WebSourceKind;
  file_mtime: number;
}

export interface RecordListResponse {
  total: number;
  limit: number;
  offset: number;
  available_timeframes: string[];
  items: RecordListItem[];
}

export interface RecordDetailResponse {
  record_id: string;
  symbol: string;
  timeframe: string;
  timestamp_local_iso: string;
  timestamp_ms: number;
  bar_count: number;
  decision_stance: DecisionStance;
  suggested_source: WebSourceKind;
  is_partial: boolean;
  partial_reason: string | null;
  htf_text: string;
  bars: MarketKlineBar[];
  program_features: MarketProgramFeatures;
  analysis: ProjectedAnalysisResult;
  kronos_forecast?: KronosForecastResult | null;
  kronos_alignment?: KronosAlignment | null;
  followups: FollowupTurnItem[];
}

export interface RecordDeleteResponse {
  record_id: string;
  deleted: boolean;
  removed_followup_file: boolean;
}

export interface FollowupCreatedResponse {
  job_id: string;
  record_id: string;
  status: JobStatus;
}

export interface FollowupCancelResponse {
  job_id: string;
  record_id: string;
  cancelled: boolean;
  status: JobStatus;
}

export interface ListRecordsParams {
  symbol?: string;
  tf?: string;
  order_only?: boolean;
  limit?: number;
  offset?: number;
}

export function listRecords(
  params: ListRecordsParams = {},
  signal?: AbortSignal,
): Promise<RecordListResponse> {
  const qs = new URLSearchParams();
  if (params.symbol && params.symbol.trim()) {
    qs.set('symbol', params.symbol.trim());
  }
  if (params.tf && params.tf.trim()) {
    qs.set('tf', params.tf.trim());
  }
  if (params.order_only) {
    qs.set('order_only', 'true');
  }
  if (params.limit !== undefined) {
    qs.set('limit', String(params.limit));
  }
  if (params.offset !== undefined) {
    qs.set('offset', String(params.offset));
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiRequest<RecordListResponse>(`/api/records${suffix}`, { method: 'GET', signal });
}

export function getRecordDetail(
  recordId: string,
  signal?: AbortSignal,
): Promise<RecordDetailResponse> {
  return apiRequest<RecordDetailResponse>(
    `/api/records/${encodeURIComponent(recordId)}`,
    { method: 'GET', signal },
  );
}

export function deleteRecord(
  recordId: string,
  signal?: AbortSignal,
): Promise<RecordDeleteResponse> {
  return apiRequest<RecordDeleteResponse>(
    `/api/records/${encodeURIComponent(recordId)}`,
    { method: 'DELETE', signal },
  );
}

export function startRecordFollowup(
  recordId: string,
  message: string,
  signal?: AbortSignal,
): Promise<FollowupCreatedResponse> {
  return apiRequest<FollowupCreatedResponse>(
    `/api/records/${encodeURIComponent(recordId)}/followup`,
    {
      method: 'POST',
      body: JSON.stringify({ message }),
      signal,
    },
  );
}

export function cancelRecordFollowup(
  recordId: string,
  jobId: string,
): Promise<FollowupCancelResponse> {
  return apiRequest<FollowupCancelResponse>(
    `/api/records/${encodeURIComponent(recordId)}/followup/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
}

export function streamRecordFollowup(
  recordId: string,
  jobId: string,
  options: SubscribeSSEOptions,
): Promise<void> {
  return subscribeSSE(
    `/api/records/${encodeURIComponent(recordId)}/followup/${encodeURIComponent(jobId)}/stream`,
    options,
  );
}
