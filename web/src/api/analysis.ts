import { apiRequest, subscribeSSE, type SubscribeSSEOptions } from './client';
import type { KronosAlignment, KronosForecastResult } from './kronos';
import type { DecisionStance, JobStatus, NotifyChannel, WebSourceKind } from './types';

export type { DecisionStance, JobStatus, KronosAlignment, KronosForecastResult, NotifyChannel };

export type AnalysisMode = 'two_stage' | 'fast';

export type AnalysisStageStatus =
  | 'queued'
  | 'preflight'
  | 'stage1_started'
  | 'stage1_retry'
  | 'stage1_done'
  | 'stage2_started'
  | 'stage2_retry'
  | 'stage2_done'
  | 'fast_started'
  | 'fast_done'
  | 'completed'
  | 'cancelled'
  | 'failed';

export type OverlayLevelKind = 'entry' | 'stop_loss' | 'tp1' | 'tp2';
export type TraceNodeSource = 'program' | 'ai' | 'ai_override' | 'program_override';
export type TerminalOutcome = 'trade' | 'wait' | 'reject' | 'proceed' | 'unknown';

export interface AnalysisKronosNotice {
  level: 'warning' | 'info';
  code: string;
  message: string;
  install_hint?: string;
  missing_packages?: string[];
}

export interface AnalysisRunRequest {
  source: WebSourceKind;
  symbol: string;
  timeframe: string;
  bars: number;
  exchange?: string;
  mode: AnalysisMode;
  decision_stance?: DecisionStance;
  long_only?: boolean;
  use_incremental?: boolean;
  include_kronos?: boolean;
  kronos_pred_len?: number;
  kronos_sample_count?: number;
}

export interface AnalysisRunCreatedResponse {
  job_id: string;
  status: JobStatus;
  mode: AnalysisMode;
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  bars: number;
  decision_stance: DecisionStance;
  long_only: boolean;
  use_incremental: boolean;
  include_kronos?: boolean;
}

export interface ProjectedPriceLine {
  id: string;
  kind: OverlayLevelKind;
  price: number;
  label: string;
  order_direction: string | null;
  continuity: boolean;
}

export interface ProjectedZone {
  id: string;
  kind: 'support' | 'resistance';
  low: number;
  high: number;
  price: number;
  is_zone: boolean;
  label: string;
}

export interface ProjectedBarSeqMarker {
  seq: number;
  time: number;
  label: string;
}

export interface ProjectedChartOverlays {
  price_lines: ProjectedPriceLine[];
  zones: ProjectedZone[];
  bar_seq_markers: ProjectedBarSeqMarker[];
}

export interface ProjectedDecisionView {
  mode: AnalysisMode;
  has_decision: boolean;
  actionable: boolean;
  order_type: string;
  order_direction: string | null;
  order_badge_text: string;
  decision_stance: DecisionStance;
  decision_stance_label: string;
  market_cycle: string;
  market_cycle_label: string;
  direction: string;
  trend_label: string;
  market_phase: string;
  market_phase_label: string;
  next_cycle_label: string;
  summary_metrics: Record<string, string>;
  diagnosis_confidence: number | null;
  diagnosis_confidence_reasoning: string;
  trade_confidence: number | null;
  trade_confidence_reasoning: string;
  entry_price: number | null;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  take_profit_price_2: number | null;
  risk: number | null;
  reward: number | null;
  risk_reward_ratio: number | null;
  risk_reward_text: string | null;
  tp2_risk_reward_ratio: number | null;
  trader_equation_passed: boolean | null;
  estimated_win_rate: number | null;
  estimated_win_rate_text: string | null;
  estimated_win_rate_reasoning: string;
  reasoning: string;
  key_factors: string[];
  watch_points: string[];
  invalidation_condition: string | null;
  risk_assessment: string;
  next_cycle_prediction: Record<string, unknown> | null;
  next_bar_prediction: Record<string, unknown> | null;
  chart_overlay_active: boolean;
  confidence_suppressed: boolean;
  long_only_suppressed: boolean;
  long_only_note: string | null;
  gate_result: string | null;
  gate_shortcircuited: boolean;
  decision_adjustments: Record<string, unknown>[];
  setup_type: string | null;
  fast_action: 'deep_dive' | 'watch' | 'skip' | null;
  fast_action_label: string | null;
  fast_score: number | null;
}

export interface ProjectedTraceNode {
  step: number;
  phase: 'gate' | 'decision';
  node_id: string;
  section_num: number;
  section_label: string;
  section_title: string;
  question: string;
  answer: string;
  answer_display: string;
  branch: string | null;
  bar_range: string;
  reason: string;
  skipped: boolean;
  source: TraceNodeSource;
  program_adjudicated: boolean;
  is_program_override: boolean;
  overridden_by_ai: boolean;
  program_answer: string | null;
  program_branch: string | null;
  override_reason: string | null;
  is_terminal: boolean;
}

export interface ProjectedTraceSection {
  section_num: number;
  section_label: string;
  title: string;
  phase: 'gate' | 'decision';
  node_count: number;
  program_count: number;
  override_count: number;
  has_terminal: boolean;
  nodes: ProjectedTraceNode[];
}

export interface ProjectedTerminal {
  node_id: string;
  outcome: TerminalOutcome;
  outcome_label: string;
  label: string;
}

export interface ProjectedTrace {
  gate_result: string | null;
  gate_shortcircuited: boolean;
  total_nodes: number;
  program_count: number;
  override_count: number;
  terminal: ProjectedTerminal | null;
  decision_adjustments: Record<string, unknown>[];
  nodes: ProjectedTraceNode[];
  sections: ProjectedTraceSection[];
}

export interface ProjectedUsage {
  prompt_tokens: number;
  cached_prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cache_hit_rate_pct: number;
  stage1_cache_hit_pct: number | null;
  stage2_cache_hit_pct: number | null;
  context_used?: number | null;
  context_window?: number | null;
  cost_cny: number | null;
}

export interface ProjectedPromptFiles {
  stage1_files: string[];
  stage2_files: string[];
  strategy_files_used: string[];
  experience_count: number;
}

export interface ProjectedStreamStage {
  stage: 'stage1' | 'stage2';
  title: string;
  reasoning: string;
  content_json: string;
}

export interface ProjectedException {
  title: string;
  headline: string;
  detail: string;
  status_message: string | null;
  is_truncation_hint: boolean;
  truncation_key: string | null;
  debug_bundle: string;
}

export interface ProjectedAnalysisResult {
  mode: AnalysisMode;
  record_id: string | null;
  symbol: string;
  timeframe: string;
  bar_count: number;
  timestamp_local_iso: string;
  timestamp_local_ms: number;
  decision_stance: DecisionStance;
  long_only: boolean;
  decision: ProjectedDecisionView | null;
  chart_overlays: ProjectedChartOverlays;
  trace: ProjectedTrace;
  usage: ProjectedUsage;
  prompt_files: ProjectedPromptFiles;
  stream_stages: ProjectedStreamStage[];
  exception: ProjectedException | null;
  kronos_forecast?: KronosForecastResult | null;
  kronos_alignment?: KronosAlignment | null;
}

export interface AnalysisRunStatusResponse {
  job_id: string;
  status: JobStatus;
  mode: AnalysisMode;
  source: WebSourceKind;
  symbol: string;
  display_name: string;
  exchange: string;
  timeframe: string;
  bars: number;
  decision_stance: DecisionStance;
  long_only: boolean;
  use_incremental: boolean;
  include_kronos?: boolean;
  kronos_cached?: boolean;
  kronos_notice?: AnalysisKronosNotice | null;
  kronos_forecast?: KronosForecastResult | null;
  kronos_alignment?: KronosAlignment | null;
  current_stage: AnalysisStageStatus;
  created_at_ms: number;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  last_event_id: number;
  record_id: string | null;
  stage1_files: string[];
  stage2_files: string[];
  usage: ProjectedUsage | null;
  result: ProjectedAnalysisResult | null;
  error: Record<string, unknown> | null;
}

export interface AnalysisCancelResponse {
  job_id: string;
  cancelled: boolean;
  status: JobStatus;
}

export interface AnalysisNotifyRequest {
  channels?: NotifyChannel[];
  save_trade_record?: boolean;
}

export interface ChannelPushResult {
  attempted: boolean;
  sent: boolean;
  detail: string;
}

export interface AnalysisNotifyResponse {
  job_id: string;
  record_id: string | null;
  pushed: boolean;
  channels: Partial<Record<NotifyChannel, ChannelPushResult>>;
  message: string;
}

export function startAnalysisRun(
  payload: AnalysisRunRequest,
  signal?: AbortSignal,
): Promise<AnalysisRunCreatedResponse> {
  return apiRequest<AnalysisRunCreatedResponse>('/api/analysis/runs', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  });
}

export function getAnalysisRun(
  jobId: string,
  signal?: AbortSignal,
): Promise<AnalysisRunStatusResponse> {
  return apiRequest<AnalysisRunStatusResponse>(
    `/api/analysis/runs/${encodeURIComponent(jobId)}`,
    { method: 'GET', signal },
  );
}

export function cancelAnalysisRun(jobId: string): Promise<AnalysisCancelResponse> {
  return apiRequest<AnalysisCancelResponse>(
    `/api/analysis/runs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
  );
}

export function notifyAnalysisRun(
  jobId: string,
  payload?: AnalysisNotifyRequest,
): Promise<AnalysisNotifyResponse> {
  return apiRequest<AnalysisNotifyResponse>(
    `/api/analysis/runs/${encodeURIComponent(jobId)}/notify`,
    {
      method: 'POST',
      body: payload ? JSON.stringify(payload) : undefined,
    },
  );
}

export function streamAnalysisRun(
  jobId: string,
  options: SubscribeSSEOptions,
): Promise<void> {
  return subscribeSSE(`/api/analysis/runs/${encodeURIComponent(jobId)}/stream`, options);
}
