import { apiRequest, subscribeSSE, type SubscribeSSEOptions } from './client';
import type { MarketKlineBar, WebSourceKind } from './types';

export type BacktestEngineKind = 'prefilter' | 'fast' | 'deep';
export type MarketRule = 'ashare' | 'general';
export type DecisionStance = 'conservative' | 'balanced' | 'aggressive' | 'extreme_aggressive';
export type PricingPreset =
  | 'deepseek_flash_offpeak'
  | 'deepseek_flash_std'
  | 'deepseek_pro_offpeak'
  | 'deepseek_pro_std';
export type OrderKind = '限价单' | '突破单' | '市价单' | '不下单';
export type OrderSide = '做多' | '做空';
export type ExitReason = 'stop_loss' | 'tp1' | 'tp2' | 'breakeven' | 'max_hold' | 'end_of_data';
export type SignalStatus = 'filled' | 'expired' | 'unfilled';
export type BacktestJobStatus = 'queued' | 'running' | 'completed' | 'cancelled' | 'failed';
export type BacktestExportFormat = 'csv' | 'md' | 'json';

export interface BacktestJobCreateRequest {
  source: WebSourceKind;
  symbol: string;
  timeframe: string;
  exchange?: string;
  engine: BacktestEngineKind;
  bars: number;
  window_bars: number;
  warmup_bars?: number;
  step_bars: number;
  market_rule: MarketRule;
  long_only: boolean;
  decision_stance?: DecisionStance;
  order_expiry_bars: number;
  max_hold_bars: number;
  initial_equity: number;
  risk_per_trade_pct: number;
  max_budget_cny: number | null;
  pricing_preset?: PricingPreset;
  use_cache: boolean;
  prefilter_min_score?: number;
  allow_overlapping_positions?: boolean;
}

export interface BacktestJobCreateResponse {
  job_id: string;
  status: BacktestJobStatus;
}

export interface BacktestJobCancelResponse {
  job_id: string;
  status: BacktestJobStatus;
  cancelled: boolean;
}

export interface BacktestProgressSummary {
  stage: string;
  done: number;
  total: number;
  current_symbol: string;
  current_bar_ts_ms: number | null;
  cost_cny: number;
  actionable_count: number;
  filled_count: number;
  cache_hits: number;
}

export interface BacktestJobListItem {
  job_id: string;
  status: BacktestJobStatus;
  created_at_ms: number;
  updated_at_ms: number;
  params: Record<string, unknown>;
  summary: Record<string, unknown>;
  progress: BacktestProgressSummary | null;
}

export interface BacktestJobListResponse {
  items: BacktestJobListItem[];
}

export interface BacktestReportSummary {
  symbol: string;
  display_name: string;
  source: WebSourceKind;
  exchange: string;
  timeframe: string;
  engine: BacktestEngineKind;
  engine_name: string;
  market_rule: MarketRule;
  long_only: boolean;
  step_bars: number;
  window_bars: number;
  start_ts_ms: number;
  end_ts_ms: number;
  total_evaluations: number;
  actionable_intents: number;
  filled_trades: number;
  expired_orders: number;
  win_count: number;
  loss_count: number;
  win_rate: number;
  profit_factor: number | null;
  avg_r: number;
  expectancy_r: number;
  initial_equity: number;
  final_equity: number;
  total_return_pct: number;
  max_drawdown_pct: number;
  total_ai_cost_cny: number;
  budget_stopped: boolean;
}

export interface BacktestSignalItem {
  signal_id: string;
  bar_index: number;
  decision_bar_ts_ms: number;
  decision_time: number;
  order_type: OrderKind;
  order_direction: OrderSide;
  entry_price: number | null;
  stop_loss_price: number | null;
  take_profit_price: number | null;
  take_profit_price_2: number | null;
  cycle_position: string;
  setup_type: string;
  estimated_win_rate: number | null;
  trade_confidence: number | null;
  reasoning: string;
  from_cache: boolean;
  cost_cny: number;
  engine: BacktestEngineKind;
  filled: boolean;
  signal_status: SignalStatus;
  trade_id: string | null;
  entry_bar_ts_ms: number | null;
  entry_time: number | null;
  filled_entry_price: number | null;
  exit_bar_ts_ms: number | null;
  exit_time: number | null;
  exit_price: number | null;
  exit_reason: ExitReason | null;
  net_pnl: number | null;
  r_multiple: number | null;
  return_pct: number | null;
  hold_bars: number | null;
}

export interface BacktestTradeItem {
  trade_id: string;
  symbol: string;
  timeframe: string;
  decision_bar_ts_ms: number;
  decision_time: number;
  entry_bar_ts_ms: number;
  entry_time: number;
  exit_bar_ts_ms: number;
  exit_time: number;
  decision_bar_index: number;
  entry_bar_index: number;
  exit_bar_index: number;
  order_type: OrderKind;
  order_direction: OrderSide;
  planned_entry: number;
  entry_price: number;
  stop_loss_price: number;
  take_profit_price: number;
  take_profit_price_2: number | null;
  exit_price: number;
  shares: number;
  gross_pnl: number;
  fees: number;
  net_pnl: number;
  r_multiple: number;
  return_pct: number;
  exit_reason: ExitReason;
  tp1_hit: boolean;
  hold_bars: number;
  cycle_position: string;
  setup_type: string;
  limit_delayed_bars: number;
  t1_blocked_exit: boolean;
  trade_confidence: number | null;
  estimated_win_rate: number | null;
  reasoning: string;
}

export interface BacktestEquityPoint {
  ts_ms: number;
  time: number;
  equity: number;
  drawdown_pct: number;
}

export interface BacktestCycleAttribution {
  cycle_position: string;
  trades: number;
  wins: number;
  win_rate: number;
  avg_r: number;
  total_net_pnl: number;
}

export interface BacktestJobDetailResponse {
  job_id: string;
  status: BacktestJobStatus;
  created_at_ms: number;
  updated_at_ms: number;
  params: Record<string, unknown>;
  progress: BacktestProgressSummary | null;
  error: { code?: string; message?: string } | null;
  report: BacktestReportSummary | null;
  bars: MarketKlineBar[];
  signals: BacktestSignalItem[];
  trades: BacktestTradeItem[];
  equity_curve: BacktestEquityPoint[];
  by_cycle: BacktestCycleAttribution[];
}

export const backtestApi = {
  createJob: (payload: BacktestJobCreateRequest, signal?: AbortSignal) =>
    apiRequest<BacktestJobCreateResponse>('/api/backtest/jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  listJobs: (limit = 30, offset = 0, signal?: AbortSignal) => {
    const qs = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    return apiRequest<BacktestJobListResponse>(`/api/backtest/jobs?${qs.toString()}`, {
      method: 'GET',
      signal,
    });
  },

  getJob: (jobId: string, signal?: AbortSignal) =>
    apiRequest<BacktestJobDetailResponse>(
      `/api/backtest/jobs/${encodeURIComponent(jobId)}`,
      { method: 'GET', signal },
    ),

  cancelJob: (jobId: string) =>
    apiRequest<BacktestJobCancelResponse>(
      `/api/backtest/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' },
    ),

  streamJob: (jobId: string, options: SubscribeSSEOptions) =>
    subscribeSSE(`/api/backtest/jobs/${encodeURIComponent(jobId)}/stream`, options),

  getExportUrl: (jobId: string, format: BacktestExportFormat): string =>
    `/api/backtest/jobs/${encodeURIComponent(jobId)}/export?format=${encodeURIComponent(format)}`,
};
