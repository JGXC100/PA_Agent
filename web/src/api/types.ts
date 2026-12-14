export type AuthMode = 'local_open' | 'password' | 'lan_unauthenticated';
export type DecisionStance =
  | 'conservative'
  | 'balanced'
  | 'aggressive'
  | 'extreme_aggressive';
export type JobStatus = 'queued' | 'running' | 'completed' | 'cancelled' | 'failed';
export type NotifyChannel = 'feishu' | 'pushplus';
export type PricingPreset =
  | 'deepseek_flash_offpeak'
  | 'deepseek_flash_std'
  | 'deepseek_pro_offpeak'
  | 'deepseek_pro_std';
export type WebSourceKind =
  | 'ashare'
  | 'tradingview'
  | 'akshare'
  | 'tushare'
  | 'eastmoney_futures'
  | 'yfinance';
export type LimitLabel = '' | '涨停' | '一字涨停' | '跌停' | '一字跌停';

export interface ErrorDetail {
  code: string;
  message: string;
  detail: unknown;
}

export interface ErrorEnvelope {
  error: ErrorDetail;
}

export interface HealthResponse {
  status: 'ok';
  version: string;
  auth_mode: AuthMode;
  qt_loaded: boolean;
}

export interface AuthStatusResponse {
  auth_required: boolean;
  authenticated: boolean;
  auth_mode: AuthMode;
}

export interface LoginResponse {
  authenticated: boolean;
}

export interface MarketSourceInfo {
  id: WebSourceKind;
  label: string;
  default_symbol: string;
  timeframes: string[];
  enabled_v1: boolean;
  supports_exchange: boolean;
  exchanges: string[];
  description: string;
}

export interface MarketSourcesResponse {
  sources: MarketSourceInfo[];
}

export interface MarketSymbolItem {
  symbol: string;
  name: string;
  exchange: string;
  source: WebSourceKind;
}

export interface MarketSymbolsResponse {
  source: WebSourceKind;
  query: string;
  items: MarketSymbolItem[];
}

export interface MarketKlineBar {
  seq: number;
  time: number; // Unix seconds (ascending)
  ts_open_ms: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  amount: number;
  pct_chg: number | null;
  ema20: number | null;
  atr14: number | null;
  limit_label: LimitLabel;
}

export interface MarketProgramFeatures {
  barbwire_score?: number;
  barbwire_candidate?: boolean;
  overlap_mean_10?: number | null;
  price_position?: number | null;
  zone?: string;
  swing_structure?: string;
  breakout_quality?: string;
  breakout_attempt_type?: string | null;
  mm_as_tp_ok?: boolean;
  spike_aftermath_hint?: string;
  scale_conflict?: boolean;
  [key: string]: unknown;
}

export interface MarketKlinesResponse {
  source: WebSourceKind;
  symbol: string;
  display_name: string;
  exchange: string;
  timeframe: string;
  requested_bars: number;
  bar_count: number;
  snapshot_ts_local_ms: number;
  order: 'asc';
  bars: MarketKlineBar[];
  program_features: MarketProgramFeatures;
}

export interface SSEEventFrame<T = Record<string, unknown>> {
  id: number;
  event: string;
  data: T;
}
