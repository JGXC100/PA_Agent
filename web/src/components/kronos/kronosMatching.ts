import type { KronosForecastResult } from '../../api/kronos';
import type { WebSourceKind } from '../../api/types';

export interface KronosChartMatchTarget {
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  latestBarTime: number | null;
}

export function clampKronosPredLen(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 20;
  return Math.max(1, Math.min(120, Math.round(raw)));
}

export function clampKronosSampleCount(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 10;
  return Math.max(1, Math.min(30, Math.round(raw)));
}

/**
 * Resolve the effective exchange submitted to TradingView endpoints.
 * Prefers the backend-normalized exchange from loaded klineData so inputs like
 * ``BINANCE:BTCUSDT`` under Auto exchange stay aligned across Kronos cache,
 * AI preflight submission, and chart overlay matching.
 */
export function resolveWorkbenchExchange(
  source: WebSourceKind,
  exchangeState: string,
  klineExchange?: string | null,
): string {
  if (source !== 'tradingview') return '';
  return (klineExchange ?? exchangeState).trim().toUpperCase();
}

/**
 * Verify that a Kronos forecast is still anchored to the chart's latest closed bar (K1).
 * Prevents displaying a stale/truncated overlay after the chart refreshes onto a newer K1 bar.
 */
export function kronosForecastMatchesK1(
  forecast: KronosForecastResult | null,
  latestBarTime: number | null,
): boolean {
  if (!forecast) return false;
  if (
    typeof forecast.k1_ts_open_ms === 'number' &&
    Number.isFinite(forecast.k1_ts_open_ms) &&
    forecast.k1_ts_open_ms > 0
  ) {
    if (latestBarTime === null) return false;
    return Math.floor(forecast.k1_ts_open_ms / 1000) === latestBarTime;
  }
  return true;
}

export function kronosForecastMatchesChart(
  forecast: KronosForecastResult | null,
  target: KronosChartMatchTarget,
): boolean {
  if (!forecast) return false;
  if (
    forecast.source !== target.source ||
    forecast.symbol.toUpperCase() !== target.symbol.toUpperCase() ||
    forecast.exchange.toUpperCase() !== target.exchange.toUpperCase() ||
    forecast.timeframe !== target.timeframe
  ) {
    return false;
  }
  return kronosForecastMatchesK1(forecast, target.latestBarTime);
}
