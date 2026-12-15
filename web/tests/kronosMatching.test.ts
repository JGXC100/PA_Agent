import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import type { KronosForecastResult } from '../src/api/kronos.ts';
import {
  kronosForecastMatchesChart,
  kronosForecastMatchesK1,
  resolveWorkbenchExchange,
} from '../src/components/kronos/kronosMatching.ts';

function makeForecast(overrides: Partial<KronosForecastResult> = {}): KronosForecastResult {
  return {
    source: 'tradingview',
    symbol: 'BTCUSDT',
    exchange: 'BINANCE',
    timeframe: '1h',
    model_size: 'small',
    device: 'cpu',
    lookback_requested: 400,
    lookback_used: 400,
    pred_len: 20,
    sample_count: 10,
    temperature: 1.0,
    top_p: 0.9,
    latency_ms: 42,
    generated_at_ms: 1_760_000_000_000,
    k1_ts_open_ms: 1_760_000_000_000,
    last_close: 100_000,
    predicted_bars: [],
    quantiles: [],
    summary: {
      bullish_probability_pct: 65,
      expected_return_pct: 2.1,
      mean_return_pct: 2.0,
      p10_return_pct: -1.5,
      p90_return_pct: 5.2,
      predicted_high_p90: 105_200,
      predicted_low_p10: 98_500,
      next_bar_bullish_pct: 60,
      next_bar_bearish_pct: 30,
      next_bar_neutral_pct: 10,
      dispersion_pct: 6.7,
      bias: 'bullish',
    },
    disclaimer: 'Kronos 统计预测仅供参考, 不构成投资建议',
    ...overrides,
  };
}

describe('resolveWorkbenchExchange', () => {
  it('uses resolved klineData exchange when TradingView symbol was entered under Auto exchange', () => {
    assert.equal(resolveWorkbenchExchange('tradingview', '', 'binance'), 'BINANCE');
    assert.equal(resolveWorkbenchExchange('tradingview', '', 'OANDA'), 'OANDA');
  });

  it('falls back to exchange selector state before klineData loads', () => {
    assert.equal(resolveWorkbenchExchange('tradingview', 'nasdaq', undefined), 'NASDAQ');
    assert.equal(resolveWorkbenchExchange('tradingview', '', ''), '');
  });

  it('always returns empty string for non-TradingView sources', () => {
    assert.equal(resolveWorkbenchExchange('ashare', 'SSE', 'SSE'), '');
  });
});

describe('kronosForecastMatchesK1 & kronosForecastMatchesChart', () => {
  it('matches when source, symbol, resolved exchange, timeframe, and K1 timestamp align', () => {
    const fc = makeForecast({ k1_ts_open_ms: 1_760_000_000_500 });
    const k1Sec = Math.floor(1_760_000_000_500 / 1000);

    assert.equal(kronosForecastMatchesK1(fc, k1Sec), true);
    assert.equal(
      kronosForecastMatchesChart(fc, {
        source: 'tradingview',
        symbol: 'btcusdt',
        exchange: 'BINANCE',
        timeframe: '1h',
        latestBarTime: k1Sec,
      }),
      true,
    );
  });

  it('rejects stale forecast after chart refreshes onto a newer K1 bar', () => {
    const fc = makeForecast({ k1_ts_open_ms: 1_760_000_000_000 });
    const oldK1Sec = 1_760_000_000;
    const newerK1Sec = oldK1Sec + 3600;

    assert.equal(kronosForecastMatchesK1(fc, newerK1Sec), false);
    assert.equal(
      kronosForecastMatchesChart(fc, {
        source: 'tradingview',
        symbol: 'BTCUSDT',
        exchange: 'BINANCE',
        timeframe: '1h',
        latestBarTime: newerK1Sec,
      }),
      false,
    );
  });

  it('rejects forecast with K1 timestamp when chart has no latest closed bar yet', () => {
    const fc = makeForecast({ k1_ts_open_ms: 1_760_000_000_000 });
    assert.equal(kronosForecastMatchesK1(fc, null), false);
    assert.equal(
      kronosForecastMatchesChart(fc, {
        source: 'tradingview',
        symbol: 'BTCUSDT',
        exchange: 'BINANCE',
        timeframe: '1h',
        latestBarTime: null,
      }),
      false,
    );
  });

  it('rejects mismatched exchange when forecast exchange differs from active resolved exchange', () => {
    const fc = makeForecast({ exchange: '', k1_ts_open_ms: 1_760_000_000_000 });
    assert.equal(
      kronosForecastMatchesChart(fc, {
        source: 'tradingview',
        symbol: 'BTCUSDT',
        exchange: 'BINANCE',
        timeframe: '1h',
        latestBarTime: 1_760_000_000,
      }),
      false,
    );
  });
});
