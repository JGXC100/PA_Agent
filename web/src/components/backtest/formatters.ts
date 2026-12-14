import type {
  BacktestEngineKind,
  BacktestSignalItem,
  ExitReason,
} from '../../api/backtest';

export const CYCLE_LABELS_ZH: Record<string, string> = {
  spike: '尖峰 (Spike)',
  micro_channel: '微通道 (Micro)',
  tight_channel: '窄通道 (Tight)',
  normal_channel: '常规通道 (Normal)',
  broad_channel: '宽幅通道 (Broad)',
  trending_tr: '趋势区间 (TTR)',
  trading_range: '震荡区间 (TR)',
  extreme_tr: '极端震荡 (Barbwire)',
  unknown: '未知周期',
};

export const EXIT_REASON_LABELS_ZH: Record<ExitReason, string> = {
  tp2: 'TP2 全盈',
  tp1: 'TP1 止盈',
  breakeven: '保本离场',
  stop_loss: '止损出局',
  max_hold: '持仓到期',
  end_of_data: '期末平仓',
};

export const ENGINE_LABELS_ZH: Record<BacktestEngineKind, string> = {
  prefilter: '规则初筛 (0 Token)',
  fast: '单阶段快扫 AI',
  deep: '两阶段精析 AI',
};

export function cycleLabelZh(cycle: string): string {
  return CYCLE_LABELS_ZH[cycle] ?? cycle;
}

export function exitReasonLabelZh(reason: ExitReason | null | undefined): string {
  if (!reason) return '—';
  return EXIT_REASON_LABELS_ZH[reason] ?? reason;
}

export function formatTimestamp(tsSecOrMs: number | null | undefined, timeframe = '1d'): string {
  if (tsSecOrMs === null || tsSecOrMs === undefined || !Number.isFinite(tsSecOrMs)) {
    return '—';
  }
  const ms = tsSecOrMs > 1e12 ? tsSecOrMs : tsSecOrMs * 1000;
  const dt = new Date(ms);
  const yyyy = dt.getFullYear();
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  if (timeframe === '1d' || timeframe === '1w' || timeframe === '1M') {
    return `${yyyy}-${mm}-${dd}`;
  }
  const hh = String(dt.getHours()).padStart(2, '0');
  const min = String(dt.getMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hh}:${min}`;
}

export function formatShortDateTime(ms: number): string {
  const dt = new Date(ms);
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  const hh = String(dt.getHours()).padStart(2, '0');
  const min = String(dt.getMinutes()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${min}`;
}

export function formatPrice(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  if (abs >= 1000) return val.toFixed(2);
  if (abs >= 10) return val.toFixed(2);
  if (abs >= 1) return val.toFixed(3);
  return val.toFixed(4);
}

export function formatSignedMoney(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const sign = val > 0 ? '+' : '';
  return `${sign}¥${val.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function formatMoney(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `¥${val.toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function formatSignedR(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(2)}R`;
}

export function formatSignedPercent(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}%`;
}

export type SignalFilterMode = 'all' | 'high_score_deep' | 'long_only' | 'short_only' | 'filled_only';

export function isHighScoreSignal(sig: BacktestSignalItem): boolean {
  if (sig.engine === 'deep') {
    return sig.trade_confidence === null || sig.trade_confidence >= 70;
  }
  return sig.trade_confidence !== null && sig.trade_confidence >= 75;
}

export function matchesSignalFilter(
  sig: BacktestSignalItem,
  filter: SignalFilterMode,
): boolean {
  switch (filter) {
    case 'all':
      return true;
    case 'high_score_deep':
      return isHighScoreSignal(sig);
    case 'long_only':
      return sig.order_direction === '做多';
    case 'short_only':
      return sig.order_direction === '做空';
    case 'filled_only':
      return sig.filled;
  }
}
