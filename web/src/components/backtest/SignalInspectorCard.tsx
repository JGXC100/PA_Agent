import { Eye, Sparkles, X } from 'lucide-react';

import type { BacktestSignalItem, BacktestTradeItem } from '../../api/backtest';
import { usePreferences } from '../../stores/preferences';
import {
  cycleLabelZh,
  exitReasonLabelZh,
  formatPrice,
  formatSignedMoney,
  formatSignedPercent,
  formatSignedR,
  formatTimestamp,
} from './formatters';

interface SignalInspectorCardProps {
  timeframe: string;
  hoveredSignal: BacktestSignalItem | null;
  hoveredTrade: BacktestTradeItem | null;
  selectedSignal: BacktestSignalItem | null;
  selectedTrade: BacktestTradeItem | null;
  onClearSelection: () => void;
}

export function SignalInspectorCard({
  timeframe,
  hoveredSignal,
  hoveredTrade,
  selectedSignal,
  selectedTrade,
  onClearSelection,
}: SignalInspectorCardProps) {
  const { palette } = usePreferences();

  const isHoverPreview = hoveredSignal !== null || hoveredTrade !== null;
  const signal = hoveredSignal ?? selectedSignal;
  const trade = hoveredTrade ?? selectedTrade;

  if (!signal && !trade) {
    return (
      <div className="flex items-center justify-between rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 px-3 py-2 text-[11px] text-[var(--text-muted)]">
        <span className="flex items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 text-sky-500" />
          将鼠标悬停在图表信号/持仓区间 K 线上，或点击下方交易明细行，可实时查看信号三价、出场原因与推理依据
        </span>
      </div>
    );
  }

  const direction = trade?.order_direction ?? signal?.order_direction ?? '做多';
  const isLong = direction === '做多';
  const filled = trade !== null || Boolean(signal?.filled);
  const entryPx = trade?.entry_price ?? signal?.entry_price ?? null;
  const stopPx = trade?.stop_loss_price ?? signal?.stop_loss_price ?? null;
  const tp1Px = trade?.take_profit_price ?? signal?.take_profit_price ?? null;
  const tp2Px = trade?.take_profit_price_2 ?? signal?.take_profit_price_2 ?? null;
  const cycle = trade?.cycle_position ?? signal?.cycle_position ?? 'unknown';
  const setup = trade?.setup_type ?? signal?.setup_type ?? 'none';
  const confidence = trade?.trade_confidence ?? signal?.trade_confidence ?? null;
  const reasoning = trade?.reasoning || signal?.reasoning || '';

  return (
    <div className="rounded-lg border border-sky-500/35 bg-[var(--bg-elevated)]/70 px-3.5 py-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 dark:text-sky-400">
            {isHoverPreview ? '悬停检视' : '已锁定交易'}
          </span>
          <span
            className={`rounded px-1.5 py-0.5 text-[11px] font-semibold ${
              isLong ? palette.upBadgeClass : palette.downBadgeClass
            }`}
          >
            {filled ? (isLong ? '▲多 · 已成交' : '▼空 · 已成交') : isLong ? '△多 · 计划未成交' : '▽空 · 计划未成交'}
          </span>
          <span className="text-[var(--text-secondary)]">
            {trade?.order_type ?? signal?.order_type}
          </span>
          <span className="text-[var(--text-muted)]">·</span>
          <span className="font-medium text-[var(--text-primary)]">{cycleLabelZh(cycle)}</span>
          {setup && setup !== 'none' && (
            <span className="rounded bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)]">
              {setup}
            </span>
          )}
          {confidence !== null && (
            <span className="inline-flex items-center gap-0.5 rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 tabular-nums dark:text-sky-400">
              <Sparkles className="h-2.5 w-2.5" />
              信心 {confidence}
            </span>
          )}
          {signal?.from_cache && (
            <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-700 dark:text-emerald-400">
              缓存命中
            </span>
          )}
        </div>

        {!isHoverPreview && (
          <button
            type="button"
            onClick={onClearSelection}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <X className="h-3 w-3" />
            <span>取消锁定</span>
          </button>
        )}
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--text-secondary)] tabular-nums">
        <span>
          信号日：<strong className="text-[var(--text-primary)]">{formatTimestamp(trade?.decision_time ?? signal?.decision_time, timeframe)}</strong>
        </span>
        {trade && (
          <span>
            持仓：<strong className="text-[var(--text-primary)]">{formatTimestamp(trade.entry_time, timeframe)} → {formatTimestamp(trade.exit_time, timeframe)}</strong> ({trade.hold_bars}根)
          </span>
        )}
        <span>
          入场：<strong className="text-[var(--text-primary)]">{formatPrice(entryPx)}</strong>
        </span>
        <span>
          止损：<strong className={palette.downTextClass}>{formatPrice(stopPx)}</strong>
        </span>
        <span>
          TP1：<strong className={palette.upTextClass}>{formatPrice(tp1Px)}</strong>
        </span>
        {tp2Px !== null && (
          <span>
            TP2：<strong className={palette.upTextClass}>{formatPrice(tp2Px)}</strong>
          </span>
        )}
        {trade && (
          <>
            <span>
              平仓：<strong className="text-[var(--text-primary)]">{formatPrice(trade.exit_price)}</strong> ({exitReasonLabelZh(trade.exit_reason)})
            </span>
            <span
              className={`font-semibold ${
                trade.net_pnl >= 0 ? palette.upTextClass : palette.downTextClass
              }`}
            >
              {formatSignedMoney(trade.net_pnl)} ({formatSignedR(trade.r_multiple)} / {formatSignedPercent(trade.return_pct)})
            </span>
          </>
        )}
      </div>

      {reasoning && (
        <div
          className="mt-1.5 line-clamp-2 break-words text-[11px] text-[var(--text-muted)] sm:truncate"
          title={reasoning}
        >
          依据：{reasoning}
        </div>
      )}
    </div>
  );
}
