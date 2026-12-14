import { Download, LocateFixed, Sparkles } from 'lucide-react';
import { useState } from 'react';

import {
  backtestApi,
  type BacktestCycleAttribution,
  type BacktestSignalItem,
  type BacktestTradeItem,
} from '../../api/backtest';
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

interface BacktestAttributionProps {
  byCycle: BacktestCycleAttribution[];
}

export function BacktestCycleAttributionTable({ byCycle }: BacktestAttributionProps) {
  const { palette } = usePreferences();

  return (
    <div className="flex min-w-0 flex-col rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">
            市场周期归因 (Cycle Attribution)
          </h3>
          <p className="text-[11px] text-[var(--text-muted)]">
            按入场时的价格行为周期统计胜率、平均 R 与净盈亏
          </p>
        </div>
      </div>

      {byCycle.length === 0 ? (
        <div className="flex flex-1 items-center justify-center rounded-lg border border-dashed border-[var(--border-subtle)] py-10 text-xs text-[var(--text-muted)]">
          暂无周期归因数据
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                <th className="py-2 pr-3 font-medium">市场周期</th>
                <th className="px-2 py-2 text-right font-medium">笔数</th>
                <th className="px-2 py-2 text-right font-medium">胜场</th>
                <th className="px-2 py-2 text-right font-medium">胜率</th>
                <th className="px-2 py-2 text-right font-medium">平均 R</th>
                <th className="py-2 pl-2 text-right font-medium">净盈亏</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]/60">
              {byCycle.map((row) => {
                const pnlUp = row.total_net_pnl >= 0;
                const rUp = row.avg_r >= 0;
                return (
                  <tr key={row.cycle_position} className="hover:bg-[var(--bg-elevated)]/50">
                    <td className="py-2 pr-3 font-medium text-[var(--text-primary)]">
                      {cycleLabelZh(row.cycle_position)}
                    </td>
                    <td className="px-2 py-2 text-right text-[var(--text-secondary)]">
                      {row.trades}
                    </td>
                    <td className="px-2 py-2 text-right text-[var(--text-secondary)]">
                      {row.wins}
                    </td>
                    <td className="px-2 py-2 text-right font-medium text-[var(--text-primary)]">
                      {(row.win_rate * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`px-2 py-2 text-right font-semibold ${
                        rUp ? palette.upTextClass : palette.downTextClass
                      }`}
                    >
                      {formatSignedR(row.avg_r)}
                    </td>
                    <td
                      className={`py-2 pl-2 text-right font-semibold ${
                        pnlUp ? palette.upTextClass : palette.downTextClass
                      }`}
                    >
                      {formatSignedMoney(row.total_net_pnl)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

interface BacktestTradeLedgerProps {
  jobId: string;
  timeframe: string;
  trades: BacktestTradeItem[];
  signals: BacktestSignalItem[];
  selectedTradeId: string | null;
  selectedSignalId: string | null;
  onSelectTrade: (trade: BacktestTradeItem) => void;
  onSelectSignal: (signal: BacktestSignalItem) => void;
}

export function BacktestTradeLedger({
  jobId,
  timeframe,
  trades,
  signals,
  selectedTradeId,
  selectedSignalId,
  onSelectTrade,
  onSelectSignal,
}: BacktestTradeLedgerProps) {
  const { palette } = usePreferences();
  const [activeTab, setActiveTab] = useState<'trades' | 'signals'>('trades');

  return (
    <section className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4">
      {/* Header: Tab Switch + Export Buttons */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5 sm:gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap items-center gap-0.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setActiveTab('trades')}
              className={[
                'rounded-md px-3 py-1 font-medium transition',
                activeTab === 'trades'
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              交易明细 ({trades.length})
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('signals')}
              className={[
                'rounded-md px-3 py-1 font-medium transition',
                activeTab === 'signals'
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              全部信号 / 计划单 ({signals.length})
            </button>
          </div>
          <span className="hidden text-[11px] text-[var(--text-muted)] md:inline">
            点击任意一行即可高亮并定位缩放至对应 K 线区间
          </span>
        </div>

        {/* Export Controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              { fmt: 'csv', label: '导出 CSV' },
              { fmt: 'md', label: '导出 Markdown' },
              { fmt: 'json', label: '导出 JSON' },
            ] as const
          ).map((item) => (
            <a
              key={item.fmt}
              href={backtestApi.getExportUrl(jobId, item.fmt)}
              download
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] transition hover:border-sky-500/60 hover:text-[var(--text-primary)]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>{item.label}</span>
            </a>
          ))}
        </div>
      </div>

      {/* Trades Tab */}
      {activeTab === 'trades' ? (
        trades.length === 0 ? (
          <div className="rounded-lg border border-dashed border-[var(--border-subtle)] py-10 text-center text-xs text-[var(--text-muted)]">
            当前筛选条件下暂无已成交交易记录
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                  <th className="py-2 pr-2 font-medium">#</th>
                  <th className="px-2 py-2 font-medium">方向 / 类型</th>
                  <th className="px-2 py-2 font-medium">入场时间 → 平仓时间</th>
                  <th className="px-2 py-2 text-right font-medium">入场价</th>
                  <th className="px-2 py-2 text-right font-medium">止损 / TP1</th>
                  <th className="px-2 py-2 text-right font-medium">平仓价</th>
                  <th className="px-2 py-2 text-center font-medium">持仓</th>
                  <th className="px-2 py-2 font-medium">出场原因</th>
                  <th className="px-2 py-2 font-medium">周期 / 架构</th>
                  <th className="px-2 py-2 text-right font-medium">R 倍数</th>
                  <th className="py-2 pl-2 text-right font-medium">净盈亏</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]/60">
                {trades.map((tr, index) => {
                  const isLong = tr.order_direction === '做多';
                  const isProfit = tr.net_pnl > 0;
                  const isSelected = selectedTradeId === tr.trade_id;
                  return (
                    <tr
                      key={tr.trade_id}
                      onClick={() => onSelectTrade(tr)}
                      className={[
                        'cursor-pointer transition',
                        isSelected
                          ? 'bg-sky-500/15 ring-1 ring-inset ring-sky-500/40'
                          : 'hover:bg-[var(--bg-elevated)]/65',
                      ].join(' ')}
                    >
                      <td className="py-2 pr-2 text-[var(--text-muted)]">
                        <div className="flex items-center gap-1">
                          <span>{index + 1}</span>
                          {isSelected && <LocateFixed className="h-3 w-3 text-sky-400" />}
                        </div>
                      </td>
                      <td className="px-2 py-2">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              isLong ? palette.upBadgeClass : palette.downBadgeClass
                            }`}
                          >
                            {isLong ? '▲多' : '▼空'}
                          </span>
                          <span className="text-[11px] text-[var(--text-secondary)]">
                            {tr.order_type}
                          </span>
                        </div>
                      </td>
                      <td className="px-2 py-2 text-[var(--text-secondary)]">
                        <div>{formatTimestamp(tr.entry_time, timeframe)}</div>
                        <div className="text-[10px] text-[var(--text-muted)]">
                          → {formatTimestamp(tr.exit_time, timeframe)}
                        </div>
                      </td>
                      <td className="px-2 py-2 text-right font-medium text-[var(--text-primary)]">
                        {formatPrice(tr.entry_price)}
                      </td>
                      <td className="px-2 py-2 text-right text-[11px] text-[var(--text-secondary)]">
                        <div>SL {formatPrice(tr.stop_loss_price)}</div>
                        <div>TP {formatPrice(tr.take_profit_price)}</div>
                      </td>
                      <td className="px-2 py-2 text-right font-medium text-[var(--text-primary)]">
                        {formatPrice(tr.exit_price)}
                      </td>
                      <td className="px-2 py-2 text-center text-[var(--text-secondary)]">
                        {tr.hold_bars} 根
                      </td>
                      <td className="px-2 py-2">
                        <div className="flex flex-wrap items-center gap-1">
                          <span className="rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-primary)]">
                            {exitReasonLabelZh(tr.exit_reason)}
                          </span>
                          {tr.t1_blocked_exit && (
                            <span
                              title="受 A 股 T+1 限制延迟至次日离场"
                              className="rounded bg-amber-500/15 px-1 py-0.5 text-[10px] text-amber-700 dark:text-amber-400"
                            >
                              T+1
                            </span>
                          )}
                          {tr.limit_delayed_bars > 0 && (
                            <span
                              title={`受一字跌停/涨停封板延迟 ${tr.limit_delayed_bars} 根`}
                              className="rounded bg-purple-500/15 px-1 py-0.5 text-[10px] text-purple-700 dark:text-purple-400"
                            >
                              封板+{tr.limit_delayed_bars}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-2 py-2 text-[var(--text-secondary)]">
                        <div>{cycleLabelZh(tr.cycle_position)}</div>
                        <div className="text-[10px] text-[var(--text-muted)]">
                          {tr.setup_type}
                          {tr.trade_confidence !== null ? ` · ${tr.trade_confidence}分` : ''}
                        </div>
                      </td>
                      <td
                        className={`px-2 py-2 text-right font-semibold ${
                          tr.r_multiple >= 0 ? palette.upTextClass : palette.downTextClass
                        }`}
                      >
                        {formatSignedR(tr.r_multiple)}
                      </td>
                      <td
                        className={`py-2 pl-2 text-right font-semibold ${
                          isProfit ? palette.upTextClass : palette.downTextClass
                        }`}
                      >
                        <div>{formatSignedMoney(tr.net_pnl)}</div>
                        <div className="text-[10px] font-normal opacity-80">
                          {formatSignedPercent(tr.return_pct)}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )
      ) : /* Signals Tab (Filled + Planned/Unfilled) */
      signals.length === 0 ? (
        <div className="rounded-lg border border-dashed border-[var(--border-subtle)] py-10 text-center text-xs text-[var(--text-muted)]">
          当前筛选条件下暂无信号记录
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                <th className="py-2 pr-2 font-medium">信号时间</th>
                <th className="px-2 py-2 font-medium">方向 / 状态</th>
                <th className="px-2 py-2 font-medium">订单类型</th>
                <th className="px-2 py-2 text-right font-medium">计划入场</th>
                <th className="px-2 py-2 text-right font-medium">止损 / TP1</th>
                <th className="px-2 py-2 font-medium">周期 / 信心</th>
                <th className="px-2 py-2 font-medium">来源</th>
                <th className="py-2 pl-2 font-medium">理由摘要</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]/60">
              {signals.map((sig) => {
                const isLong = sig.order_direction === '做多';
                const isSelected = selectedSignalId === sig.signal_id;
                return (
                  <tr
                    key={sig.signal_id}
                    onClick={() => onSelectSignal(sig)}
                    className={[
                      'cursor-pointer transition',
                      isSelected
                        ? 'bg-sky-500/15 ring-1 ring-inset ring-sky-500/40'
                        : 'hover:bg-[var(--bg-elevated)]/65',
                    ].join(' ')}
                  >
                    <td className="py-2 pr-2 text-[var(--text-secondary)]">
                      {formatTimestamp(sig.decision_time, timeframe)}
                    </td>
                    <td className="px-2 py-2">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                            isLong ? palette.upBadgeClass : palette.downBadgeClass
                          }`}
                        >
                          {sig.filled ? (isLong ? '▲多' : '▼空') : isLong ? '△多' : '▽空'}
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] ${
                            sig.filled
                              ? 'bg-sky-500/15 text-sky-700 dark:text-sky-400'
                              : 'border border-dashed border-[var(--border-subtle)] text-[var(--text-muted)]'
                          }`}
                        >
                          {sig.filled ? '已成交' : '计划未成交'}
                        </span>
                      </div>
                    </td>
                    <td className="px-2 py-2 text-[var(--text-secondary)]">{sig.order_type}</td>
                    <td className="px-2 py-2 text-right font-medium text-[var(--text-primary)]">
                      {formatPrice(sig.entry_price)}
                    </td>
                    <td className="px-2 py-2 text-right text-[11px] text-[var(--text-secondary)]">
                      SL {formatPrice(sig.stop_loss_price)} / TP {formatPrice(sig.take_profit_price)}
                    </td>
                    <td className="px-2 py-2 text-[var(--text-secondary)]">
                      <span>{cycleLabelZh(sig.cycle_position)}</span>
                      {sig.trade_confidence !== null && (
                        <span className="ml-1.5 inline-flex items-center gap-0.5 rounded bg-sky-500/10 px-1 py-0.5 text-[10px] text-sky-700 dark:text-sky-400">
                          <Sparkles className="h-2.5 w-2.5" />
                          {sig.trade_confidence}
                        </span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-[11px] text-[var(--text-muted)]">
                      {sig.from_cache ? '缓存复用' : sig.engine}
                    </td>
                    <td className="max-w-xs truncate py-2 pl-2 text-[11px] text-[var(--text-muted)]">
                      {sig.reasoning || '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
