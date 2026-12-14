import {
  Activity,
  Award,
  Coins,
  Scale,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';

import type { BacktestReportSummary } from '../../api/backtest';
import { usePreferences } from '../../stores/preferences';
import {
  formatMoney,
  formatSignedPercent,
  formatSignedR,
} from './formatters';

interface BacktestKpiCardsProps {
  report: BacktestReportSummary;
}

export function BacktestKpiCards({ report }: BacktestKpiCardsProps) {
  const { palette } = usePreferences();

  const returnPositive = report.total_return_pct >= 0;
  const avgRPositive = report.avg_r >= 0;
  const pfPositive = report.profit_factor !== null && report.profit_factor >= 1.2;

  return (
    <section
      aria-label="回测核心绩效指标"
      className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6"
    >
      {/* Win Rate */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>胜率 (Win Rate)</span>
          <Award className="h-3.5 w-3.5 shrink-0 text-sky-500" />
        </div>
        <div className="mt-1.5 text-lg font-bold text-[var(--text-primary)] tabular-nums sm:text-xl">
          {(report.win_rate * 100).toFixed(1)}%
        </div>
        <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
          {report.win_count} 胜 / {report.loss_count} 负（共 {report.filled_trades} 笔）
        </div>
      </div>

      {/* Profit Factor */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>盈亏比 (PF)</span>
          <Scale className="h-3.5 w-3.5 shrink-0 text-amber-500" />
        </div>
        <div
          className={`mt-1.5 text-lg font-bold tabular-nums sm:text-xl ${
            report.profit_factor === null
              ? 'text-[var(--text-primary)]'
              : pfPositive
                ? palette.upTextClass
                : palette.downTextClass
          }`}
        >
          {report.profit_factor !== null ? report.profit_factor.toFixed(2) : '—'}
        </div>
        <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
          期望 R：{formatSignedR(report.expectancy_r)}
        </div>
      </div>

      {/* Average R */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>平均 R 倍数</span>
          <Activity className="h-3.5 w-3.5 shrink-0 text-indigo-500 dark:text-indigo-400" />
        </div>
        <div
          className={`mt-1.5 text-lg font-bold tabular-nums sm:text-xl ${
            avgRPositive ? palette.upTextClass : palette.downTextClass
          }`}
        >
          {formatSignedR(report.avg_r)}
        </div>
        <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
          步长：每 {report.step_bars} 根 · 窗口 {report.window_bars}
        </div>
      </div>

      {/* Net Return */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>净收益率</span>
          <TrendingUp className="h-3.5 w-3.5 shrink-0 text-sky-500" />
        </div>
        <div
          className={`mt-1.5 text-lg font-bold tabular-nums sm:text-xl ${
            returnPositive ? palette.upTextClass : palette.downTextClass
          }`}
        >
          {formatSignedPercent(report.total_return_pct)}
        </div>
        <div className="mt-1 truncate text-[11px] text-[var(--text-muted)] tabular-nums">
          期末 {formatMoney(report.final_equity)}
        </div>
      </div>

      {/* Max Drawdown */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>最大回撤</span>
          <TrendingDown className="h-3.5 w-3.5 text-amber-500" />
        </div>
        <div className="mt-1.5 text-lg font-bold text-amber-600 tabular-nums sm:text-xl dark:text-amber-400">
          -{report.max_drawdown_pct.toFixed(2)}%
        </div>
        <div className="mt-1 truncate text-[11px] text-[var(--text-muted)] tabular-nums">
          初始 {formatMoney(report.initial_equity)}
        </div>
      </div>

      {/* Evaluations & AI Cost */}
      <div className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3 sm:p-3.5">
        <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
          <span>信号与 AI 成本</span>
          <Coins className="h-3.5 w-3.5 text-emerald-500" />
        </div>
        <div className="mt-1.5 flex flex-wrap items-baseline gap-1.5 text-lg font-bold text-[var(--text-primary)] tabular-nums sm:text-xl">
          <span>¥{report.total_ai_cost_cny.toFixed(4)}</span>
          {report.budget_stopped && (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
              已熔断
            </span>
          )}
        </div>
        <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
          评估 {report.total_evaluations} · 信号 {report.actionable_intents} · 过期 {report.expired_orders}
        </div>
      </div>
    </section>
  );
}
