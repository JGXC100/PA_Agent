import {
  Activity,
  AlertTriangle,
  Bell,
  CheckCircle2,
  Eye,
  Info,
  Loader2,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Target,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { useEffect, useState } from 'react';

import type {
  AnalysisNotifyResponse,
  KronosAlignment,
  ProjectedDecisionView,
  ProjectedException,
} from '../../api/analysis';
import { usePreferences } from '../../stores/preferences';

export interface KronosAlignmentBadgeProps {
  alignment: KronosAlignment;
}

export function KronosAlignmentBadge({ alignment }: KronosAlignmentBadgeProps) {
  const isAligned = alignment.status === 'aligned';
  const isDivergent = alignment.status === 'divergent';
  const toneClass = isAligned
    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
    : isDivergent
      ? 'border-amber-500/45 bg-amber-500/15 text-amber-700 dark:text-amber-300'
      : 'border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-secondary)]';

  return (
    <span
      title={alignment.detail}
      data-kronos-alignment={alignment.status}
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-semibold ${toneClass}`}
    >
      {isAligned ? (
        <CheckCircle2 className="h-3 w-3 shrink-0" />
      ) : isDivergent ? (
        <AlertTriangle className="h-3 w-3 shrink-0" />
      ) : (
        <Activity className="h-3 w-3 shrink-0" />
      )}
      <span>{alignment.label}</span>
    </span>
  );
}

export interface DecisionCardProps {
  decision: ProjectedDecisionView | null;
  recordId?: string | null;
  exception?: ProjectedException | null;
  kronosAlignment?: KronosAlignment | null;
  onNotify?: () => Promise<AnalysisNotifyResponse>;
}

function formatPrice(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  if (abs >= 1000) return val.toFixed(2);
  if (abs >= 10) return val.toFixed(2);
  if (abs >= 1) return val.toFixed(3);
  return val.toFixed(4);
}

function confidenceBarColor(score: number): string {
  if (score >= 70) return 'bg-emerald-500';
  if (score >= 50) return 'bg-amber-500';
  return 'bg-red-500';
}

function confidenceTextClass(score: number): string {
  if (score >= 70) return 'text-emerald-600 dark:text-emerald-400';
  if (score >= 50) return 'text-amber-600 dark:text-amber-400';
  return 'text-red-600 dark:text-red-400';
}

export function DecisionCard({
  decision,
  recordId = null,
  exception = null,
  kronosAlignment = null,
  onNotify,
}: DecisionCardProps) {
  const { palette } = usePreferences();
  const [notifying, setNotifying] = useState(false);
  const [notifyFeedback, setNotifyFeedback] = useState<{
    ok: boolean;
    message: string;
    details: string[];
  } | null>(null);

  useEffect(() => {
    setNotifyFeedback(null);
  }, [decision, recordId]);

  const handleNotifyClick = async () => {
    if (!onNotify || notifying) return;
    setNotifying(true);
    setNotifyFeedback(null);
    try {
      const res = await onNotify();
      const details = Object.entries(res.channels ?? {}).map(([ch, info]) => {
        const label = ch === 'feishu' ? '飞书' : ch === 'pushplus' ? 'PushPlus' : ch;
        return `${label}: ${info?.detail ?? (info?.sent ? '成功' : '未发送')}`;
      });
      setNotifyFeedback({
        ok: res.pushed,
        message: res.message,
        details,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : '推送请求失败';
      setNotifyFeedback({
        ok: false,
        message: msg,
        details: [],
      });
    } finally {
      setNotifying(false);
    }
  };

  if (!decision && exception) {
    return (
      <div className="space-y-3 rounded-xl border border-red-500/35 bg-red-500/10 p-4 text-xs">
        <div className="flex items-start gap-2 text-red-700 dark:text-red-400">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div className="min-w-0 space-y-1">
            <div className="font-semibold">{exception.headline || exception.title}</div>
            <div className="leading-relaxed break-words text-red-600 dark:text-red-300">
              {exception.detail}
            </div>
          </div>
        </div>
        {exception.debug_bundle && (
          <details className="rounded-lg border border-red-500/25 bg-[var(--bg-panel)] p-2">
            <summary className="cursor-pointer text-[11px] font-medium text-[var(--text-secondary)]">
              查看诊断调试信息
            </summary>
            <pre className="mt-2 max-h-48 overflow-auto font-mono text-[10px] whitespace-pre-wrap break-all text-[var(--text-muted)]">
              {exception.debug_bundle}
            </pre>
          </details>
        )}
      </div>
    );
  }

  if (!decision) {
    return (
      <div className="flex flex-col items-center justify-center gap-2 py-10 text-center text-xs text-[var(--text-muted)]">
        <Target className="h-6 w-6 opacity-50" />
        <p>点击上方「开始分析」后，此处将展示完整交易决策卡片与三价风控条。</p>
      </div>
    );
  }

  const isLong = decision.order_direction === '做多';
  const isShort = decision.order_direction === '做空';
  const trendIsUp = decision.direction === 'bullish';
  const trendIsDown = decision.direction === 'bearish';

  // Compute proportional Entry / Stop / TP1 / TP2 risk bar positions
  const hasRiskBar =
    decision.entry_price !== null &&
    decision.stop_loss_price !== null &&
    decision.take_profit_price !== null;

  let riskWidthPct = 35;
  let tp1WidthPct = 45;
  let tp2WidthPct = 20;
  if (hasRiskBar && decision.risk && decision.reward) {
    const riskDist = Math.abs(decision.risk);
    const tp1Dist = Math.abs(decision.reward);
    const tp2Dist =
      decision.take_profit_price_2 !== null && decision.entry_price !== null
        ? Math.max(0, Math.abs(decision.take_profit_price_2 - decision.entry_price) - tp1Dist)
        : 0;
    const total = riskDist + tp1Dist + tp2Dist;
    if (total > 0) {
      riskWidthPct = Math.max(12, Math.min(60, (riskDist / total) * 100));
      const remaining = 100 - riskWidthPct;
      if (tp2Dist > 0) {
        tp1WidthPct = (tp1Dist / (tp1Dist + tp2Dist)) * remaining;
        tp2WidthPct = remaining - tp1WidthPct;
      } else {
        tp1WidthPct = remaining;
        tp2WidthPct = 0;
      }
    }
  }

  return (
    <div className="flex flex-col gap-3">
      {/* Header banner: order type, direction, stance, one-click push */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={[
              'rounded-lg px-2.5 py-1 text-sm font-bold',
              decision.actionable
                ? isLong
                  ? palette.upBadgeClass
                  : isShort
                    ? palette.downBadgeClass
                    : 'border border-sky-500/35 bg-sky-500/15 text-sky-700 dark:text-sky-400'
                : 'border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-secondary)]',
            ].join(' ')}
          >
            {decision.order_type}
          </span>

          {decision.order_direction && (
            <span
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold ${
                isLong ? palette.upBadgeClass : palette.downBadgeClass
              }`}
            >
              {isLong ? (
                <TrendingUp className="h-3.5 w-3.5" />
              ) : (
                <TrendingDown className="h-3.5 w-3.5" />
              )}
              <span>{decision.order_direction}</span>
            </span>
          )}

          <span className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)]">
            {decision.mode === 'fast' ? '单阶段极速' : `档位·${decision.decision_stance_label}`}
          </span>

          {decision.fast_action_label && (
            <span className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-700 dark:text-sky-400">
              {decision.fast_action_label}
              {decision.setup_type && decision.setup_type !== 'none'
                ? ` · ${decision.setup_type}`
                : ''}
            </span>
          )}

          {decision.chart_overlay_active && (
            <span className="rounded-md border border-amber-500/35 bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
              延续前序挂单线
            </span>
          )}

          {kronosAlignment && <KronosAlignmentBadge alignment={kronosAlignment} />}
        </div>

        {/* One-click Feishu / PushPlus push button */}
        {decision.actionable && onNotify && (
          <button
            type="button"
            disabled={notifying}
            onClick={() => void handleNotifyClick()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-2.5 py-1.5 text-xs font-medium text-white shadow-sm transition hover:bg-sky-500 disabled:opacity-50"
          >
            {notifying ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Bell className="h-3.5 w-3.5" />
            )}
            <span>推送飞书 / PushPlus</span>
          </button>
        )}
      </div>

      {/* Push delivery feedback */}
      {notifyFeedback && (
        <div
          className={`rounded-lg border px-3 py-2 text-xs ${
            notifyFeedback.ok
              ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
              : 'border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-400'
          }`}
        >
          <div className="flex items-center gap-1.5 font-medium">
            {notifyFeedback.ok ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            )}
            <span>{notifyFeedback.message}</span>
          </div>
          {notifyFeedback.details.length > 0 && (
            <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] opacity-90">
              {notifyFeedback.details.map((line) => (
                <span key={line}>{line}</span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* PA vs Kronos directional alignment callout */}
      {kronosAlignment && kronosAlignment.status !== 'neutral' && kronosAlignment.detail && (
        <div
          className={[
            'flex items-start gap-2 rounded-lg border px-3 py-2 text-xs',
            kronosAlignment.status === 'aligned'
              ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
              : 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
          ].join(' ')}
        >
          {kronosAlignment.status === 'aligned' ? (
            <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          ) : (
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          )}
          <span className="min-w-0 break-words leading-relaxed">{kronosAlignment.detail}</span>
        </div>
      )}

      {/* Long-only or Adjudicator adjustment banners */}
      {decision.long_only_suppressed && decision.long_only_note && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-400">
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{decision.long_only_note}</span>
        </div>
      )}

      {decision.decision_adjustments.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-violet-500/35 bg-violet-500/10 px-3 py-2 text-xs text-violet-700 dark:text-violet-300">
          <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <div className="min-w-0 space-y-0.5">
            <div className="font-medium">Stage Adjudicator 程序裁定调整</div>
            {decision.decision_adjustments.map((adj, idx) => (
              <div key={idx} className="break-words text-[11px] opacity-90">
                {String(adj.reason ?? adj.summary ?? adj.rule ?? JSON.stringify(adj))}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Market diagnosis summary chips */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2">
          <div className="text-[10px] text-[var(--text-muted)]">当前市场周期</div>
          <div className="mt-0.5 text-xs font-semibold text-[var(--text-primary)]">
            {decision.market_cycle_label || '—'}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2">
          <div className="text-[10px] text-[var(--text-muted)]">当前趋势方向</div>
          <div
            className={`mt-0.5 text-xs font-semibold ${
              trendIsUp
                ? palette.upTextClass
                : trendIsDown
                  ? palette.downTextClass
                  : 'text-[var(--text-primary)]'
            }`}
          >
            {decision.trend_label || '—'}
            {decision.market_phase_label && decision.market_phase_label !== '—'
              ? ` · ${decision.market_phase_label}`
              : ''}
          </div>
        </div>

        <div className="col-span-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 sm:col-span-1">
          <div className="text-[10px] text-[var(--text-muted)]">下一周期预期</div>
          <div className="mt-0.5 text-xs font-semibold text-[var(--text-primary)]">
            {decision.next_cycle_label || '—'}
          </div>
        </div>
      </div>

      {/* Dual confidence bars */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        {decision.diagnosis_confidence !== null && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-[var(--text-secondary)]">
                {decision.mode === 'fast' ? '快扫综合评分' : '市场诊断置信度'}
              </span>
              <span
                className={`font-bold tabular-nums ${confidenceTextClass(decision.diagnosis_confidence)}`}
              >
                {decision.diagnosis_confidence} / 100
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
              <div
                className={`h-full rounded-full transition-all ${confidenceBarColor(decision.diagnosis_confidence)}`}
                style={{ width: `${decision.diagnosis_confidence}%` }}
              />
            </div>
            {decision.diagnosis_confidence_reasoning && (
              <p className="mt-1.5 text-[11px] leading-snug text-[var(--text-muted)]">
                {decision.diagnosis_confidence_reasoning}
              </p>
            )}
          </div>
        )}

        {decision.trade_confidence !== null && decision.mode === 'two_stage' && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-[var(--text-secondary)]">交易决策置信度</span>
              <span
                className={`font-bold tabular-nums ${confidenceTextClass(decision.trade_confidence)}`}
              >
                {decision.trade_confidence} / 100
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
              <div
                className={`h-full rounded-full transition-all ${confidenceBarColor(decision.trade_confidence)}`}
                style={{ width: `${decision.trade_confidence}%` }}
              />
            </div>
            {decision.trade_confidence_reasoning && (
              <p className="mt-1.5 text-[11px] leading-snug text-[var(--text-muted)]">
                {decision.trade_confidence_reasoning}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Entry / Stop / TP1 / TP2 Risk Bar + R:R & Win Rate */}
      {hasRiskBar && (
        <div className="space-y-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
              <Scale className="h-3.5 w-3.5 text-sky-500" />
              <span>三价风控与交易者方程</span>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] tabular-nums">
              {decision.risk_reward_text && (
                <span className="rounded bg-[var(--bg-panel)] px-2 py-0.5 font-semibold text-sky-500 dark:text-sky-400">
                  R:R {decision.risk_reward_text}
                </span>
              )}
              {decision.estimated_win_rate_text && (
                <span className="rounded bg-[var(--bg-panel)] px-2 py-0.5 font-semibold text-violet-500 dark:text-violet-400">
                  胜率 {decision.estimated_win_rate_text}
                </span>
              )}
              {decision.trader_equation_passed !== null && (
                <span
                  className={`rounded px-2 py-0.5 font-semibold ${
                    decision.trader_equation_passed
                      ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400'
                      : 'bg-red-500/15 text-red-600 dark:text-red-400'
                  }`}
                >
                  {decision.trader_equation_passed ? '方程通过' : '方程不通过'}
                </span>
              )}
            </div>
          </div>

          {/* Proportional visual Stop <-> Entry <-> TP1 <-> TP2 bar */}
          <div className="space-y-1">
            <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
              <div
                style={{ width: `${riskWidthPct}%`, backgroundColor: palette.downColor }}
                className="opacity-85 transition-all"
                title={`止损风险: ${formatPrice(decision.risk)}`}
              />
              <div className="w-0.5 bg-sky-400" title={`入场: ${formatPrice(decision.entry_price)}`} />
              <div
                style={{ width: `${tp1WidthPct}%`, backgroundColor: palette.upColor }}
                className="opacity-90 transition-all"
                title={`TP1 回报: ${formatPrice(decision.reward)}`}
              />
              {tp2WidthPct > 0 && (
                <div
                  style={{ width: `${tp2WidthPct}%`, backgroundColor: palette.upColor }}
                  className="opacity-45 transition-all"
                  title={`TP2 延伸目标: ${formatPrice(decision.take_profit_price_2)}`}
                />
              )}
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1 text-xs tabular-nums sm:grid-cols-4">
              <div className="rounded-md bg-[var(--bg-panel)] px-2 py-1.5">
                <div className="text-[10px] text-[var(--text-muted)]">止损 Stop</div>
                <div className={`font-semibold ${palette.downTextClass}`}>
                  {formatPrice(decision.stop_loss_price)}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-panel)] px-2 py-1.5">
                <div className="text-[10px] text-[var(--text-muted)]">入场 Entry</div>
                <div className="font-semibold text-sky-500 dark:text-sky-400">
                  {formatPrice(decision.entry_price)}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-panel)] px-2 py-1.5">
                <div className="text-[10px] text-[var(--text-muted)]">目标 TP1</div>
                <div className={`font-semibold ${palette.upTextClass}`}>
                  {formatPrice(decision.take_profit_price)}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-panel)] px-2 py-1.5">
                <div className="text-[10px] text-[var(--text-muted)]">目标 TP2</div>
                <div className={`font-semibold ${palette.upTextClass}`}>
                  {formatPrice(decision.take_profit_price_2)}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Core rationale */}
      {decision.reasoning && (
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3">
          <div className="mb-1 flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-primary)]">
            <Info className="h-3.5 w-3.5 text-sky-500" />
            <span>核心依据</span>
          </div>
          <p className="text-xs leading-relaxed whitespace-pre-wrap text-[var(--text-secondary)]">
            {decision.reasoning}
          </p>
        </div>
      )}

      {/* Key factors & watch points */}
      {(decision.key_factors.length > 0 || decision.watch_points.length > 0) && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {decision.key_factors.length > 0 && (
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
              <div className="mb-1.5 text-[11px] font-semibold text-[var(--text-primary)]">
                关键信号
              </div>
              <ul className="space-y-1 text-xs text-[var(--text-secondary)]">
                {decision.key_factors.map((factor, idx) => (
                  <li key={idx} className="flex items-start gap-1.5">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-500" />
                    <span>{factor}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {decision.watch_points.length > 0 && (
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
              <div className="mb-1.5 flex items-center gap-1 text-[11px] font-semibold text-[var(--text-primary)]">
                <Eye className="h-3.5 w-3.5 text-amber-500" />
                <span>观察点</span>
              </div>
              <ul className="space-y-1 text-xs text-[var(--text-secondary)]">
                {decision.watch_points.map((pt, idx) => (
                  <li key={idx} className="flex items-start gap-1.5">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
                    <span>{pt}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Invalidation condition & risk assessment */}
      {(decision.invalidation_condition || decision.risk_assessment) && (
        <div className="space-y-1.5 rounded-lg border border-red-500/25 bg-red-500/5 p-2.5 text-xs">
          {decision.invalidation_condition && (
            <div className="flex items-start gap-1.5 text-[var(--text-secondary)]">
              <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-600 dark:text-red-400" />
              <span className="min-w-0 break-words">
                <strong className="font-semibold text-red-600 dark:text-red-400">失效条件：</strong>
                {decision.invalidation_condition}
              </span>
            </div>
          )}
          {decision.risk_assessment && (
            <div className="break-words text-[11px] text-[var(--text-muted)]">
              <strong className="font-medium text-[var(--text-secondary)]">风险提示：</strong>
              {decision.risk_assessment}
            </div>
          )}
        </div>
      )}

      {/* Record ID footer */}
      {recordId && (
        <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-[var(--text-muted)]">
          <span>桌面兼容记录已保存</span>
          <span className="max-w-full break-all font-mono">{recordId}.json</span>
        </div>
      )}
    </div>
  );
}
