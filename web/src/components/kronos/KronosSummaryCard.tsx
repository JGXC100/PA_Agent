import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock,
  Cpu,
  Info,
  Loader2,
  RefreshCw,
  Settings2,
} from 'lucide-react';
import { Link } from 'react-router-dom';

import {
  KRONOS_INSTALL_COMMAND,
  type KronosBias,
  type KronosForecastResult,
  type KronosForecastStage,
  type KronosStatusSnapshot,
} from '../../api/kronos';
import { usePreferences } from '../../stores/preferences';

export interface KronosSummaryCardProps {
  forecast: KronosForecastResult | null;
  status?: KronosStatusSnapshot | null;
  cached?: boolean;
  isRunning?: boolean;
  stage?: KronosForecastStage | null;
  stageMessage?: string;
  error?: string | null;
  onForceRefresh?: () => void;
  onRetry?: () => void;
}

const STAGE_STEPS: readonly { key: KronosForecastStage; label: string }[] = [
  { key: 'queued', label: '入队' },
  { key: 'fetching_bars', label: '拉取收盘K线' },
  { key: 'loading_model', label: '加载模型' },
  { key: 'predicting', label: '蒙特卡洛推理' },
];

function formatSignedPercent(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(2)}%`;
}

function formatPrice(value: number): string {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 10) return value.toFixed(2);
  if (abs >= 1) return value.toFixed(3);
  return value.toFixed(4);
}

function formatPctDelta(target: number, baseline: number): string {
  if (!Number.isFinite(target) || !Number.isFinite(baseline) || baseline <= 0) return '—';
  return formatSignedPercent(((target - baseline) / baseline) * 100);
}

function biasLabel(bias: KronosBias): string {
  if (bias === 'bullish') return '统计偏多';
  if (bias === 'bearish') return '统计偏空';
  return '中性震荡';
}

function dispersionAssessment(
  dispersionPct: number,
  sampleCount: number,
): { label: string; badgeClass: string } {
  if (sampleCount <= 1) {
    return {
      label: '单路径采样',
      badgeClass:
        'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]',
    };
  }
  if (dispersionPct <= 6.0) {
    return {
      label: '路径高度一致',
      badgeClass:
        'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300',
    };
  }
  if (dispersionPct <= 15.0) {
    return {
      label: '路径中等分歧',
      badgeClass: 'border-sky-500/35 bg-sky-500/12 text-sky-700 dark:text-sky-300',
    };
  }
  return {
    label: '路径分歧较大',
    badgeClass: 'border-amber-500/40 bg-amber-500/12 text-amber-700 dark:text-amber-300',
  };
}

function stageStepIndex(stage: KronosForecastStage | null | undefined): number {
  if (!stage) return -1;
  const idx = STAGE_STEPS.findIndex((s) => s.key === stage);
  return idx;
}

export function KronosSummaryCard({
  forecast,
  status = null,
  cached = false,
  isRunning = false,
  stage = null,
  stageMessage = '',
  error = null,
  onForceRefresh,
  onRetry,
}: KronosSummaryCardProps) {
  const { palette } = usePreferences();

  // Non-intrusive installation guidance when optional [kronos] extra is unavailable and no forecast is shown
  if (status && !status.available && !forecast && !isRunning) {
    return (
      <section className="rounded-xl border border-amber-500/30 bg-amber-500/5 px-3.5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2 text-amber-800 dark:text-amber-200">
            <Info className="h-4 w-4 shrink-0 text-amber-500" />
            <span className="font-medium">Kronos K 线预测可选依赖未安装（不影响纯 PA 分析）</span>
          </div>
          <Link
            to="/settings"
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-amber-500/35 bg-[var(--bg-panel)] px-2 py-0.5 text-[11px] font-medium text-amber-700 transition hover:bg-amber-500/10 dark:text-amber-300"
          >
            <Settings2 className="h-3 w-3" />
            <span>前往设置</span>
          </Link>
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
          <span>
            缺失包：
            <code className="font-mono text-[var(--text-secondary)]">
              {status.missing_packages.join(', ') || 'torch, huggingface_hub, einops, safetensors'}
            </code>
          </span>
          <span>·</span>
          <span>
            安装命令：
            <code className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[var(--text-primary)]">
              {status.install_hint || KRONOS_INSTALL_COMMAND}
            </code>
          </span>
        </div>
      </section>
    );
  }

  const summary = forecast?.summary ?? null;
  const activeStepIdx = stageStepIndex(stage);
  const dispersion = summary
    ? dispersionAssessment(summary.dispersion_pct, forecast?.sample_count ?? 1)
    : null;

  const biasBadgeClass =
    summary?.bias === 'bullish'
      ? palette.upBadgeClass
      : summary?.bias === 'bearish'
        ? palette.downBadgeClass
        : 'border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]';

  const bullProb = summary ? Math.max(0, Math.min(100, summary.bullish_probability_pct)) : 50;
  const bearProb = Math.max(0, 100 - bullProb);

  const t1Bull = summary ? Math.max(0, Math.min(100, summary.next_bar_bullish_pct)) : 0;
  const t1Bear = summary ? Math.max(0, Math.min(100, summary.next_bar_bearish_pct)) : 0;
  const t1Neutral = summary ? Math.max(0, Math.min(100, summary.next_bar_neutral_pct)) : 0;

  return (
    <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5">
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-violet-500/15 text-violet-600 dark:text-violet-400">
            <Activity className="h-3.5 w-3.5" />
          </div>
          <h3 className="text-xs font-semibold text-[var(--text-primary)]">
            Kronos 概率预测摘要
          </h3>
          {forecast && summary && (
            <>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${biasBadgeClass}`}
              >
                {biasLabel(summary.bias)}
              </span>
              {dispersion && (
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10px] font-medium tabular-nums ${dispersion.badgeClass}`}
                >
                  {dispersion.label} · 离散度 {summary.dispersion_pct.toFixed(2)}%
                </span>
              )}
              {cached && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="h-2.5 w-2.5" />
                  <span>命中缓存</span>
                </span>
              )}
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          {forecast && onForceRefresh && !isRunning && (
            <button
              type="button"
              onClick={onForceRefresh}
              title="忽略缓存并重新进行蒙特卡洛采样"
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] font-medium text-[var(--text-secondary)] transition hover:border-violet-500/50 hover:text-[var(--text-primary)]"
            >
              <RefreshCw className="h-3 w-3" />
              <span>重新采样</span>
            </button>
          )}
        </div>
      </div>

      {/* Live running progress bar */}
      {isRunning && (
        <div className="mt-3 space-y-2 rounded-lg border border-violet-500/30 bg-violet-500/8 px-3 py-2.5 text-xs">
          <div className="flex items-center gap-2 text-violet-700 dark:text-violet-300">
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
            <span className="font-medium">{stageMessage || '正在执行 Kronos K 线预测…'}</span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
            {STAGE_STEPS.map((step, idx) => {
              const done = activeStepIdx > idx;
              const current = activeStepIdx === idx;
              return (
                <span
                  key={step.key}
                  className={[
                    'rounded-full border px-2 py-0.5 font-medium',
                    current
                      ? 'border-violet-500 bg-violet-500/20 text-violet-700 dark:text-violet-200'
                      : done
                        ? 'border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)]',
                  ].join(' ')}
                >
                  {idx + 1}. {step.label}
                </span>
              );
            })}
          </div>
        </div>
      )}

      {/* Error feedback */}
      {error && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
          <div className="flex min-w-0 items-start gap-2">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
          {onRetry && !isRunning && (
            <button
              type="button"
              onClick={onRetry}
              className="shrink-0 rounded-md border border-red-400/40 px-2 py-0.5 text-[11px] font-medium hover:bg-red-500/15"
            >
              重试
            </button>
          )}
        </div>
      )}

      {/* Probabilistic metrics */}
      {forecast && summary && (
        <div className="mt-3 space-y-3">
          {/* Top KPI grid */}
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {/* 1. Terminal bullish probability gauge */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-2.5">
              <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                <span>终值看涨概率 (T+{forecast.pred_len})</span>
                <span className="font-mono text-[10px]">
                  看跌 {bearProb.toFixed(1)}%
                </span>
              </div>
              <div
                className={`mt-1 text-lg font-bold tabular-nums ${
                  bullProb >= 55
                    ? palette.upTextClass
                    : bullProb <= 45
                      ? palette.downTextClass
                      : 'text-[var(--text-primary)]'
                }`}
              >
                {bullProb.toFixed(1)}%
              </div>
              <div className="mt-1.5 flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
                <div
                  style={{ width: `${bullProb}%`, backgroundColor: palette.upColor }}
                  className="h-full transition-all"
                />
                <div
                  style={{ width: `${bearProb}%`, backgroundColor: palette.downColor }}
                  className="h-full opacity-75 transition-all"
                />
              </div>
            </div>

            {/* 2. Median & Mean expected return */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-2.5">
              <div className="text-[11px] text-[var(--text-muted)]">预期收益（中位 / 均值）</div>
              <div className="mt-1 flex items-baseline gap-2 tabular-nums">
                <span
                  className={`text-lg font-bold ${
                    summary.expected_return_pct >= 0
                      ? palette.upTextClass
                      : palette.downTextClass
                  }`}
                >
                  {formatSignedPercent(summary.expected_return_pct)}
                </span>
                <span className="text-xs text-[var(--text-secondary)]">
                  均值 {formatSignedPercent(summary.mean_return_pct)}
                </span>
              </div>
              <div className="mt-1 text-[10px] text-[var(--text-muted)] tabular-nums">
                终端收益 P10~P90：{formatSignedPercent(summary.p10_return_pct)} ~{' '}
                {formatSignedPercent(summary.p90_return_pct)}
              </div>
            </div>

            {/* 3. Predicted P10–P90 High/Low price range */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-2.5">
              <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                <span>预测高低区间 (P10–P90)</span>
                <span className="font-mono text-[10px]">基准 {formatPrice(forecast.last_close)}</span>
              </div>
              <div className="mt-1 space-y-0.5 text-xs tabular-nums">
                <div className="flex items-center justify-between">
                  <span className="text-violet-600 dark:text-violet-300">P90 预测高点</span>
                  <span className="font-semibold text-[var(--text-primary)]">
                    {formatPrice(summary.predicted_high_p90)}{' '}
                    <span className="text-[10px] font-normal text-[var(--text-muted)]">
                      ({formatPctDelta(summary.predicted_high_p90, forecast.last_close)})
                    </span>
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sky-600 dark:text-sky-400">P10 预测低点</span>
                  <span className="font-semibold text-[var(--text-primary)]">
                    {formatPrice(summary.predicted_low_p10)}{' '}
                    <span className="text-[10px] font-normal text-[var(--text-muted)]">
                      ({formatPctDelta(summary.predicted_low_p10, forecast.last_close)})
                    </span>
                  </span>
                </div>
              </div>
            </div>

            {/* 4. Next-bar T+1 bullish / bearish / neutral split */}
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-2.5">
              <div className="text-[11px] text-[var(--text-muted)]">下一根 K 线 (T+1) 方向分布</div>
              <div className="mt-1.5 flex h-2 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
                {t1Bull > 0 && (
                  <div
                    style={{ width: `${t1Bull}%`, backgroundColor: palette.upColor }}
                    title={`看涨 ${t1Bull.toFixed(1)}%`}
                  />
                )}
                {t1Neutral > 0 && (
                  <div
                    style={{ width: `${t1Neutral}%` }}
                    className="bg-slate-400/70"
                    title={`平盘 ${t1Neutral.toFixed(1)}%`}
                  />
                )}
                {t1Bear > 0 && (
                  <div
                    style={{ width: `${t1Bear}%`, backgroundColor: palette.downColor }}
                    title={`看跌 ${t1Bear.toFixed(1)}%`}
                  />
                )}
              </div>
              <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1 text-[11px] tabular-nums">
                <span className={`font-medium ${palette.upTextClass}`}>
                  涨 {t1Bull.toFixed(0)}%
                </span>
                <span className="text-[var(--text-muted)]">平 {t1Neutral.toFixed(0)}%</span>
                <span className={`font-medium ${palette.downTextClass}`}>
                  跌 {t1Bear.toFixed(0)}%
                </span>
              </div>
            </div>
          </div>

          {/* Metadata footnote + statistical non-advice disclaimer */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2 text-[11px] text-[var(--text-muted)]">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 tabular-nums">
              <span className="inline-flex items-center gap-1">
                <Cpu className="h-3 w-3 text-violet-500" />
                <span>
                  Kronos-{forecast.model_size} ({forecast.device})
                </span>
              </span>
              <span>
                回看 {forecast.lookback_used}
                {forecast.lookback_used < forecast.lookback_requested
                  ? `/${forecast.lookback_requested}`
                  : ''}{' '}
                根收盘 K 线
              </span>
              <span>
                步数 {forecast.pred_len} · 采样 {forecast.sample_count} 路径
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="h-3 w-3" />
                <span>{forecast.latency_ms} ms</span>
              </span>
            </div>
            <div className="inline-flex items-center gap-1 text-[10px] text-amber-700/90 dark:text-amber-300/90">
              <Info className="h-3 w-3 shrink-0" />
              <span>{forecast.disclaimer || 'Kronos 统计预测仅供参考, 不构成投资建议'}</span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
