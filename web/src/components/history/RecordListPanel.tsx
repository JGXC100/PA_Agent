import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Clock,
  Filter,
  Loader2,
  MessageSquare,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { useState } from 'react';

import type { RecordListItem } from '../../api/records';
import { usePreferences } from '../../stores/preferences';

export interface RecordListPanelProps {
  items: RecordListItem[];
  total: number;
  limit: number;
  offset: number;
  loading: boolean;
  error: string | null;
  selectedRecordId: string | null;
  symbolFilter: string;
  timeframeFilter: string;
  orderOnly: boolean;
  availableTimeframes: string[];
  deletingRecordId: string | null;
  onSymbolFilterChange: (value: string) => void;
  onTimeframeFilterChange: (value: string) => void;
  onOrderOnlyChange: (value: boolean) => void;
  onRefresh: () => void;
  onSelectRecord: (recordId: string) => void;
  onDeleteRecord: (recordId: string) => Promise<void>;
  onPageChange: (nextOffset: number) => void;
}

const PRESET_TIMEFRAMES = ['15m', '1h', '4h', '1d', '1w'] as const;

function formatRecordTimestamp(tsMs: number): { short: string; full: string } {
  if (!Number.isFinite(tsMs) || tsMs <= 0) {
    return { short: '—', full: '—' };
  }
  const dt = new Date(tsMs);
  const yyyy = dt.getFullYear();
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  const hh = String(dt.getHours()).padStart(2, '0');
  const min = String(dt.getMinutes()).padStart(2, '0');
  return {
    short: `${mm}-${dd} ${hh}:${min}`,
    full: `${yyyy}-${mm}-${dd} ${hh}:${min}`,
  };
}

function confidenceBadgeClass(score: number): string {
  if (score >= 70) return 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400';
  if (score >= 50) return 'bg-amber-500/15 text-amber-700 dark:text-amber-400';
  return 'bg-red-500/15 text-red-600 dark:text-red-400';
}

export function RecordListPanel({
  items,
  total,
  limit,
  offset,
  loading,
  error,
  selectedRecordId,
  symbolFilter,
  timeframeFilter,
  orderOnly,
  availableTimeframes,
  deletingRecordId,
  onSymbolFilterChange,
  onTimeframeFilterChange,
  onOrderOnlyChange,
  onRefresh,
  onSelectRecord,
  onDeleteRecord,
  onPageChange,
}: RecordListPanelProps) {
  const { palette } = usePreferences();
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const mergedTimeframes = Array.from(
    new Set([...availableTimeframes, ...PRESET_TIMEFRAMES]),
  ).sort((a, b) => a.localeCompare(b));

  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(total, offset + items.length);
  const hasPrev = offset > 0;
  const hasNext = offset + limit < total;

  return (
    <div className="flex h-full flex-col rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)]">
      {/* Filter header */}
      <div className="space-y-2.5 border-b border-[var(--border-subtle)] p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Filter className="h-3.5 w-3.5 text-sky-500" />
            <span>历史分析记录</span>
            <span className="rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-muted)] tabular-nums">
              {total}
            </span>
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-50"
            title="同步 records/pending/ 目录新增或桌面端记录"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? 'animate-spin' : ''}`} />
            <span>同步</span>
          </button>
        </div>

        {/* Symbol search box */}
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={symbolFilter}
            onChange={(e) => onSymbolFilterChange(e.target.value)}
            placeholder="搜索标的（如 300725 / 600519 / XAUUSD）"
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-1.5 pr-7 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
          />
          {symbolFilter && (
            <button
              type="button"
              onClick={() => onSymbolFilterChange('')}
              className="absolute top-1/2 right-2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              aria-label="清除标的筛选"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* Timeframe + order-only controls */}
        <div className="flex items-center gap-2">
          <select
            value={timeframeFilter}
            onChange={(e) => onTimeframeFilterChange(e.target.value)}
            aria-label="周期筛选"
            className="min-w-0 flex-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            <option value="">全部周期</option>
            {mergedTimeframes.map((tf) => (
              <option key={tf} value={tf}>
                {tf}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => onOrderOnlyChange(!orderOnly)}
            aria-pressed={orderOnly}
            className={[
              'shrink-0 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition',
              orderOnly
                ? 'border-sky-500/50 bg-sky-500/15 text-sky-500 dark:text-sky-300'
                : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
            ].join(' ')}
          >
            仅可执行单
          </button>
        </div>
      </div>

      {/* Record card list */}
      <div className="flex-1 space-y-2 overflow-y-auto p-2.5">
        {error && (
          <div className="rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
            {error}
          </div>
        )}

        {loading && items.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 py-12 text-xs text-[var(--text-muted)]">
            <Loader2 className="h-5 w-5 animate-spin text-sky-500" />
            <span>正在索引历史分析记录…</span>
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 py-12 text-center text-xs text-[var(--text-muted)]">
            <Clock className="h-6 w-6 opacity-40" />
            <p className="font-medium text-[var(--text-secondary)]">暂无匹配的历史记录</p>
            <p className="max-w-[220px] leading-relaxed">
              在单股工作台运行两阶段分析，或将旧桌面端 JSON 放入 records/pending/ 后点击同步。
            </p>
          </div>
        ) : (
          items.map((item) => {
            const isSelected = item.record_id === selectedRecordId;
            const isConfirming = confirmDeleteId === item.record_id;
            const isDeleting = deletingRecordId === item.record_id;
            const ts = formatRecordTimestamp(item.timestamp_ms);
            const isLong = item.order_direction === '做多';
            const isShort = item.order_direction === '做空';

            return (
              <div
                key={item.record_id}
                className={[
                  'group rounded-xl border p-2.5 transition',
                  isSelected
                    ? 'border-sky-500/65 bg-sky-500/10 shadow-xs'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 hover:border-sky-500/35 hover:bg-[var(--bg-elevated)]',
                ].join(' ')}
              >
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmDeleteId(null);
                      onSelectRecord(item.record_id);
                    }}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-sm font-bold tracking-tight text-[var(--text-primary)]">
                        {item.symbol}
                      </span>
                      <span className="rounded bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[var(--text-secondary)]">
                        {item.timeframe}
                      </span>
                      {item.is_partial && (
                        <span
                          className="inline-flex items-center gap-0.5 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-500 dark:text-amber-400"
                          title="部分记录（阶段异常或中断）"
                        >
                          <AlertTriangle className="h-2.5 w-2.5" />
                          <span>部分</span>
                        </span>
                      )}
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span
                        className={[
                          'rounded px-1.5 py-0.5 text-[10px] font-semibold',
                          item.is_actionable
                            ? isLong
                              ? palette.upBadgeClass
                              : isShort
                                ? palette.downBadgeClass
                                : 'border border-sky-500/30 bg-sky-500/15 text-sky-700 dark:text-sky-400'
                            : 'border border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)]',
                        ].join(' ')}
                      >
                        {item.order_type}
                        {item.order_direction ? ` · ${item.order_direction}` : ''}
                      </span>

                      {item.trade_confidence !== null && (
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${confidenceBadgeClass(
                            item.trade_confidence,
                          )}`}
                        >
                          信心 {item.trade_confidence}
                        </span>
                      )}

                      {item.followup_count > 0 && (
                        <span
                          className="inline-flex items-center gap-0.5 rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-500 tabular-nums dark:text-sky-400"
                          title={`已有 ${item.followup_count} 轮追问对话`}
                        >
                          <MessageSquare className="h-2.5 w-2.5" />
                          <span>{item.followup_count}</span>
                        </span>
                      )}
                    </div>

                    <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
                      <span className="truncate" title={item.cycle_label}>
                        {item.cycle_label || '—'}
                      </span>
                      <span className="shrink-0 tabular-nums" title={ts.full}>
                        {ts.short}
                      </span>
                    </div>
                  </button>

                  {!isConfirming && (
                    <button
                      type="button"
                      disabled={isDeleting}
                      onClick={(e) => {
                        e.stopPropagation();
                        setConfirmDeleteId(item.record_id);
                      }}
                      className="rounded-md p-1 text-[var(--text-muted)] opacity-70 transition hover:bg-red-500/15 hover:text-red-400 hover:opacity-100 disabled:opacity-40"
                      title="删除此分析记录及追问对话"
                      aria-label={`删除记录 ${item.symbol} ${item.timeframe}`}
                    >
                      {isDeleting ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                    </button>
                  )}
                </div>

                {/* Inline delete confirmation */}
                {isConfirming && (
                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-2.5 py-1.5 text-[11px]">
                    <span className="text-red-600 dark:text-red-400">确认永久删除记录与追问？</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => {
                          setConfirmDeleteId(null);
                          void onDeleteRecord(item.record_id);
                        }}
                        className="rounded bg-red-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-red-500 disabled:opacity-50"
                      >
                        {isDeleting ? '删除中…' : '确认删除'}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Pagination footer */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] px-3 py-2 text-[11px] text-[var(--text-muted)]">
        <span className="tabular-nums">
          {total > 0 ? `第 ${pageStart}–${pageEnd} / ${total} 条` : '0 条记录'}
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!hasPrev || loading}
            onClick={() => onPageChange(Math.max(0, offset - limit))}
            className="inline-flex items-center gap-0.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            <span>上一页</span>
          </button>
          <button
            type="button"
            disabled={!hasNext || loading}
            onClick={() => onPageChange(offset + limit)}
            className="inline-flex items-center gap-0.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <span>下一页</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
