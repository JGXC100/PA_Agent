import {
  Activity,
  AlertTriangle,
  Brain,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileCode2,
  GitBranch,
  History,
  Layers,
  Loader2,
  MessageSquare,
  PanelRightClose,
  PanelRightOpen,
  Target,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { ApiError } from '../api/client';
import {
  deleteRecord,
  getRecordDetail,
  listRecords,
  type FollowupTurnItem,
  type RecordDetailResponse,
  type RecordListItem,
} from '../api/records';
import { KlineChart } from '../components/chart';
import {
  DecisionCard,
  DecisionTraceTimeline,
  buildChartOverlays,
} from '../components/decision';
import { FollowupChatDrawer, RecordListPanel } from '../components/history';
import { KronosSummaryCard } from '../components/kronos';
import { useAuth } from '../stores/auth';
import { usePreferences } from '../stores/preferences';

const PAGE_LIMIT = 30;

type ReplayTab = 'decision' | 'trace' | 'followup' | 'reasoning';

function formatFullTimestamp(tsMs: number, fallbackIso: string): string {
  if (Number.isFinite(tsMs) && tsMs > 0) {
    const dt = new Date(tsMs);
    const yyyy = dt.getFullYear();
    const mm = String(dt.getMonth() + 1).padStart(2, '0');
    const dd = String(dt.getDate()).padStart(2, '0');
    const hh = String(dt.getHours()).padStart(2, '0');
    const min = String(dt.getMinutes()).padStart(2, '0');
    const sec = String(dt.getSeconds()).padStart(2, '0');
    return `${yyyy}-${mm}-${dd} ${hh}:${min}:${sec}`;
  }
  return fallbackIso || '—';
}

export function HistoryPage() {
  const { palette } = usePreferences();
  const { status: authStatus, loading: authLoading } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();

  const canFetch =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  // Filter & pagination state
  const [symbolFilter, setSymbolFilter] = useState<string>('');
  const [debouncedSymbol, setDebouncedSymbol] = useState<string>('');
  const [timeframeFilter, setTimeframeFilter] = useState<string>('');
  const [orderOnly, setOrderOnly] = useState<boolean>(false);
  const [offset, setOffset] = useState<number>(0);
  const [refreshNonce, setRefreshNonce] = useState<number>(0);

  // List state
  const [items, setItems] = useState<RecordListItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [availableTimeframes, setAvailableTimeframes] = useState<string[]>([]);
  const [listLoading, setListLoading] = useState<boolean>(false);
  const [listError, setListError] = useState<string | null>(null);
  const [deletingRecordId, setDeletingRecordId] = useState<string | null>(null);

  // Selected record & replay detail state
  const [selectedRecordId, setSelectedRecordId] = useState<string | null>(
    () => searchParams.get('id')?.trim() || null,
  );
  const [detail, setDetail] = useState<RecordDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  // UI controls
  const [mobileListOpen, setMobileListOpen] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<ReplayTab>('decision');
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);

  // Chart layer toggles
  const [showEma20, setShowEma20] = useState<boolean>(true);
  const [showVolume, setShowVolume] = useState<boolean>(true);
  const [showLimitLabels, setShowLimitLabels] = useState<boolean>(true);
  const [showBarSeqMarkers, setShowBarSeqMarkers] = useState<boolean>(true);
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [showKronosOverlay, setShowKronosOverlay] = useState<boolean>(true);

  // Debounce symbol search
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedSymbol(symbolFilter.trim());
      setOffset(0);
    }, 200);
    return () => window.clearTimeout(timer);
  }, [symbolFilter]);

  const handleSelectRecord = useCallback(
    (recordId: string) => {
      setSelectedRecordId(recordId);
      setMobileListOpen(false);
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set('id', recordId);
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  // Load paginated records list
  useEffect(() => {
    if (!canFetch) return;
    const controller = new AbortController();
    setListLoading(true);
    setListError(null);

    listRecords(
      {
        symbol: debouncedSymbol || undefined,
        tf: timeframeFilter || undefined,
        order_only: orderOnly,
        limit: PAGE_LIMIT,
        offset,
      },
      controller.signal,
    )
      .then((res) => {
        setItems(res.items);
        setTotal(res.total);
        setAvailableTimeframes(res.available_timeframes);

        setSelectedRecordId((prev) => {
          if (prev) return prev;
          const firstId = res.items[0]?.record_id ?? null;
          if (firstId) {
            setSearchParams(
              (curr) => {
                const next = new URLSearchParams(curr);
                next.set('id', firstId);
                return next;
              },
              { replace: true },
            );
          }
          return firstId;
        });
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '加载历史记录列表失败';
        setListError(msg);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setListLoading(false);
        }
      });

    return () => controller.abort();
  }, [canFetch, debouncedSymbol, timeframeFilter, orderOnly, offset, refreshNonce, setSearchParams]);

  // Load selected record full replay payload
  useEffect(() => {
    if (!canFetch || !selectedRecordId) {
      setDetail(null);
      setDetailError(null);
      return;
    }
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);

    getRecordDetail(selectedRecordId, controller.signal)
      .then((res) => {
        setDetail(res);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '加载历史分析详情失败';
        setDetailError(msg);
        setDetail(null);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setDetailLoading(false);
        }
      });

    return () => controller.abort();
  }, [canFetch, selectedRecordId]);

  const handleDeleteRecord = useCallback(
    async (recordId: string) => {
      setDeletingRecordId(recordId);
      setListError(null);
      try {
        await deleteRecord(recordId);
        const remaining = items.filter((it) => it.record_id !== recordId);
        setItems(remaining);
        setTotal((prev) => Math.max(0, prev - 1));

        if (selectedRecordId === recordId) {
          const nextId = remaining[0]?.record_id ?? null;
          setSelectedRecordId(nextId);
          setDetail(null);
          setSearchParams(
            (prev) => {
              const next = new URLSearchParams(prev);
              if (nextId) {
                next.set('id', nextId);
              } else {
                next.delete('id');
              }
              return next;
            },
            { replace: true },
          );
        }
        setRefreshNonce((n) => n + 1);
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '删除记录失败';
        setListError(msg);
      } finally {
        setDeletingRecordId(null);
      }
    },
    [items, selectedRecordId, setSearchParams],
  );

  const handleFollowupTurnsChange = useCallback(
    (nextTurns: FollowupTurnItem[]) => {
      setDetail((prev) => (prev ? { ...prev, followups: nextTurns } : prev));
      if (selectedRecordId) {
        setItems((prev) =>
          prev.map((it) =>
            it.record_id === selectedRecordId
              ? {
                  ...it,
                  followup_count: nextTurns.length,
                  has_followups: nextTurns.length > 0,
                }
              : it,
          ),
        );
      }
    },
    [selectedRecordId],
  );

  const chartOverlays = useMemo(
    () =>
      buildChartOverlays(
        showOverlays ? detail?.analysis.chart_overlays : null,
        palette,
      ),
    [detail?.analysis.chart_overlays, showOverlays, palette],
  );

  const selectedListItem = useMemo(
    () => items.find((it) => it.record_id === selectedRecordId) ?? null,
    [items, selectedRecordId],
  );

  const savedKronosForecast = detail
    ? detail.analysis.kronos_forecast ?? detail.kronos_forecast ?? null
    : null;
  const savedKronosAlignment = detail
    ? detail.analysis.kronos_alignment ?? detail.kronos_alignment ?? null
    : null;

  const workbenchHref = detail
    ? `/?source=${encodeURIComponent(detail.suggested_source)}&symbol=${encodeURIComponent(
        detail.symbol,
      )}&tf=${encodeURIComponent(detail.timeframe)}`
    : '/';

  const handleToggleDrawer = () => {
    setDrawerOpen((prev) => {
      const next = !prev;
      if (next && activeTab === 'followup') {
        setActiveTab('decision');
      }
      return next;
    });
  };

  const handleSelectTab = (tab: ReplayTab) => {
    if (tab === 'followup' && drawerOpen) {
      setDrawerOpen(false);
    }
    setActiveTab(tab);
  };

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1680px] flex-col gap-3">
      {/* Mobile collapsible list header */}
      <div className="lg:hidden">
        <button
          type="button"
          onClick={() => setMobileListOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2.5 text-left text-xs font-medium text-[var(--text-primary)]"
        >
          <span className="flex min-w-0 items-center gap-2">
            <History className="h-4 w-4 shrink-0 text-sky-500" />
            <span className="truncate">
              {selectedListItem
                ? `当前回放: ${selectedListItem.symbol} (${selectedListItem.timeframe})`
                : `历史分析记录 (${total} 条)`}
            </span>
          </span>
          <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-[var(--text-muted)]">
            <span>{mobileListOpen ? '收起列表' : '切换记录'}</span>
            {mobileListOpen ? (
              <ChevronUp className="h-4 w-4" />
            ) : (
              <ChevronDown className="h-4 w-4" />
            )}
          </span>
        </button>
      </div>

      {/* Responsive master-detail layout */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start">
        {/* Left panel: filterable paginated record list */}
        <aside
          className={[
            'w-full shrink-0 lg:sticky lg:top-[4.25rem] lg:h-[calc(100vh-5.5rem)] lg:w-80 xl:w-[330px]',
            mobileListOpen ? 'block max-h-[65vh] lg:max-h-none' : 'hidden lg:block',
          ].join(' ')}
        >
          <RecordListPanel
            items={items}
            total={total}
            limit={PAGE_LIMIT}
            offset={offset}
            loading={listLoading}
            error={listError}
            selectedRecordId={selectedRecordId}
            symbolFilter={symbolFilter}
            timeframeFilter={timeframeFilter}
            orderOnly={orderOnly}
            availableTimeframes={availableTimeframes}
            deletingRecordId={deletingRecordId}
            onSymbolFilterChange={setSymbolFilter}
            onTimeframeFilterChange={(tf) => {
              setTimeframeFilter(tf);
              setOffset(0);
            }}
            onOrderOnlyChange={(next) => {
              setOrderOnly(next);
              setOffset(0);
            }}
            onRefresh={() => setRefreshNonce((n) => n + 1)}
            onSelectRecord={handleSelectRecord}
            onDeleteRecord={handleDeleteRecord}
            onPageChange={setOffset}
          />
        </aside>

        {/* Main replay area */}
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          {detailLoading && !detail ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-20 text-xs text-[var(--text-muted)]">
              <Loader2 className="h-6 w-6 animate-spin text-sky-500" />
              <span>正在加载历史 K 线快照与决策投影…</span>
            </div>
          ) : detailError ? (
            <div className="flex items-start gap-2.5 rounded-xl border border-red-500/35 bg-red-500/10 p-4 text-xs text-red-600 dark:text-red-400">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="space-y-1">
                <div className="font-semibold">加载历史记录失败</div>
                <div>{detailError}</div>
              </div>
            </div>
          ) : !detail ? (
            <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-6 py-20 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
                <History className="h-6 w-6" />
              </div>
              <div className="space-y-1">
                <h1 className="text-base font-semibold text-[var(--text-primary)]">
                  历史记录与复盘工作区
                </h1>
                <p className="mx-auto max-w-md text-xs leading-relaxed text-[var(--text-muted)]">
                  在左侧选择任意历史分析记录，即可一键回放当时的 K 线快照、EMA20、三价水平线、支撑阻力区、§1–§14 决策链路，并继续流式追问。
                </p>
              </div>
              <Link
                to="/"
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-sky-500"
              >
                <span>前往单股工作台发起分析</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </Link>
            </div>
          ) : (
            <>
              {/* Replay header bar */}
              <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-4 py-3">
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h1 className="text-base font-bold tracking-tight text-[var(--text-primary)]">
                      {detail.symbol}
                    </h1>
                    <span className="rounded-md bg-[var(--bg-elevated)] px-2 py-0.5 font-mono text-xs font-semibold text-[var(--text-secondary)]">
                      {detail.timeframe}
                    </span>
                    <span className="text-xs text-[var(--text-muted)] tabular-nums">
                      {formatFullTimestamp(detail.timestamp_ms, detail.timestamp_local_iso)}
                    </span>
                    <span className="rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)] tabular-nums">
                      {detail.bars.length} 根 K 线快照
                    </span>
                    {savedKronosForecast && (
                      <span className="inline-flex items-center gap-1 rounded border border-violet-500/35 bg-violet-500/12 px-2 py-0.5 text-[10px] font-medium text-violet-700 tabular-nums dark:text-violet-300">
                        <Activity className="h-3 w-3" />
                        <span>
                          Kronos-{savedKronosForecast.model_size} · +{savedKronosForecast.pred_len} 步
                        </span>
                      </span>
                    )}
                    {detail.is_partial && (
                      <span className="inline-flex items-center gap-1 rounded border border-amber-500/35 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-500 dark:text-amber-400">
                        <AlertTriangle className="h-3 w-3" />
                        <span>
                          部分记录
                          {detail.partial_reason ? ` · ${detail.partial_reason}` : ''}
                        </span>
                      </span>
                    )}
                    {detailLoading && (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-500" />
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[var(--text-muted)]">
                    <span className="max-w-full break-all font-mono">{detail.record_id}.json</span>
                    {detail.htf_text && (
                      <span className="max-w-full truncate sm:max-w-md" title={detail.htf_text}>
                        高周期: {detail.htf_text}
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleToggleDrawer}
                    className={[
                      'hidden items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition xl:inline-flex',
                      drawerOpen
                        ? 'border-sky-500/50 bg-sky-500/15 text-sky-500 dark:text-sky-300'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {drawerOpen ? (
                      <PanelRightClose className="h-3.5 w-3.5" />
                    ) : (
                      <PanelRightOpen className="h-3.5 w-3.5" />
                    )}
                    <span>追问抽屉</span>
                    {detail.followups.length > 0 && (
                      <span className="rounded bg-sky-500/20 px-1.5 py-0.2 text-[10px] font-semibold tabular-nums">
                        {detail.followups.length}
                      </span>
                    )}
                  </button>

                  <Link
                    to={workbenchHref}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-600 transition hover:bg-sky-500/25 dark:text-sky-300"
                  >
                    <span>在工作台打开</span>
                    <ExternalLink className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>

              {/* Chart + optional docked Follow-Up drawer */}
              <div className="flex flex-col gap-3 xl:flex-row xl:items-start">
                <div className="flex min-w-0 flex-1 flex-col gap-3">
                  {/* Chart layer controls + Historical K-line Snapshot Replay */}
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px]">
                      <span className="inline-flex items-center gap-1.5 font-medium text-[var(--text-secondary)]">
                        <Layers className="h-3.5 w-3.5 text-sky-500" />
                        <span>历史 K 线快照回放（冻结分析时刻）</span>
                      </span>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {[
                          { label: 'EMA20', active: showEma20, toggle: () => setShowEma20((v) => !v) },
                          { label: '成交量', active: showVolume, toggle: () => setShowVolume((v) => !v) },
                          {
                            label: '涨跌停',
                            active: showLimitLabels,
                            toggle: () => setShowLimitLabels((v) => !v),
                          },
                          {
                            label: 'K1–K20',
                            active: showBarSeqMarkers,
                            toggle: () => setShowBarSeqMarkers((v) => !v),
                          },
                          {
                            label: '三价 / 支撑阻力',
                            active: showOverlays,
                            toggle: () => setShowOverlays((v) => !v),
                          },
                          ...(savedKronosForecast
                            ? [
                                {
                                  label: 'Kronos 预测叠加',
                                  active: showKronosOverlay,
                                  toggle: () => setShowKronosOverlay((v) => !v),
                                },
                              ]
                            : []),
                        ].map((chip) => (
                          <button
                            key={chip.label}
                            type="button"
                            onClick={chip.toggle}
                            aria-pressed={chip.active}
                            className={[
                              'rounded-md border px-2 py-0.5 text-[11px] font-medium transition',
                              chip.active
                                ? 'border-sky-500/45 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                                : 'border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)] hover:text-[var(--text-primary)]',
                            ].join(' ')}
                          >
                            {chip.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {detail.bars.length > 0 ? (
                      <KlineChart
                        bars={detail.bars}
                        symbol={detail.symbol}
                        timeframe={detail.timeframe}
                        showEma20={showEma20}
                        showVolume={showVolume}
                        showLimitLabels={showLimitLabels}
                        showBarSeqMarkers={showBarSeqMarkers}
                        kronosForecast={savedKronosForecast}
                        showKronosOverlay={showKronosOverlay}
                        priceLines={chartOverlays.priceLines}
                        zones={chartOverlays.zones}
                        height={430}
                      />
                    ) : (
                      <div className="flex flex-col items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-14 text-xs text-[var(--text-muted)]">
                        <AlertTriangle className="h-5 w-5 text-amber-500" />
                        <span>该记录未保存 K 线快照数据（可能为预检或异常中断记录）。</span>
                      </div>
                    )}
                  </div>

                  {/* Saved Kronos probabilistic summary card (replayed verbatim from Record ID snapshot) */}
                  {savedKronosForecast && <KronosSummaryCard forecast={savedKronosForecast} />}

                  {/* Tabbed Replay Inspection Panel */}
                  <div className="overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)]">
                    <div className="flex flex-wrap items-center gap-1 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 px-2.5 pt-2">
                      {(
                        [
                          { id: 'decision', label: '交易决策', icon: Target },
                          {
                            id: 'trace',
                            label: `§1–§14 决策链路 (${detail.analysis.trace.total_nodes})`,
                            icon: GitBranch,
                          },
                          {
                            id: 'followup',
                            label: `追问复盘 (${detail.followups.length})`,
                            icon: MessageSquare,
                          },
                          {
                            id: 'reasoning',
                            label: '原始推理与元信息',
                            icon: Brain,
                          },
                        ] as const
                      ).map(({ id, label, icon: Icon }) => {
                        const isActive = activeTab === id;
                        return (
                          <button
                            key={id}
                            type="button"
                            onClick={() => handleSelectTab(id)}
                            className={[
                              'inline-flex items-center gap-1.5 rounded-t-lg border-b-2 px-3 py-2 text-xs font-medium transition',
                              isActive
                                ? 'border-sky-500 bg-[var(--bg-panel)] text-sky-600 dark:text-sky-300'
                                : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                            ].join(' ')}
                          >
                            <Icon className="h-3.5 w-3.5" />
                            <span>{label}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div className="p-3.5">
                      {activeTab === 'decision' && (
                        <DecisionCard
                          decision={detail.analysis.decision}
                          recordId={detail.record_id}
                          exception={detail.analysis.exception}
                          kronosAlignment={savedKronosAlignment}
                        />
                      )}

                      {activeTab === 'trace' && (
                        <DecisionTraceTimeline trace={detail.analysis.trace} />
                      )}

                      {activeTab === 'followup' && !drawerOpen && (
                        <div className="h-[min(520px,70dvh)]">
                          <FollowupChatDrawer
                            recordId={detail.record_id}
                            symbol={detail.symbol}
                            timeframe={detail.timeframe}
                            turns={detail.followups}
                            onTurnsChange={handleFollowupTurnsChange}
                          />
                        </div>
                      )}

                      {activeTab === 'reasoning' && (
                        <div className="space-y-3 text-xs">
                          {/* Usage & Prompt files summary */}
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                              <div className="text-[10px] text-[var(--text-muted)]">总 Token</div>
                              <div className="mt-0.5 font-semibold text-[var(--text-primary)] tabular-nums">
                                {detail.analysis.usage.total_tokens.toLocaleString()}
                              </div>
                            </div>
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                              <div className="text-[10px] text-[var(--text-muted)]">缓存命中率</div>
                              <div className="mt-0.5 font-semibold text-emerald-500 tabular-nums dark:text-emerald-400">
                                {detail.analysis.usage.cache_hit_rate_pct}%
                              </div>
                            </div>
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                              <div className="text-[10px] text-[var(--text-muted)]">策略路由文件</div>
                              <div className="mt-0.5 truncate font-medium text-[var(--text-primary)]">
                                {detail.analysis.prompt_files.strategy_files_used.join(', ') || '—'}
                              </div>
                            </div>
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                              <div className="text-[10px] text-[var(--text-muted)]">注入经验条数</div>
                              <div className="mt-0.5 font-semibold text-[var(--text-primary)] tabular-nums">
                                {detail.analysis.prompt_files.experience_count}
                              </div>
                            </div>
                          </div>

                          {/* Recorded stage reasoning & JSON outputs */}
                          {detail.analysis.stream_stages.length > 0 ? (
                            detail.analysis.stream_stages.map((st, idx) => (
                              <div
                                key={`${st.stage}:${idx}`}
                                className="space-y-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3"
                              >
                                <div className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                                  <FileCode2 className="h-3.5 w-3.5 text-sky-500" />
                                  <span>{st.title}</span>
                                </div>
                                {st.reasoning && (
                                  <details open className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5">
                                    <summary className="cursor-pointer text-[11px] font-medium text-violet-700 dark:text-violet-400">
                                      思考推理流（{st.reasoning.length} 字）
                                    </summary>
                                    <pre className="mt-2 max-h-64 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-words text-[var(--text-secondary)]">
                                      {st.reasoning}
                                    </pre>
                                  </details>
                                )}
                                {st.content_json && (
                                  <details className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5">
                                    <summary className="cursor-pointer text-[11px] font-medium text-[var(--text-secondary)]">
                                      结构化输出 JSON
                                    </summary>
                                    <pre className="mt-2 max-h-64 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all text-[var(--text-muted)]">
                                      {st.content_json}
                                    </pre>
                                  </details>
                                )}
                              </div>
                            ))
                          ) : (
                            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-8 text-center text-[var(--text-muted)]">
                              该记录未包含阶段推理文本。
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Desktop docked side Follow-Up Chat Drawer (single mounted instance!) */}
                {drawerOpen && (
                  <div className="hidden xl:sticky xl:top-[4.25rem] xl:block xl:h-[calc(100vh-5.5rem)] xl:w-[390px] xl:shrink-0">
                    <FollowupChatDrawer
                      recordId={detail.record_id}
                      symbol={detail.symbol}
                      timeframe={detail.timeframe}
                      turns={detail.followups}
                      onTurnsChange={handleFollowupTurnsChange}
                      onClose={() => setDrawerOpen(false)}
                    />
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
