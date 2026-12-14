import {
  AlertCircle,
  Clock,
  FlaskConical,
  History,
  Loader2,
  Maximize2,
  RefreshCw,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  backtestApi,
  type BacktestJobCreateRequest,
  type BacktestJobDetailResponse,
  type BacktestJobListItem,
  type BacktestProgressSummary,
  type BacktestSignalItem,
  type BacktestStage,
  type BacktestTradeItem,
} from '../api/backtest';
import { ApiError } from '../api/client';
import type { MarketKlineBar, SSEEventFrame } from '../api/types';
import { BacktestCycleAttributionTable, BacktestTradeLedger } from '../components/backtest/BacktestAttributionAndLedger';
import { BacktestConfigPanel } from '../components/backtest/BacktestConfigPanel';
import { BacktestKpiCards } from '../components/backtest/BacktestKpiCards';
import { EquityDrawdownChart } from '../components/backtest/EquityDrawdownChart';
import {
  ENGINE_LABELS_ZH,
  formatShortDateTime,
  formatSignedPercent,
  formatTimestamp,
  matchesSignalFilter,
  type SignalFilterMode,
} from '../components/backtest/formatters';
import { SignalInspectorCard } from '../components/backtest/SignalInspectorCard';
import {
  KlineChart,
  type ChartFocusRange,
  type ChartMarkerItem,
  type PriceLineOverlay,
  type TradePathOverlay,
} from '../components/chart';
import { useAuth } from '../stores/auth';
import { usePreferences } from '../stores/preferences';

const ACTIVE_JOB_STORAGE_KEY = 'pa_web_active_backtest_job';
const MAX_SSE_RETRIES = 4;
const SSE_RETRY_BASE_MS = 800;
const FALLBACK_POLL_INTERVAL_MS = 3000;

const VALID_BACKTEST_STAGES = new Set<BacktestStage>([
  'queued',
  'fetch',
  'simulate',
  'completed',
  'cancelled',
  'failed',
]);

function normalizeBacktestStage(raw: unknown, fallback: BacktestStage = 'simulate'): BacktestStage {
  const s = String(raw ?? '').trim() as BacktestStage;
  return VALID_BACKTEST_STAGES.has(s) ? s : fallback;
}

function hexToRgba(hex: string, alpha: number): string {
  const cleaned = hex.replace('#', '');
  if (cleaned.length !== 6) return hex;
  const r = Number.parseInt(cleaned.slice(0, 2), 16);
  const g = Number.parseInt(cleaned.slice(2, 4), 16);
  const b = Number.parseInt(cleaned.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function statusBadgeMeta(status: string): { label: string; className: string } {
  switch (status) {
    case 'completed':
      return {
        label: '已完成',
        className:
          'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border border-emerald-500/30',
      };
    case 'running':
    case 'queued':
      return {
        label: status === 'queued' ? '排队中' : '回测中',
        className: 'bg-sky-500/15 text-sky-700 dark:text-sky-400 border border-sky-500/30',
      };
    case 'cancelled':
      return {
        label: '已取消',
        className: 'bg-amber-500/15 text-amber-700 dark:text-amber-400 border border-amber-500/30',
      };
    default:
      return {
        label: '失败',
        className: 'bg-red-500/15 text-red-600 dark:text-red-400 border border-red-500/30',
      };
  }
}

export function BacktestPage() {
  const { palette } = usePreferences();
  const { status: authStatus, loading: authLoading } = useAuth();

  const canFetch =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  // History & active job state
  const [jobs, setJobs] = useState<BacktestJobListItem[]>([]);
  const [loadingJobs, setLoadingJobs] = useState<boolean>(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(() => {
    try {
      return window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    } catch {
      return null;
    }
  });
  const [detail, setDetail] = useState<BacktestJobDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [liveProgress, setLiveProgress] = useState<BacktestProgressSummary | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [pageError, setPageError] = useState<string | null>(null);

  // Chart filter & overlay state
  const [signalFilter, setSignalFilter] = useState<SignalFilterMode>('all');
  const [showEma20, setShowEma20] = useState<boolean>(true);
  const [showVolume, setShowVolume] = useState<boolean>(true);
  const [showTradePaths, setShowTradePaths] = useState<boolean>(true);
  const [showLimitLabels, setShowLimitLabels] = useState<boolean>(true);

  // Interactive hover & selection state
  const [hoveredBar, setHoveredBar] = useState<MarketKlineBar | null>(null);
  const [selectedTradeId, setSelectedTradeId] = useState<string | null>(null);
  const [selectedSignalId, setSelectedSignalId] = useState<string | null>(null);
  const [focusRange, setFocusRange] = useState<ChartFocusRange | null>(null);

  const sseAbortRef = useRef<AbortController | null>(null);
  const lastEventIdRef = useRef<number>(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const fallbackPollTimerRef = useRef<number | null>(null);

  const clearStreamTimers = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (fallbackPollTimerRef.current !== null) {
      window.clearInterval(fallbackPollTimerRef.current);
      fallbackPollTimerRef.current = null;
    }
  }, []);

  // Persist active job ID in sessionStorage for seamless refresh recovery
  useEffect(() => {
    try {
      if (activeJobId) {
        window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, activeJobId);
      } else {
        window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
      }
    } catch {
      // ignore storage failure
    }
  }, [activeJobId]);

  const refreshJobList = useCallback(async (signal?: AbortSignal) => {
    setLoadingJobs(true);
    try {
      const res = await backtestApi.listJobs(30, 0, signal);
      setJobs(res.items);
      return res.items;
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return [];
      return [];
    } finally {
      setLoadingJobs(false);
    }
  }, []);

  const loadJobDetail = useCallback(async (jobId: string, signal?: AbortSignal) => {
    setLoadingDetail(true);
    setPageError(null);
    try {
      const data = await backtestApi.getJob(jobId, signal);
      setDetail(data);
      setLiveProgress(data.progress);
      if (data.bars.length >= 2) {
        const firstBar = data.bars[0];
        const lastBar = data.bars[data.bars.length - 1];
        if (firstBar && lastBar) {
          setFocusRange({ from: firstBar.time, to: lastBar.time, nonce: Date.now() });
        }
      }
      if (data.status === 'failed' && data.error?.message) {
        setPageError(data.error.message);
      }
      return data;
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return null;
      if (err instanceof ApiError) {
        setPageError(`${err.message} (${err.code})`);
      } else {
        setPageError('加载回测详情失败，请稍后重试');
      }
      return null;
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  const attachJobStream = useCallback(
    (jobId: string) => {
      clearStreamTimers();
      sseAbortRef.current?.abort();
      const ctrl = new AbortController();
      sseAbortRef.current = ctrl;
      lastEventIdRef.current = 0;

      let retryAttempt = 0;
      let sawTerminal = false;

      const startFallbackPolling = () => {
        if (ctrl.signal.aborted || sawTerminal || fallbackPollTimerRef.current !== null) return;
        fallbackPollTimerRef.current = window.setInterval(() => {
          if (ctrl.signal.aborted || sawTerminal) {
            clearStreamTimers();
            return;
          }
          void loadJobDetail(jobId, ctrl.signal).then((snap) => {
            if (!snap || ctrl.signal.aborted) return;
            if (snap.status !== 'queued' && snap.status !== 'running') {
              sawTerminal = true;
              clearStreamTimers();
              void refreshJobList();
            }
          });
        }, FALLBACK_POLL_INTERVAL_MS);
      };

      const scheduleReconnectOrFallback = () => {
        if (ctrl.signal.aborted || sawTerminal) return;
        void loadJobDetail(jobId, ctrl.signal).then((snap) => {
          if (ctrl.signal.aborted || sawTerminal) return;
          if (snap && snap.status !== 'queued' && snap.status !== 'running') {
            sawTerminal = true;
            clearStreamTimers();
            void refreshJobList();
            return;
          }
          if (retryAttempt < MAX_SSE_RETRIES) {
            const delayMs = SSE_RETRY_BASE_MS * 2 ** retryAttempt;
            retryAttempt += 1;
            reconnectTimerRef.current = window.setTimeout(() => {
              reconnectTimerRef.current = null;
              if (!ctrl.signal.aborted && !sawTerminal) {
                connect();
              }
            }, delayMs);
          } else {
            startFallbackPolling();
          }
        });
      };

      const connect = () => {
        if (ctrl.signal.aborted || sawTerminal) return;
        void backtestApi
          .streamJob(jobId, {
            afterId: lastEventIdRef.current,
            signal: ctrl.signal,
            onEvent: (frame: SSEEventFrame) => {
              if (ctrl.signal.aborted) return;
              if (frame.id > lastEventIdRef.current) {
                lastEventIdRef.current = frame.id;
              }
              retryAttempt = 0;
              const d = frame.data;
              if (frame.event === 'progress') {
                setLiveProgress({
                  stage: normalizeBacktestStage(d.stage, 'simulate'),
                  done: Number(d.done ?? 0),
                  total: Number(d.total ?? 0),
                  current_symbol: String(d.current_symbol ?? ''),
                  current_bar_ts_ms:
                    typeof d.current_bar_ts_ms === 'number' ? d.current_bar_ts_ms : null,
                  cost_cny: Number(d.cost_cny ?? 0),
                  actionable_count: Number(d.actionable_count ?? 0),
                  filled_count: Number(d.filled_count ?? 0),
                  cache_hits: Number(d.cache_hits ?? 0),
                });
              } else if (frame.event === 'item_completed') {
                setLiveProgress((prev) => ({
                  stage: prev?.stage ?? 'simulate',
                  done: Number(d.done ?? prev?.done ?? 0),
                  total: Number(d.total ?? prev?.total ?? 0),
                  current_symbol: prev?.current_symbol ?? '',
                  current_bar_ts_ms: prev?.current_bar_ts_ms ?? null,
                  cost_cny: Number(d.cost_cny ?? prev?.cost_cny ?? 0),
                  actionable_count: Number(d.actionable_count ?? prev?.actionable_count ?? 0),
                  filled_count: Number(d.filled_count ?? prev?.filled_count ?? 0),
                  cache_hits: Number(d.cache_hits ?? prev?.cache_hits ?? 0),
                }));
              } else if (
                frame.event === 'completed' ||
                frame.event === 'cancelled' ||
                frame.event === 'failed'
              ) {
                sawTerminal = true;
                clearStreamTimers();
                if (frame.event === 'failed' && d.error && typeof d.error === 'object') {
                  const msg = (d.error as { message?: string }).message;
                  if (msg) setPageError(msg);
                }
                void loadJobDetail(jobId);
                void refreshJobList();
              }
            },
            onDone: () => {
              if (ctrl.signal.aborted || sawTerminal) return;
              scheduleReconnectOrFallback();
            },
            onError: () => {
              if (ctrl.signal.aborted || sawTerminal) return;
              scheduleReconnectOrFallback();
            },
          })
          .catch(() => {
            // Handled in onError / abort
          });
      };

      connect();
    },
    [clearStreamTimers, loadJobDetail, refreshJobList],
  );

  // Cleanup SSE stream & timers on unmount
  useEffect(() => {
    return () => {
      clearStreamTimers();
      sseAbortRef.current?.abort();
    };
  }, [clearStreamTimers]);

  // Initial history load & active job restoration
  useEffect(() => {
    if (!canFetch) return;
    const ctrl = new AbortController();
    void (async () => {
      const list = await refreshJobList(ctrl.signal);
      const targetId = activeJobId ?? (list[0]?.job_id ?? null);
      if (!targetId) return;
      if (targetId !== activeJobId) {
        setActiveJobId(targetId);
      }
      const loaded = await loadJobDetail(targetId, ctrl.signal);
      if (loaded && (loaded.status === 'queued' || loaded.status === 'running')) {
        attachJobStream(targetId);
      }
    })();
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canFetch]);

  const handleSelectHistoryJob = (jobId: string) => {
    if (jobId === activeJobId && detail?.job_id === jobId) return;
    clearStreamTimers();
    sseAbortRef.current?.abort();
    setActiveJobId(jobId);
    setSelectedTradeId(null);
    setSelectedSignalId(null);
    setFocusRange(null);
    setHoveredBar(null);
    setPageError(null);
    void (async () => {
      const loaded = await loadJobDetail(jobId);
      if (loaded && (loaded.status === 'queued' || loaded.status === 'running')) {
        attachJobStream(jobId);
      }
    })();
  };

  const handleStartBacktest = async (payload: BacktestJobCreateRequest) => {
    setIsSubmitting(true);
    setPageError(null);
    setSelectedTradeId(null);
    setSelectedSignalId(null);
    setFocusRange(null);
    setHoveredBar(null);
    try {
      const created = await backtestApi.createJob(payload);
      setActiveJobId(created.job_id);
      setDetail({
        job_id: created.job_id,
        status: created.status,
        created_at_ms: Date.now(),
        updated_at_ms: Date.now(),
        params: payload as unknown as Record<string, unknown>,
        progress: {
          stage: 'fetch',
          done: 0,
          total: 0,
          current_symbol: payload.symbol,
          current_bar_ts_ms: null,
          cost_cny: 0,
          actionable_count: 0,
          filled_count: 0,
          cache_hits: 0,
        },
        error: null,
        report: null,
        bars: [],
        signals: [],
        trades: [],
        equity_curve: [],
        by_cycle: [],
      });
      setLiveProgress({
        stage: 'fetch',
        done: 0,
        total: 0,
        current_symbol: payload.symbol,
        current_bar_ts_ms: null,
        cost_cny: 0,
        actionable_count: 0,
        filled_count: 0,
        cache_hits: 0,
      });
      attachJobStream(created.job_id);
      void refreshJobList();
    } catch (err) {
      if (err instanceof ApiError) {
        setPageError(`${err.message} (${err.code})`);
      } else {
        setPageError('提交回测任务失败，请检查参数后重试');
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCancelBacktest = async () => {
    if (!activeJobId) return;
    try {
      await backtestApi.cancelJob(activeJobId);
    } catch (err) {
      if (err instanceof ApiError) {
        setPageError(`${err.message} (${err.code})`);
      }
    }
  };

  const isRunning = detail?.status === 'queued' || detail?.status === 'running';
  const bars = detail?.bars ?? [];
  const allSignals = detail?.signals ?? [];
  const allTrades = detail?.trades ?? [];
  const report = detail?.report ?? null;

  // Quick filter counts
  const filterCounts = useMemo(() => {
    return {
      all: allSignals.length,
      high_score_deep: allSignals.filter((s) => matchesSignalFilter(s, 'high_score_deep')).length,
      long_only: allSignals.filter((s) => matchesSignalFilter(s, 'long_only')).length,
      short_only: allSignals.filter((s) => matchesSignalFilter(s, 'short_only')).length,
      filled_only: allSignals.filter((s) => matchesSignalFilter(s, 'filled_only')).length,
    };
  }, [allSignals]);

  const filteredSignals = useMemo(
    () => allSignals.filter((s) => matchesSignalFilter(s, signalFilter)),
    [allSignals, signalFilter],
  );

  const visibleTradeIds = useMemo(() => {
    const ids = new Set<string>();
    for (const s of filteredSignals) {
      if (s.trade_id) ids.add(s.trade_id);
    }
    return ids;
  }, [filteredSignals]);

  const filteredTrades = useMemo(
    () => allTrades.filter((t) => visibleTradeIds.has(t.trade_id)),
    [allTrades, visibleTradeIds],
  );

  const tradesById = useMemo(() => {
    const map = new Map<string, BacktestTradeItem>();
    for (const tr of allTrades) {
      map.set(tr.trade_id, tr);
    }
    return map;
  }, [allTrades]);

  const signalsById = useMemo(() => {
    const map = new Map<string, BacktestSignalItem>();
    for (const s of allSignals) {
      map.set(s.signal_id, s);
    }
    return map;
  }, [allSignals]);

  const selectedTrade = selectedTradeId ? (tradesById.get(selectedTradeId) ?? null) : null;
  const selectedSignal =
    selectedSignalId
      ? (signalsById.get(selectedSignalId) ?? null)
      : selectedTrade
        ? (allSignals.find((s) => s.trade_id === selectedTrade.trade_id) ?? null)
        : null;

  // Match hovered bar against signals or open trades for instant inspection tooltip
  const { hoveredSignal, hoveredTrade } = useMemo(() => {
    if (!hoveredBar) return { hoveredSignal: null, hoveredTrade: null };
    const t = hoveredBar.time;
    const directSig =
      filteredSignals.find((s) => s.decision_time === t || s.entry_time === t || s.exit_time === t) ??
      null;
    if (directSig) {
      const linkedTrade = directSig.trade_id ? (tradesById.get(directSig.trade_id) ?? null) : null;
      return { hoveredSignal: directSig, hoveredTrade: linkedTrade };
    }
    const spanningTrade =
      filteredTrades.find((tr) => t >= tr.entry_time && t <= tr.exit_time) ?? null;
    if (spanningTrade) {
      const linkedSig =
        allSignals.find((s) => s.trade_id === spanningTrade.trade_id) ?? null;
      return { hoveredSignal: linkedSig, hoveredTrade: spanningTrade };
    }
    return { hoveredSignal: null, hoveredTrade: null };
  }, [hoveredBar, filteredSignals, filteredTrades, tradesById, allSignals]);

  // Build ▲多 / ▼空 markers (solid arrow for filled trades, hollow △多 / ▽空 circle for planned/unfilled)
  const chartMarkers = useMemo<ChartMarkerItem[]>(() => {
    const items: ChartMarkerItem[] = [];
    for (const sig of filteredSignals) {
      const isLong = sig.order_direction === '做多';
      const solidColor = isLong ? palette.upColor : palette.downColor;
      if (sig.filled) {
        const markerTime = sig.entry_time ?? sig.decision_time;
        items.push({
          id: sig.signal_id,
          time: markerTime,
          position: isLong ? 'belowBar' : 'aboveBar',
          shape: isLong ? 'arrowUp' : 'arrowDown',
          color: solidColor,
          size: selectedTradeId && sig.trade_id === selectedTradeId ? 2 : 1.5,
          text: isLong ? '▲多' : '▼空',
        });
      } else {
        items.push({
          id: sig.signal_id,
          time: sig.decision_time,
          position: isLong ? 'belowBar' : 'aboveBar',
          shape: 'circle',
          color: hexToRgba(solidColor, 0.55),
          size: 1,
          text: isLong ? '△多' : '▽空',
        });
      }
    }

    if (selectedTrade) {
      items.push({
        id: `exit-${selectedTrade.trade_id}`,
        time: selectedTrade.exit_time,
        position: selectedTrade.order_direction === '做多' ? 'aboveBar' : 'belowBar',
        shape: 'square',
        color: '#38bdf8',
        size: 1.5,
        text: '×平',
      });
    }
    return items;
  }, [filteredSignals, palette, selectedTrade, selectedTradeId]);

  // Build dashed entry-to-exit trade paths
  const tradePaths = useMemo<TradePathOverlay[]>(() => {
    if (!showTradePaths) return [];
    return filteredTrades.map((tr) => ({
      id: tr.trade_id,
      entryTime: tr.entry_time,
      entryPrice: tr.entry_price,
      exitTime: tr.exit_time,
      exitPrice: tr.exit_price,
      profitable: tr.net_pnl > 0,
      highlighted: tr.trade_id === selectedTradeId,
      color:
        tr.trade_id === selectedTradeId
          ? '#38bdf8'
          : hexToRgba(tr.net_pnl > 0 ? palette.upColor : palette.downColor, 0.8),
    }));
  }, [filteredTrades, showTradePaths, selectedTradeId, palette]);

  // Overlay Entry / Stop / TP1 / TP2 / Exit price lines for currently selected trade or signal
  const activePriceLines = useMemo<PriceLineOverlay[]>(() => {
    const lines: PriceLineOverlay[] = [];
    if (selectedTrade) {
      lines.push(
        {
          id: 'bt-entry',
          price: selectedTrade.entry_price,
          title: '入场 Entry',
          color: '#38bdf8',
          lineStyle: 'solid',
          lineWidth: 2,
        },
        {
          id: 'bt-stop',
          price: selectedTrade.stop_loss_price,
          title: '止损 SL',
          color: palette.downColor,
          lineStyle: 'dashed',
          lineWidth: 1,
        },
        {
          id: 'bt-tp1',
          price: selectedTrade.take_profit_price,
          title: 'TP1',
          color: palette.upColor,
          lineStyle: 'dashed',
          lineWidth: 1,
        },
        {
          id: 'bt-exit',
          price: selectedTrade.exit_price,
          title: '平仓 Exit',
          color: '#f59e0b',
          lineStyle: 'dotted',
          lineWidth: 2,
        },
      );
      if (selectedTrade.take_profit_price_2 !== null) {
        lines.push({
          id: 'bt-tp2',
          price: selectedTrade.take_profit_price_2,
          title: 'TP2',
          color: palette.upColor,
          lineStyle: 'dotted',
          lineWidth: 1,
        });
      }
      return lines;
    }

    if (selectedSignal) {
      if (selectedSignal.entry_price !== null) {
        lines.push({
          id: 'sig-entry',
          price: selectedSignal.entry_price,
          title: '计划入场',
          color: '#38bdf8',
          lineStyle: 'dashed',
          lineWidth: 1,
        });
      }
      if (selectedSignal.stop_loss_price !== null) {
        lines.push({
          id: 'sig-stop',
          price: selectedSignal.stop_loss_price,
          title: '止损 SL',
          color: palette.downColor,
          lineStyle: 'dashed',
          lineWidth: 1,
        });
      }
      if (selectedSignal.take_profit_price !== null) {
        lines.push({
          id: 'sig-tp1',
          price: selectedSignal.take_profit_price,
          title: 'TP1',
          color: palette.upColor,
          lineStyle: 'dashed',
          lineWidth: 1,
        });
      }
    }
    return lines;
  }, [selectedTrade, selectedSignal, palette]);

  const zoomToBarIndices = useCallback(
    (startIdx: number, endIdx: number) => {
      if (bars.length === 0) return;
      const fromIdx = Math.max(0, startIdx - 12);
      const toIdx = Math.min(bars.length - 1, endIdx + 14);
      const fromBar = bars[fromIdx];
      const toBar = bars[toIdx];
      if (fromBar && toBar) {
        setFocusRange({ from: fromBar.time, to: toBar.time, nonce: Date.now() });
      }
    },
    [bars],
  );

  const handleSelectTrade = useCallback(
    (trade: BacktestTradeItem) => {
      setSelectedTradeId(trade.trade_id);
      const linkedSig = allSignals.find((s) => s.trade_id === trade.trade_id);
      setSelectedSignalId(linkedSig?.signal_id ?? null);
      zoomToBarIndices(
        Math.min(trade.decision_bar_index, trade.entry_bar_index),
        trade.exit_bar_index,
      );
    },
    [allSignals, zoomToBarIndices],
  );

  const handleSelectSignal = useCallback(
    (sig: BacktestSignalItem) => {
      setSelectedSignalId(sig.signal_id);
      if (sig.trade_id) {
        const linked = tradesById.get(sig.trade_id);
        if (linked) {
          setSelectedTradeId(linked.trade_id);
          zoomToBarIndices(
            Math.min(linked.decision_bar_index, linked.entry_bar_index),
            linked.exit_bar_index,
          );
          return;
        }
      }
      setSelectedTradeId(null);
      zoomToBarIndices(sig.bar_index, sig.bar_index + 5);
    },
    [tradesById, zoomToBarIndices],
  );

  const handleResetZoom = () => {
    setSelectedTradeId(null);
    setSelectedSignalId(null);
    if (bars.length >= 2) {
      const first = bars[0]!;
      const last = bars[bars.length - 1]!;
      setFocusRange({ from: first.time, to: last.time, nonce: Date.now() });
    }
  };

  const progressPct =
    liveProgress && liveProgress.total > 0
      ? Math.min(100, Math.round((liveProgress.done / liveProgress.total) * 100))
      : 0;

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1600px] flex-col gap-4">
      {/* Header & Recent Backtest Jobs History Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
            <FlaskConical className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <h1 className="text-base font-bold text-[var(--text-primary)]">
              历史回测可视化实验室
            </h1>
            <p className="text-xs text-[var(--text-muted)]">
              滚动切片零未来函数 · A 股 T+1 / 涨跌停仿真 · 多空信号标注与归因分析
            </p>
          </div>
        </div>

        {/* History Switcher */}
        <div className="flex w-full min-w-0 items-center gap-2 sm:w-auto">
          <div className="flex min-w-0 flex-1 items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs sm:flex-initial">
            <History className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
            <select
              value={activeJobId ?? ''}
              onChange={(e) => {
                if (e.target.value) handleSelectHistoryJob(e.target.value);
              }}
              aria-label="历史回测任务切换"
              className="w-full min-w-0 bg-transparent text-xs text-[var(--text-primary)] focus:outline-none sm:max-w-sm"
            >
              {jobs.length === 0 ? (
                <option value="">暂无历史回测记录</option>
              ) : (
                jobs.map((job) => {
                  const sym = String(job.summary.symbol ?? job.params.symbol ?? '—');
                  const tf = String(job.summary.timeframe ?? job.params.timeframe ?? '1d');
                  const eng = String(job.summary.engine ?? job.params.engine ?? 'prefilter');
                  const ret =
                    typeof job.summary.total_return_pct === 'number'
                      ? ` · ${formatSignedPercent(job.summary.total_return_pct, 1)}`
                      : '';
                  const tradesCnt =
                    typeof job.summary.filled_trades === 'number'
                      ? ` · ${job.summary.filled_trades}笔`
                      : '';
                  return (
                    <option
                      key={job.job_id}
                      value={job.job_id}
                      className="bg-[var(--bg-panel)] text-[var(--text-primary)]"
                    >
                      {sym} ({tf} / {eng}){tradesCnt}
                      {ret} [{statusBadgeMeta(job.status).label}] {formatShortDateTime(job.created_at_ms)}
                    </option>
                  );
                })
              )}
            </select>
          </div>

          <button
            type="button"
            onClick={() => void refreshJobList()}
            disabled={loadingJobs}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] transition hover:border-sky-500/50 hover:text-[var(--text-primary)]"
            title="刷新历史任务列表"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingJobs ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Parameter Form */}
      <BacktestConfigPanel
        canFetchMarket={canFetch}
        isRunning={isRunning}
        isSubmitting={isSubmitting}
        onSubmit={(payload) => void handleStartBacktest(payload)}
        onCancel={() => void handleCancelBacktest()}
      />

      {/* Error Banner */}
      {pageError && (
        <div className="flex items-center gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-3 text-xs text-red-600 dark:text-red-400">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span className="min-w-0 break-words">{pageError}</span>
        </div>
      )}

      {/* Live SSE Progress Banner */}
      {isRunning && liveProgress && (
        <section className="rounded-xl border border-sky-500/35 bg-sky-500/10 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-medium text-sky-700 dark:text-sky-400">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>
                {liveProgress.stage === 'fetch'
                  ? `正在拉取 ${liveProgress.current_symbol} 历史已收盘 K 线…`
                  : `正在防未来函数滚动评估 ${liveProgress.current_symbol} (${liveProgress.done} / ${liveProgress.total || '?'})`}
              </span>
              {liveProgress.current_bar_ts_ms && (
                <span className="inline-flex items-center gap-1 text-[11px] text-[var(--text-secondary)]">
                  <Clock className="h-3 w-3" />
                  {formatTimestamp(liveProgress.current_bar_ts_ms)}
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-secondary)] tabular-nums">
              <span>有效信号：{liveProgress.actionable_count}</span>
              <span>已成交：{liveProgress.filled_count}</span>
              <span>缓存命中：{liveProgress.cache_hits}</span>
              <span>实耗：¥{liveProgress.cost_cny.toFixed(4)}</span>
            </div>
          </div>

          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
            <div
              className="h-full rounded-full bg-sky-500 transition-all duration-200"
              style={{ width: `${liveProgress.total > 0 ? progressPct : 12}%` }}
            />
          </div>
        </section>
      )}

      {/* Main Results Workspace */}
      {detail && report ? (
        <>
          {/* KPI Summary Cards */}
          <BacktestKpiCards report={report} />

          {/* Annotated K-Line + EMA20 Chart Section */}
          <section className="flex flex-col gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5">
            {/* Toolbar: Quick Filters + Layer Switches */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              {/* Quick Filter Pills */}
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-[11px] font-medium text-[var(--text-muted)]">
                  信号筛选：
                </span>
                {(
                  [
                    { id: 'all', label: '全部', count: filterCounts.all },
                    { id: 'high_score_deep', label: '高分精析', count: filterCounts.high_score_deep },
                    { id: 'long_only', label: '仅做多', count: filterCounts.long_only },
                    { id: 'short_only', label: '仅做空', count: filterCounts.short_only },
                    { id: 'filled_only', label: '仅已成交', count: filterCounts.filled_only },
                  ] as const
                ).map((pill) => (
                  <button
                    key={pill.id}
                    type="button"
                    onClick={() => setSignalFilter(pill.id)}
                    className={[
                      'rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition tabular-nums',
                      signalFilter === pill.id
                        ? 'border-sky-500 bg-sky-600 text-white shadow-sm'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {pill.label} ({pill.count})
                  </button>
                ))}
              </div>

              {/* Layer Toggles & Zoom Reset */}
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                {[
                  { label: 'EMA20', active: showEma20, toggle: () => setShowEma20((v) => !v) },
                  { label: '成交量', active: showVolume, toggle: () => setShowVolume((v) => !v) },
                  {
                    label: '虚线交易路径',
                    active: showTradePaths,
                    toggle: () => setShowTradePaths((v) => !v),
                  },
                  {
                    label: '涨跌停',
                    active: showLimitLabels,
                    toggle: () => setShowLimitLabels((v) => !v),
                  },
                ].map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={item.toggle}
                    className={[
                      'rounded-md border px-2 py-0.5 font-medium transition',
                      item.active
                        ? 'border-sky-500/40 bg-sky-500/15 text-sky-500 dark:text-sky-300'
                        : 'border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {item.label}
                  </button>
                ))}

                <button
                  type="button"
                  onClick={handleResetZoom}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <Maximize2 className="h-3 w-3" />
                  <span>重置视图</span>
                </button>
              </div>
            </div>

            {/* K-Line Chart */}
            <div className="relative">
              <KlineChart
                bars={bars}
                symbol={report.symbol}
                displayName={report.display_name}
                timeframe={report.timeframe}
                showEma20={showEma20}
                showVolume={showVolume}
                showLimitLabels={showLimitLabels && report.source === 'ashare'}
                markers={chartMarkers}
                tradePaths={tradePaths}
                priceLines={activePriceLines}
                focusRange={focusRange}
                height={470}
                onCrosshairBarChange={setHoveredBar}
              />
              {loadingDetail && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-xl bg-[var(--bg-panel)]/60">
                  <Loader2 className="h-5 w-5 animate-spin text-sky-500" />
                </div>
              )}
            </div>

            {/* Marker Legend & Meta */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
              <div className="flex flex-wrap items-center gap-3">
                <span className={palette.upTextClass}>▲多 实心 = 已成交做多</span>
                <span className={palette.downTextClass}>▼空 实心 = 已成交做空</span>
                <span className="opacity-75">△多 / ▽空 空心 = 计划挂单 / 未成交过期</span>
                <span>┄┄ 虚线 = 入场至平仓路径（点击明细行高亮定位）</span>
              </div>
              <div className="tabular-nums">
                {ENGINE_LABELS_ZH[report.engine]} · {report.market_rule === 'ashare' ? 'A股规则' : '通用规则'} ·{' '}
                {report.long_only ? '仅做多' : '多空双向'} · {formatTimestamp(report.start_ts_ms, report.timeframe)} ~{' '}
                {formatTimestamp(report.end_ts_ms, report.timeframe)}
              </div>
            </div>

            {/* Live Hover / Locked Signal Inspection Panel */}
            <SignalInspectorCard
              timeframe={report.timeframe}
              hoveredSignal={hoveredSignal}
              hoveredTrade={hoveredTrade}
              selectedSignal={selectedSignal}
              selectedTrade={selectedTrade}
              onClearSelection={() => {
                setSelectedTradeId(null);
                setSelectedSignalId(null);
              }}
            />
          </section>

          {/* Analytics Row: Equity/Drawdown Curve + Cycle Attribution */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-7">
              <EquityDrawdownChart
                points={detail.equity_curve}
                initialEquity={report.initial_equity}
                timeframe={report.timeframe}
                height={260}
              />
            </div>
            <div className="min-w-0 lg:col-span-5">
              <BacktestCycleAttributionTable byCycle={detail.by_cycle} />
            </div>
          </div>

          {/* Interactive Trade Ledger & All Signals + CSV / Markdown / JSON Export */}
          <BacktestTradeLedger
            jobId={detail.job_id}
            timeframe={report.timeframe}
            trades={filteredTrades}
            signals={filteredSignals}
            selectedTradeId={selectedTradeId}
            selectedSignalId={selectedSignalId}
            onSelectTrade={handleSelectTrade}
            onSelectSignal={handleSelectSignal}
          />
        </>
      ) : !isRunning ? (
        <section className="rounded-xl border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] p-10 text-center">
          <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
            <FlaskConical className="h-6 w-6" />
          </div>
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            {detail?.status === 'cancelled'
              ? '该回测任务已取消'
              : detail?.status === 'failed'
                ? '回测任务执行失败'
                : '配置上方参数并启动一次零未来函数历史回测'}
          </h2>
          <p className="mx-auto mt-1.5 max-w-lg text-xs leading-relaxed text-[var(--text-muted)]">
            推荐先选择 <strong>Prefilter (0 Token)</strong> 瞬时验证 K 线多空标记、A 股 T+1/涨跌停规则与净值曲线；
            再切换至 <strong>Fast 单阶段 AI</strong> 或 <strong>Deep 两阶段 AI</strong>（自动隔离历史经验库并支持决策缓存复用与预算熔断）。
          </p>
        </section>
      ) : null}
    </div>
  );
}
