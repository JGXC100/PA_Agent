import {
  AlertCircle,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Coins,
  Download,
  ExternalLink,
  Filter,
  Loader2,
  Play,
  Radar,
  RefreshCw,
  RotateCcw,
  Search,
  Square,
  Zap,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import { Link } from 'react-router-dom';

import { ApiError } from '../api/client';
import {
  cancelScannerJob,
  createScannerJob,
  getScannerExportUrl,
  getScannerJob,
  listScannerJobs,
  subscribeScannerStream,
  type DecisionStance,
  type JobStatus,
  type PricingPreset,
  type ScanMode,
  type ScanTargetType,
  type ScannerExportFormat,
  type ScannerFunnelItem,
  type ScannerJobCreateRequest,
  type ScannerJobDetailResponse,
  type ScannerJobHeader,
  type ScannerLiveProgress,
  type ScannerSortField,
  type ScannerStage,
  type SortDirection,
} from '../api/scanner';
import type { WebSourceKind } from '../api/types';
import { useAuth } from '../stores/auth';
import { usePreferences } from '../stores/preferences';

const ACTIVE_JOB_STORAGE_KEY = 'pa_web_scanner_active_job_id';
const PAGE_SIZE = 50;

const MODE_OPTIONS: Array<{ value: ScanMode; label: string; desc: string }> = [
  { value: 'funnel', label: '完整漏斗 (Funnel)', desc: '预筛 → 快扫 → 精析三层转化' },
  { value: 'fast', label: '单阶段快扫 (Fast)', desc: '单次 AI 请求快速打分筛选' },
  { value: 'deep', label: '两阶段精析 (Deep)', desc: '完整 Stage 1 + Stage 2 决策' },
  { value: 'prefilter', label: '零 Token 预筛', desc: '本地确定性结构筛选，0 费用' },
];

const SOURCE_OPTIONS: Array<{ value: WebSourceKind; label: string; timeframes: string[] }> = [
  {
    value: 'ashare',
    label: 'A股专属 (ashare)',
    timeframes: ['15m', '30m', '1h', '4h', '1d', '1w'],
  },
  {
    value: 'tradingview',
    label: 'TradingView',
    timeframes: ['15m', '1h', '4h', '1d', '1w'],
  },
  {
    value: 'akshare',
    label: 'AkShare (仅1h/4h/1d)',
    timeframes: ['1h', '4h', '1d'],
  },
];

const PRICING_OPTIONS: Array<{ value: PricingPreset; label: string }> = [
  { value: 'deepseek_flash_offpeak', label: 'DeepSeek Flash 错峰 (¥0.02/1/4)' },
  { value: 'deepseek_flash_std', label: 'DeepSeek Flash 标准 (¥0.04/2/8)' },
  { value: 'deepseek_pro_offpeak', label: 'DeepSeek Pro 错峰 (¥0.15/4.5/13.5)' },
  { value: 'deepseek_pro_std', label: 'DeepSeek Pro 标准 (¥0.30/9/27)' },
];

const STANCE_OPTIONS: Array<{ value: DecisionStance; label: string }> = [
  { value: 'conservative', label: '保守 (conservative)' },
  { value: 'balanced', label: '均衡 (balanced)' },
  { value: 'aggressive', label: '进取 (aggressive)' },
  { value: 'extreme_aggressive', label: '激进 (extreme_aggressive)' },
];

const CYCLE_ZH: Record<string, string> = {
  spike: '尖峰',
  micro_channel: '微通道',
  tight_channel: '窄通道',
  normal_channel: '常规通道',
  broad_channel: '宽幅通道',
  trending_tr: '趋势区间',
  trading_range: '震荡区间',
  extreme_tr: '极端铁丝网',
  unknown: '未知',
};

const STAGE_LABEL: Record<string, string> = {
  queued: '排队中',
  fetch: '拉取行情',
  prefilter: '零Token预筛',
  fast: '单阶段快扫',
  deep: '两阶段精析',
};

interface StreamActivityEntry {
  id: number;
  stage: string;
  symbol: string;
  name: string;
  note: string;
  fromCache: boolean;
  isError: boolean;
}

function readStoredJobId(): string {
  try {
    return window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY)?.trim() ?? '';
  } catch {
    return '';
  }
}

function writeStoredJobId(jobId: string): void {
  try {
    if (jobId) {
      window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, jobId);
    } else {
      window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    }
  } catch {
    // Ignore sessionStorage restrictions
  }
}

const MAX_SSE_RETRIES = 4;
const SSE_RETRY_BASE_MS = 800;
const FALLBACK_POLL_INTERVAL_MS = 3000;

const VALID_SCANNER_STAGES = new Set<ScannerStage>([
  'queued',
  'fetch',
  'prefilter',
  'fast',
  'deep',
  'completed',
  'cancelled',
  'failed',
]);

function normalizeScannerStage(raw: unknown, fallback: ScannerStage = 'fetch'): ScannerStage {
  const s = String(raw ?? '').trim() as ScannerStage;
  return VALID_SCANNER_STAGES.has(s) ? s : fallback;
}

function isRunningStatus(status: JobStatus | undefined): boolean {
  return status === 'queued' || status === 'running';
}

function formatTimeShort(tsMs: number | null | undefined): string {
  if (!tsMs) return '—';
  const dt = new Date(tsMs);
  if (Number.isNaN(dt.getTime())) return '—';
  return dt.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function formatPrice(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  if (Math.abs(val) >= 1000) return val.toFixed(2);
  if (Math.abs(val) >= 1) return val.toFixed(2);
  return val.toFixed(4);
}

function formatTokens(val: number | undefined): string {
  const n = val ?? 0;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function statusBadgeMeta(status: JobStatus): { label: string; cls: string } {
  switch (status) {
    case 'running':
      return {
        label: '扫描中',
        cls: 'border-sky-500/40 bg-sky-500/15 text-sky-600 dark:text-sky-300',
      };
    case 'queued':
      return {
        label: '排队中',
        cls: 'border-amber-500/40 bg-amber-500/15 text-amber-600 dark:text-amber-300',
      };
    case 'completed':
      return {
        label: '已完成',
        cls: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
      };
    case 'cancelled':
      return {
        label: '已取消',
        cls: 'border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300',
      };
    case 'failed':
      return {
        label: '失败',
        cls: 'border-red-500/40 bg-red-500/15 text-red-600 dark:text-red-300',
      };
  }
}

function parseSymbolInput(raw: string): string[] {
  const parts = raw
    .split(/[\s,;，；]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return Array.from(new Set(parts));
}

function mapSourceForWorkbench(source: WebSourceKind | undefined): WebSourceKind {
  return source === 'tradingview' ? 'tradingview' : 'ashare';
}

export function ScannerPage() {
  const { palette } = usePreferences();
  const { status: authStatus, loading: authLoading } = useAuth();
  const canCallApi =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  // ── Job config form state ──────────────────────────────────────────────────
  const [configOpen, setConfigOpen] = useState<boolean>(true);
  const [targetType, setTargetType] = useState<ScanTargetType>('symbols');
  const [symbolSingle, setSymbolSingle] = useState<string>('600519');
  const [symbolsText, setSymbolsText] = useState<string>('600519, 000858, 300750, 300725, 000001');
  const [source, setSource] = useState<WebSourceKind>('ashare');
  const [timeframe, setTimeframe] = useState<string>('1d');
  const [mode, setMode] = useState<ScanMode>('funnel');
  const [decisionStance, setDecisionStance] = useState<DecisionStance>('balanced');
  const [longOnly, setLongOnly] = useState<boolean>(true);
  const [excludeSt, setExcludeSt] = useState<boolean>(true);
  const [minAvgAmountWan, setMinAvgAmountWan] = useState<string>('0');
  const [topDeep, setTopDeep] = useState<string>('100');
  const [minDeepScore, setMinDeepScore] = useState<string>('65');
  const [concurrency, setConcurrency] = useState<string>('4');
  const [maxBudgetCny, setMaxBudgetCny] = useState<string>('');
  const [pricingPreset, setPricingPreset] = useState<PricingPreset>('deepseek_flash_offpeak');
  const [saveRecords, setSaveRecords] = useState<boolean>(false);
  const [universeLimit, setUniverseLimit] = useState<string>('');
  const [resumeJobId, setResumeJobId] = useState<string>('');

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [formError, setFormError] = useState<string | null>(null);

  // ── Job list, selected job & live SSE state ────────────────────────────────
  const [jobs, setJobs] = useState<ScannerJobHeader[]>([]);
  const [loadingJobs, setLoadingJobs] = useState<boolean>(false);
  const [selectedJobId, setSelectedJobId] = useState<string>(readStoredJobId);
  const [activeDetail, setActiveDetail] = useState<ScannerJobDetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [liveProgress, setLiveProgress] = useState<ScannerLiveProgress | null>(null);
  const [streamConnected, setStreamConnected] = useState<boolean>(false);
  const [recentActivity, setRecentActivity] = useState<StreamActivityEntry[]>([]);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [resuming, setResuming] = useState<boolean>(false);

  // ── Result table filter / sort / pagination state ──────────────────────────
  const [filterQuery, setFilterQuery] = useState<string>('');
  const [debouncedQuery, setDebouncedQuery] = useState<string>('');
  const [filterDirection, setFilterDirection] = useState<string>('all');
  const [filterAction, setFilterAction] = useState<string>('all');
  const [filterOrderType, setFilterOrderType] = useState<string>('all');
  const [filterMinScore, setFilterMinScore] = useState<string>('');
  const [sortBy, setSortBy] = useState<ScannerSortField>('rank');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');
  const [pageOffset, setPageOffset] = useState<number>(0);

  const lastLiveRefreshRef = useRef<number>(0);
  const lastEventIdRef = useRef<number>(0);
  const fetchJobDetailRef = useRef<
    ((jobId: string, signal?: AbortSignal, silent?: boolean) => Promise<void>) | null
  >(null);
  const fetchJobListRef = useRef<((signal?: AbortSignal) => Promise<void>) | null>(null);
  const activeSourceMeta = useMemo(
    () => SOURCE_OPTIONS.find((s) => s.value === source) ?? SOURCE_OPTIONS[0]!,
    [source],
  );

  // Debounce search text
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQuery(filterQuery.trim());
      setPageOffset(0);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [filterQuery]);

  // Persist selectedJobId to sessionStorage
  useEffect(() => {
    writeStoredJobId(selectedJobId);
  }, [selectedJobId]);

  const parsedMinScore = useMemo(() => {
    const trimmed = filterMinScore.trim();
    if (!trimmed) return null;
    const n = Number.parseInt(trimmed, 10);
    if (Number.isNaN(n)) return null;
    return Math.max(0, Math.min(100, n));
  }, [filterMinScore]);

  const fetchJobList = useCallback(
    async (signal?: AbortSignal) => {
      if (!canCallApi) return;
      setLoadingJobs(true);
      try {
        const res = await listScannerJobs({ limit: 30, offset: 0 }, signal);
        setJobs(res.jobs);
        setSelectedJobId((prev) => {
          if (prev && res.jobs.some((j) => j.job_id === prev)) {
            return prev;
          }
          if (!prev && res.jobs.length > 0) {
            return res.jobs[0]!.job_id;
          }
          return prev;
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
      } finally {
        setLoadingJobs(false);
      }
    },
    [canCallApi],
  );

  const fetchJobDetail = useCallback(
    async (jobId: string, signal?: AbortSignal, silent = false) => {
      if (!canCallApi || !jobId) return;
      if (!silent) {
        setLoadingDetail(true);
        setDetailError(null);
      }
      try {
        const detail = await getScannerJob(
          jobId,
          {
            q: debouncedQuery,
            direction: filterDirection,
            action: filterAction,
            order_type: filterOrderType,
            min_score: parsedMinScore,
            sort_by: sortBy,
            sort_dir: sortDir,
            limit: PAGE_SIZE,
            offset: pageOffset,
          },
          signal,
        );
        setActiveDetail(detail);
        if (detail.progress) {
          setLiveProgress(detail.progress);
        }
        setJobs((prev) => {
          const exists = prev.some((j) => j.job_id === detail.job_id);
          if (!exists) return [detail, ...prev];
          return prev.map((j) => (j.job_id === detail.job_id ? { ...j, ...detail } : j));
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError && err.status === 404) {
          setSelectedJobId('');
          setActiveDetail(null);
          return;
        }
        if (!silent) {
          setDetailError(
            err instanceof ApiError ? `${err.message} (${err.code})` : '加载批扫任务详情失败',
          );
        }
      } finally {
        if (!silent) {
          setLoadingDetail(false);
        }
      }
    },
    [
      canCallApi,
      debouncedQuery,
      filterDirection,
      filterAction,
      filterOrderType,
      parsedMinScore,
      sortBy,
      sortDir,
      pageOffset,
    ],
  );

  // Initial load of recent scanner jobs from SQLite
  useEffect(() => {
    if (!canCallApi) return;
    const ctrl = new AbortController();
    void fetchJobList(ctrl.signal);
    return () => ctrl.abort();
  }, [canCallApi, fetchJobList]);

  // Reload active job detail when selected job or filters/sort/page change
  useEffect(() => {
    if (!canCallApi || !selectedJobId) return;
    const ctrl = new AbortController();
    void fetchJobDetail(selectedJobId, ctrl.signal);
    return () => ctrl.abort();
  }, [canCallApi, selectedJobId, fetchJobDetail]);

  // Keep latest fetch callbacks in refs so live SSE stream never tears down on filter changes
  useEffect(() => {
    fetchJobDetailRef.current = fetchJobDetail;
  }, [fetchJobDetail]);

  useEffect(() => {
    fetchJobListRef.current = fetchJobList;
  }, [fetchJobList]);

  // Reset SSE cursor when switching active job
  useEffect(() => {
    lastEventIdRef.current = 0;
  }, [selectedJobId]);

  // Subscribe to SSE stream whenever the active job is running / queued
  const activeStatus = activeDetail?.job_id === selectedJobId ? activeDetail.status : undefined;
  const shouldStream = Boolean(canCallApi && selectedJobId && isRunningStatus(activeStatus));

  useEffect(() => {
    if (!shouldStream || !selectedJobId) {
      setStreamConnected(false);
      return;
    }

    const ctrl = new AbortController();
    let active = true;
    let sawTerminal = false;
    let retryAttempt = 0;
    let reconnectTimer: number | null = null;
    let fallbackPollTimer: number | null = null;

    const clearTimers = () => {
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (fallbackPollTimer !== null) {
        window.clearInterval(fallbackPollTimer);
        fallbackPollTimer = null;
      }
    };

    const startFallbackPolling = () => {
      if (!active || ctrl.signal.aborted || sawTerminal || fallbackPollTimer !== null) return;
      fallbackPollTimer = window.setInterval(() => {
        if (!active || ctrl.signal.aborted || sawTerminal) {
          clearTimers();
          return;
        }
        void getScannerJob(selectedJobId, { limit: 1, offset: 0 }, ctrl.signal)
          .then((snap) => {
            if (!active || ctrl.signal.aborted) return;
            if (!isRunningStatus(snap.status)) {
              sawTerminal = true;
              clearTimers();
              setStreamConnected(false);
              void fetchJobDetailRef.current?.(selectedJobId, undefined, true);
              void fetchJobListRef.current?.();
            } else {
              void fetchJobDetailRef.current?.(selectedJobId, undefined, true);
            }
          })
          .catch(() => {
            // Keep polling on transient snapshot error until terminal or unmount
          });
      }, FALLBACK_POLL_INTERVAL_MS);
    };

    const scheduleReconnectOrFallback = () => {
      if (!active || ctrl.signal.aborted || sawTerminal) return;
      setStreamConnected(false);
      void getScannerJob(selectedJobId, { limit: 1, offset: 0 }, ctrl.signal)
        .then((snap) => {
          if (!active || ctrl.signal.aborted || sawTerminal) return;
          if (!isRunningStatus(snap.status)) {
            sawTerminal = true;
            clearTimers();
            void fetchJobDetailRef.current?.(selectedJobId, undefined, true);
            void fetchJobListRef.current?.();
            return;
          }
          if (retryAttempt < MAX_SSE_RETRIES) {
            const delayMs = SSE_RETRY_BASE_MS * 2 ** retryAttempt;
            retryAttempt += 1;
            reconnectTimer = window.setTimeout(() => {
              reconnectTimer = null;
              if (active && !ctrl.signal.aborted && !sawTerminal) {
                connect();
              }
            }, delayMs);
          } else {
            startFallbackPolling();
          }
        })
        .catch(() => {
          if (!active || ctrl.signal.aborted || sawTerminal) return;
          if (retryAttempt < MAX_SSE_RETRIES) {
            const delayMs = SSE_RETRY_BASE_MS * 2 ** retryAttempt;
            retryAttempt += 1;
            reconnectTimer = window.setTimeout(() => {
              reconnectTimer = null;
              if (active && !ctrl.signal.aborted && !sawTerminal) {
                connect();
              }
            }, delayMs);
          } else {
            startFallbackPolling();
          }
        });
    };

    const connect = () => {
      if (!active || ctrl.signal.aborted || sawTerminal) return;
      setStreamConnected(true);

      void subscribeScannerStream(selectedJobId, {
        afterId: lastEventIdRef.current,
        signal: ctrl.signal,
        onEvent: (frame) => {
          if (!active) return;
          if (frame.id > lastEventIdRef.current) {
            lastEventIdRef.current = frame.id;
          }
          retryAttempt = 0;
          setStreamConnected(true);
          const data = frame.data;

          if (frame.event === 'progress') {
            const p: ScannerLiveProgress = {
              stage: normalizeScannerStage(data.stage, 'fetch'),
              done: Number(data.done ?? 0),
              total: Number(data.total ?? 0),
              current_symbol: String(data.current_symbol ?? ''),
              cost_cny: Number(data.cost_cny ?? 0),
              actionable_count: Number(data.actionable_count ?? 0),
              total_tokens: Number(data.total_tokens ?? 0),
              prompt_tokens: Number(data.prompt_tokens ?? 0),
              cached_prompt_tokens: Number(data.cached_prompt_tokens ?? 0),
              completion_tokens: Number(data.completion_tokens ?? 0),
              total_symbols: Number(data.total_symbols ?? 0),
              fetched_count: Number(data.fetched_count ?? 0),
              fetch_error_count: Number(data.fetch_error_count ?? 0),
              prefilter_passed: Number(data.prefilter_passed ?? 0),
              fast_scanned: Number(data.fast_scanned ?? 0),
              fast_from_cache: Number(data.fast_from_cache ?? 0),
              deep_analyzed: Number(data.deep_analyzed ?? 0),
              deep_from_cache: Number(data.deep_from_cache ?? 0),
            };
            setLiveProgress(p);
            setActiveDetail((prev) => {
              if (!prev || prev.job_id !== selectedJobId) return prev;
              return {
                ...prev,
                status: 'running',
                progress: p,
                summary: {
                  ...prev.summary,
                  total_symbols: p.total_symbols ?? prev.summary.total_symbols,
                  fetched_count: p.fetched_count ?? prev.summary.fetched_count,
                  fetch_error_count: p.fetch_error_count ?? prev.summary.fetch_error_count,
                  prefilter_passed: p.prefilter_passed ?? prev.summary.prefilter_passed,
                  fast_scanned: p.fast_scanned ?? prev.summary.fast_scanned,
                  fast_from_cache: p.fast_from_cache ?? prev.summary.fast_from_cache,
                  deep_analyzed: p.deep_analyzed ?? prev.summary.deep_analyzed,
                  deep_from_cache: p.deep_from_cache ?? prev.summary.deep_from_cache,
                  deep_actionable_orders: p.actionable_count,
                  total_prompt_tokens: p.prompt_tokens ?? prev.summary.total_prompt_tokens,
                  total_cached_prompt_tokens:
                    p.cached_prompt_tokens ?? prev.summary.total_cached_prompt_tokens,
                  total_completion_tokens:
                    p.completion_tokens ?? prev.summary.total_completion_tokens,
                  total_tokens: p.total_tokens,
                  total_cost_cny: p.cost_cny,
                },
              };
            });
          } else if (frame.event === 'item_completed') {
            const sym = String(data.symbol ?? '');
            const stage = String(data.stage ?? '');
            const name = String(data.name ?? '');
            const fromCache = Boolean(data.from_cache);
            const fetchError = String(data.fetch_error ?? '');
            const fastObj = (data.fast as Record<string, unknown> | undefined) ?? undefined;
            const deepObj = (data.deep as Record<string, unknown> | undefined) ?? undefined;
            const preObj = (data.prefilter as Record<string, unknown> | undefined) ?? undefined;

            let note = '';
            let isError = false;
            if (fetchError) {
              note = `拉取失败: ${fetchError}`;
              isError = true;
            } else if (deepObj) {
              const errStr = String(deepObj.error ?? '');
              if (errStr) {
                note = `精析异常: ${errStr}`;
                isError = true;
              } else {
                note = `精析 ${String(deepObj.order_type ?? '不下单')} ${String(
                  deepObj.order_direction ?? '',
                )}`;
              }
            } else if (fastObj) {
              const errStr = String(fastObj.error ?? '');
              if (errStr) {
                note = `快扫异常: ${errStr}`;
                isError = true;
              } else {
                note = `快扫 ${String(fastObj.action ?? '')} (${String(fastObj.score ?? 0)}分)`;
              }
            } else if (preObj) {
              note = preObj.passed
                ? `预筛通过 (${String(preObj.score ?? 0)}分)`
                : `预筛淘汰 (${String(preObj.reject_reason ?? '')})`;
            }

            setRecentActivity((prev) => [
              {
                id: frame.id || Date.now(),
                stage,
                symbol: sym,
                name,
                note,
                fromCache,
                isError,
              },
              ...prev.slice(0, 11),
            ]);

            const now = Date.now();
            if (now - lastLiveRefreshRef.current > 1200) {
              lastLiveRefreshRef.current = now;
              void fetchJobDetailRef.current?.(selectedJobId, undefined, true);
            }
          } else if (
            frame.event === 'completed' ||
            frame.event === 'cancelled' ||
            frame.event === 'failed'
          ) {
            sawTerminal = true;
            clearTimers();
            setStreamConnected(false);
            void fetchJobDetailRef.current?.(selectedJobId, undefined, true);
            void fetchJobListRef.current?.();
          }
        },
        onDone: () => {
          if (!active || ctrl.signal.aborted || sawTerminal) return;
          scheduleReconnectOrFallback();
        },
        onError: () => {
          if (!active || ctrl.signal.aborted || sawTerminal) return;
          scheduleReconnectOrFallback();
        },
      }).catch(() => {
        if (active && !ctrl.signal.aborted && !sawTerminal) {
          setStreamConnected(false);
        }
      });
    };

    connect();

    return () => {
      active = false;
      clearTimers();
      ctrl.abort();
    };
  }, [shouldStream, selectedJobId]);

  const handleSourceChange = (next: WebSourceKind) => {
    setSource(next);
    const meta = SOURCE_OPTIONS.find((s) => s.value === next);
    if (meta && !meta.timeframes.includes(timeframe)) {
      setTimeframe(meta.timeframes.includes('1d') ? '1d' : (meta.timeframes[0] ?? '1d'));
    }
  };

  const handleSelectResumePreset = (priorJobId: string) => {
    setResumeJobId(priorJobId);
    if (!priorJobId) return;
    const prior = jobs.find((j) => j.job_id === priorJobId);
    if (!prior?.params) return;
    const p = prior.params;
    if (p.target_type) setTargetType(p.target_type);
    if (Array.isArray(p.symbols) && p.symbols.length > 0) {
      if (p.target_type === 'symbol') {
        setSymbolSingle(p.symbols[0] ?? '');
      } else {
        setSymbolsText(p.symbols.join(', '));
      }
    }
    if (p.source) setSource(p.source);
    if (p.timeframe) setTimeframe(p.timeframe);
    if (p.mode) setMode(p.mode);
    if (p.decision_stance) setDecisionStance(p.decision_stance);
    if (typeof p.long_only === 'boolean') setLongOnly(p.long_only);
    if (typeof p.exclude_st === 'boolean') setExcludeSt(p.exclude_st);
    if (typeof p.min_avg_amount_5d === 'number') {
      setMinAvgAmountWan(String(Math.round(p.min_avg_amount_5d / 10_000)));
    }
    if (typeof p.top_deep === 'number') setTopDeep(String(p.top_deep));
    if (typeof p.min_deep_score === 'number') setMinDeepScore(String(p.min_deep_score));
    if (typeof p.concurrency === 'number') setConcurrency(String(p.concurrency));
    setMaxBudgetCny(p.max_budget_cny ? String(p.max_budget_cny) : '');
    if (p.pricing_preset) setPricingPreset(p.pricing_preset);
    if (typeof p.save_records === 'boolean') setSaveRecords(p.save_records);
    setUniverseLimit(p.limit ? String(p.limit) : '');
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);

    let parsedSymbols: string[] = [];
    if (targetType === 'symbol') {
      const s = symbolSingle.trim();
      if (!s) {
        setFormError('请输入单个标的代码（如 300725 或 600519）。');
        return;
      }
      parsedSymbols = [s];
    } else if (targetType === 'symbols') {
      parsedSymbols = parseSymbolInput(symbolsText);
      if (parsedSymbols.length === 0) {
        setFormError('请至少输入一个标的代码（支持逗号、空格或换行分隔）。');
        return;
      }
    }

    const minAmountWanNum = Number.parseFloat(minAvgAmountWan.trim() || '0');
    const minAmountRaw =
      Number.isFinite(minAmountWanNum) && minAmountWanNum > 0 ? minAmountWanNum * 10_000 : 0;

    const budgetTrimmed = maxBudgetCny.trim();
    const parsedBudget = budgetTrimmed ? Number.parseFloat(budgetTrimmed) : null;
    if (parsedBudget !== null && (!Number.isFinite(parsedBudget) || parsedBudget <= 0)) {
      setFormError('预算上限必须为大于 0 的人民币数值，留空表示不限。');
      return;
    }

    const limitTrimmed = universeLimit.trim();
    const parsedLimit =
      targetType === 'ashare_universe' && limitTrimmed
        ? Number.parseInt(limitTrimmed, 10)
        : null;

    const payload: ScannerJobCreateRequest = {
      target_type: targetType,
      symbols: parsedSymbols,
      source,
      timeframe,
      mode,
      decision_stance: decisionStance,
      long_only: longOnly,
      exclude_st: excludeSt,
      min_avg_amount_5d: minAmountRaw,
      top_deep: Math.max(0, Number.parseInt(topDeep, 10) || 100),
      min_deep_score: Math.max(0, Math.min(100, Number.parseInt(minDeepScore, 10) || 65)),
      concurrency: Math.max(1, Math.min(32, Number.parseInt(concurrency, 10) || 4)),
      max_budget_cny: parsedBudget,
      pricing_preset: pricingPreset,
      save_records: saveRecords,
      limit: parsedLimit && parsedLimit > 0 ? parsedLimit : null,
      resume_job_id: resumeJobId || null,
    };

    setSubmitting(true);
    try {
      const created = await createScannerJob(payload);
      setRecentActivity([]);
      setLiveProgress(null);
      setPageOffset(0);
      setSelectedJobId(created.job_id);
      setResumeJobId('');
      await fetchJobList();
      await fetchJobDetail(created.job_id);
    } catch (err) {
      if (err instanceof ApiError) {
        setFormError(`${err.message} (${err.code})`);
      } else {
        setFormError('提交批扫任务失败，请检查服务端状态。');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelActive = async () => {
    if (!activeDetail) return;
    setCancelling(true);
    try {
      await cancelScannerJob(activeDetail.job_id);
      await fetchJobDetail(activeDetail.job_id, undefined, true);
      await fetchJobList();
    } catch (err) {
      setDetailError(
        err instanceof ApiError ? `${err.message} (${err.code})` : '取消任务请求失败',
      );
    } finally {
      setCancelling(false);
    }
  };

  const handleQuickResume = async (priorJobId: string) => {
    setResuming(true);
    setDetailError(null);
    try {
      const created = await createScannerJob({ resume_job_id: priorJobId });
      setRecentActivity([]);
      setLiveProgress(null);
      setPageOffset(0);
      setSelectedJobId(created.job_id);
      await fetchJobList();
      await fetchJobDetail(created.job_id);
    } catch (err) {
      setDetailError(
        err instanceof ApiError ? `${err.message} (${err.code})` : '发起断点续扫失败',
      );
    } finally {
      setResuming(false);
    }
  };

  const handleSelectJob = (jobId: string) => {
    if (jobId === selectedJobId) return;
    setSelectedJobId(jobId);
    setRecentActivity([]);
    setLiveProgress(null);
    setPageOffset(0);
  };

  const handleResetFilters = () => {
    setFilterQuery('');
    setDebouncedQuery('');
    setFilterDirection('all');
    setFilterAction('all');
    setFilterOrderType('all');
    setFilterMinScore('');
    setSortBy('rank');
    setSortDir('desc');
    setPageOffset(0);
  };

  const resumableJobs = useMemo(
    () => jobs.filter((j) => !isRunningStatus(j.status) && j.summary?.can_resume),
    [jobs],
  );

  // Derived funnel metrics for active job banner
  const activeSummary = activeDetail?.summary;
  const activeMaxBudget = activeDetail?.params?.max_budget_cny ?? null;
  const budgetPct =
    activeSummary && activeMaxBudget && activeMaxBudget > 0
      ? Math.min(100, (activeSummary.total_cost_cny / activeMaxBudget) * 100)
      : null;

  const cacheHitRate = useMemo(() => {
    if (!activeSummary || activeSummary.total_prompt_tokens <= 0) return null;
    return (activeSummary.total_cached_prompt_tokens / activeSummary.total_prompt_tokens) * 100;
  }, [activeSummary]);

  const funnelStages = useMemo(() => {
    if (!activeSummary) return [];
    const total = Math.max(0, activeSummary.total_symbols);
    const pct = (n: number) => (total > 0 ? `${((n / total) * 100).toFixed(0)}%` : '—');
    const currentStage = isRunningStatus(activeDetail?.status)
      ? (liveProgress?.stage ?? 'fetch')
      : '';
    return [
      {
        key: 'fetch',
        label: '1. 行情拉取',
        count: activeSummary.fetched_count,
        sub:
          activeSummary.fetch_error_count && activeSummary.fetch_error_count > 0
            ? `总 ${total} · 失败 ${activeSummary.fetch_error_count}`
            : `共 ${total} 标的`,
        ratio: pct(activeSummary.fetched_count),
        active: currentStage === 'fetch',
      },
      {
        key: 'prefilter',
        label: '2. 零Token预筛',
        count: activeSummary.prefilter_passed,
        sub: `通过率 ${pct(activeSummary.prefilter_passed)}`,
        ratio: pct(activeSummary.prefilter_passed),
        active: currentStage === 'prefilter',
      },
      {
        key: 'fast',
        label: '3. 单阶段快扫',
        count: activeSummary.fast_scanned,
        sub:
          activeSummary.fast_from_cache > 0
            ? `缓存复用 ${activeSummary.fast_from_cache}`
            : '单次 AI 筛选',
        ratio: pct(activeSummary.fast_scanned),
        active: currentStage === 'fast',
      },
      {
        key: 'deep',
        label: '4. 两阶段精析',
        count: activeSummary.deep_analyzed,
        sub:
          activeSummary.deep_from_cache > 0
            ? `缓存复用 ${activeSummary.deep_from_cache}`
            : 'Stage 1 + Stage 2',
        ratio: pct(activeSummary.deep_analyzed),
        active: currentStage === 'deep',
      },
      {
        key: 'actionable',
        label: '5. 可执行下单',
        count: activeSummary.deep_actionable_orders,
        sub: '限价 / 突破 / 市价',
        ratio:
          activeSummary.deep_analyzed > 0
            ? `${((activeSummary.deep_actionable_orders / activeSummary.deep_analyzed) * 100).toFixed(0)}%`
            : '—',
        active: false,
        highlight: activeSummary.deep_actionable_orders > 0,
      },
    ];
  }, [activeSummary, activeDetail?.status, liveProgress?.stage]);

  const workbenchSource = mapSourceForWorkbench(
    activeSummary?.source ?? activeDetail?.params?.source,
  );

  const stageProgressPct =
    liveProgress && liveProgress.total > 0
      ? Math.min(100, Math.round((liveProgress.done / liveProgress.total) * 100))
      : 0;

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1600px] flex-col gap-4">
      {/* Page title & recent SQLite jobs switcher */}
      <section className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
              <Radar className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold text-[var(--text-primary)]">
                全市场漏斗批扫控制台
              </h1>
              <p className="text-xs text-[var(--text-muted)]">
                零 Token 预筛 → 单阶段快扫 → 两阶段精析 · 实时 SSE 进度、CNY 预算熔断与断点续扫
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setConfigOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-sky-500/50"
            >
              {configOpen ? (
                <>
                  <ChevronUp className="h-3.5 w-3.5" />
                  <span>收起配置</span>
                </>
              ) : (
                <>
                  <ChevronDown className="h-3.5 w-3.5" />
                  <span>新建扫描任务</span>
                </>
              )}
            </button>
            <button
              type="button"
              disabled={loadingJobs}
              onClick={() => void fetchJobList()}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingJobs ? 'animate-spin' : ''}`} />
              <span>刷新历史</span>
            </button>
          </div>
        </div>

        {/* Recent jobs switcher bar */}
        {jobs.length > 0 && (
          <div className="mt-3 flex items-center gap-2 overflow-x-auto border-t border-[var(--border-subtle)] pt-3">
            <span className="shrink-0 text-[11px] font-medium text-[var(--text-muted)]">
              近期任务 ({jobs.length})：
            </span>
            {jobs.map((job) => {
              const selected = job.job_id === selectedJobId;
              const badge = statusBadgeMeta(job.status);
              return (
                <button
                  key={job.job_id}
                  type="button"
                  onClick={() => handleSelectJob(job.job_id)}
                  className={[
                    'flex shrink-0 items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition',
                    selected
                      ? 'border-sky-500 bg-sky-500/12 text-[var(--text-primary)] shadow-sm'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-sky-500/40 hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  <span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${badge.cls}`}>
                    {badge.label}
                  </span>
                  <span className="font-mono text-[11px] font-medium">
                    {job.summary?.mode ?? job.params?.mode ?? 'funnel'}/{job.summary?.timeframe ?? job.params?.timeframe ?? '1d'}
                  </span>
                  <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
                    {job.summary?.total_symbols ?? 0}股 · 可下单{' '}
                    {job.summary?.deep_actionable_orders ?? 0} · ¥
                    {(job.summary?.total_cost_cny ?? 0).toFixed(3)}
                  </span>
                  <span className="hidden text-[10px] text-[var(--text-muted)] sm:inline">
                    {formatTimeShort(job.created_at_ms)}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Scanner configuration form */}
      {configOpen && (
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4"
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">任务参数配置</h2>
            {resumableJobs.length > 0 && (
              <div className="flex w-full min-w-0 flex-wrap items-center gap-2 text-xs sm:w-auto">
                <label
                  htmlFor="scanner-resume-select"
                  className="shrink-0 text-[var(--text-muted)]"
                >
                  断点续扫：
                </label>
                <select
                  id="scanner-resume-select"
                  value={resumeJobId}
                  onChange={(e) => handleSelectResumePreset(e.target.value)}
                  className="max-w-full min-w-0 flex-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none sm:flex-initial"
                >
                  <option value="">新建全新任务</option>
                  {resumableJobs.map((j) => (
                    <option key={j.job_id} value={j.job_id}>
                      {j.job_id} ({j.summary?.mode}/{j.summary?.timeframe} ·{' '}
                      {formatTimeShort(j.created_at_ms)})
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Target selection */}
            <div className="space-y-2.5 lg:col-span-5">
              <div>
                <div className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
                  扫描标的来源
                </div>
                <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1">
                  {(
                    [
                      { value: 'symbol', label: '单股' },
                      { value: 'symbols', label: '自定义列表' },
                      { value: 'ashare_universe', label: '全市场 A 股' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setTargetType(opt.value)}
                      className={[
                        'rounded-md px-2 py-1.5 text-xs font-medium transition',
                        targetType === opt.value
                          ? 'bg-sky-600 text-white shadow-sm'
                          : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                      ].join(' ')}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {targetType === 'symbol' && (
                <div>
                  <label
                    htmlFor="scanner-single-symbol"
                    className="mb-1 block text-xs text-[var(--text-muted)]"
                  >
                    标的代码
                  </label>
                  <input
                    id="scanner-single-symbol"
                    type="text"
                    value={symbolSingle}
                    onChange={(e) => setSymbolSingle(e.target.value)}
                    placeholder="如 300725 / 600519 / XAUUSD"
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                  />
                </div>
              )}

              {targetType === 'symbols' && (
                <div>
                  <label
                    htmlFor="scanner-symbols-list"
                    className="mb-1 block text-xs text-[var(--text-muted)]"
                  >
                    标的列表（逗号、空格或换行分隔，当前 {parseSymbolInput(symbolsText).length} 只）
                  </label>
                  <textarea
                    id="scanner-symbols-list"
                    rows={3}
                    value={symbolsText}
                    onChange={(e) => setSymbolsText(e.target.value)}
                    placeholder="600519, 000858, 300750, 300725"
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                  />
                </div>
              )}

              {targetType === 'ashare_universe' && (
                <div className="space-y-2 rounded-lg border border-sky-500/30 bg-sky-500/8 p-3 text-xs">
                  <div className="font-medium text-sky-600 dark:text-sky-300">
                    全市场 A 股实时股票池（约 5,000+ 只）
                  </div>
                  <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                    建议搭配「完整漏斗」模式 + 最小 5 日成交额 + 人民币预算上限，并可随时取消与断点续扫。
                  </p>
                  <div className="flex items-center gap-2">
                    <label
                      htmlFor="scanner-universe-limit"
                      className="text-[11px] text-[var(--text-muted)]"
                    >
                      可选前 N 只试扫：
                    </label>
                    <input
                      id="scanner-universe-limit"
                      type="number"
                      min={1}
                      value={universeLimit}
                      onChange={(e) => setUniverseLimit(e.target.value)}
                      placeholder="留空 = 全市场"
                      className="w-32 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                    />
                  </div>
                </div>
              )}

              {/* Toggle switches */}
              <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-[var(--text-secondary)]">
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={longOnly}
                    onChange={(e) => setLongOnly(e.target.checked)}
                    className="rounded border-[var(--border-subtle)] accent-sky-600"
                  />
                  <span>仅做多 (long_only)</span>
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={excludeSt}
                    onChange={(e) => setExcludeSt(e.target.checked)}
                    className="rounded border-[var(--border-subtle)] accent-sky-600"
                  />
                  <span>剔除 ST/退市</span>
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={saveRecords}
                    onChange={(e) => setSaveRecords(e.target.checked)}
                    className="rounded border-[var(--border-subtle)] accent-sky-600"
                  />
                  <span>精析写入历史复盘库</span>
                </label>
              </div>
            </div>

            {/* Core scan parameters */}
            <div className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-3 lg:col-span-7">
              <div>
                <label
                  htmlFor="scanner-source"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  数据源
                </label>
                <select
                  id="scanner-source"
                  value={source}
                  onChange={(e) => handleSourceChange(e.target.value as WebSourceKind)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                >
                  {SOURCE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="scanner-tf"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  周期
                </label>
                <select
                  id="scanner-tf"
                  value={timeframe}
                  onChange={(e) => setTimeframe(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                >
                  {activeSourceMeta.timeframes.map((tf) => (
                    <option key={tf} value={tf}>
                      {tf}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="scanner-mode"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  扫描模式
                </label>
                <select
                  id="scanner-mode"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as ScanMode)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                >
                  {MODE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="scanner-min-amount"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  最小5日均成交额 (万元)
                </label>
                <input
                  id="scanner-min-amount"
                  type="number"
                  min={0}
                  step={100}
                  value={minAvgAmountWan}
                  onChange={(e) => setMinAvgAmountWan(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="scanner-top-deep"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  精析上限 (top_deep)
                </label>
                <input
                  id="scanner-top-deep"
                  type="number"
                  min={0}
                  max={5000}
                  value={topDeep}
                  onChange={(e) => setTopDeep(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="scanner-min-deep-score"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  入精析最低分 (0-100)
                </label>
                <input
                  id="scanner-min-deep-score"
                  type="number"
                  min={0}
                  max={100}
                  value={minDeepScore}
                  onChange={(e) => setMinDeepScore(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="scanner-concurrency"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  快扫并发数 (1-32)
                </label>
                <input
                  id="scanner-concurrency"
                  type="number"
                  min={1}
                  max={32}
                  value={concurrency}
                  onChange={(e) => setConcurrency(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="scanner-budget"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  预算熔断上限 (¥ CNY)
                </label>
                <input
                  id="scanner-budget"
                  type="number"
                  min={0.01}
                  step={0.5}
                  value={maxBudgetCny}
                  onChange={(e) => setMaxBudgetCny(e.target.value)}
                  placeholder="留空 = 不限"
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="scanner-pricing"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  计费档位
                </label>
                <select
                  id="scanner-pricing"
                  value={pricingPreset}
                  onChange={(e) => setPricingPreset(e.target.value as PricingPreset)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                >
                  {PRICING_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="col-span-2 sm:col-span-2">
                <label
                  htmlFor="scanner-stance"
                  className="mb-1 block text-xs text-[var(--text-muted)]"
                >
                  决策档位
                </label>
                <select
                  id="scanner-stance"
                  value={decisionStance}
                  onChange={(e) => setDecisionStance(e.target.value as DecisionStance)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
                >
                  {STANCE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="col-span-2 flex items-end sm:col-span-1">
                <button
                  type="submit"
                  disabled={submitting || !canCallApi}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {submitting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : resumeJobId ? (
                    <RotateCcw className="h-3.5 w-3.5" />
                  ) : (
                    <Play className="h-3.5 w-3.5" />
                  )}
                  <span>{resumeJobId ? '从断点续扫' : '启动批扫'}</span>
                </button>
              </div>
            </div>
          </div>

          {formError && (
            <div className="mt-3 flex items-center gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-500 dark:text-red-400">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{formError}</span>
            </div>
          )}
        </form>
      )}

      {/* Active job live funnel progress banner & cost/token meter */}
      {activeDetail && activeSummary && (
        <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                  statusBadgeMeta(activeDetail.status).cls
                }`}
              >
                {isRunningStatus(activeDetail.status) && (
                  <Loader2 className="h-3 w-3 animate-spin" />
                )}
                <span>{statusBadgeMeta(activeDetail.status).label}</span>
              </span>

              <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                {activeDetail.job_id}
              </span>
              <span className="rounded bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)]">
                {activeSummary.mode} · {activeSummary.source} · {activeSummary.timeframe}
              </span>
              {activeSummary.budget_stopped && (
                <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-600 dark:text-amber-300">
                  <AlertTriangle className="h-3 w-3" />
                  <span>已触发预算熔断</span>
                </span>
              )}
              {activeSummary.interrupted && (
                <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-600 dark:text-amber-300">
                  服务重启中断（可断点续扫）
                </span>
              )}
              {streamConnected && (
                <span className="inline-flex items-center gap-1 text-[11px] text-emerald-600 dark:text-emerald-400">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
                  <span>SSE 实时流</span>
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {isRunningStatus(activeDetail.status) ? (
                <button
                  type="button"
                  disabled={cancelling}
                  onClick={() => void handleCancelActive()}
                  className="flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/12 px-3 py-1.5 text-xs font-semibold text-red-600 transition hover:bg-red-500/20 disabled:opacity-50 dark:text-red-300"
                >
                  {cancelling ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Square className="h-3.5 w-3.5" />
                  )}
                  <span>取消并保留断点</span>
                </button>
              ) : (
                activeSummary.can_resume && (
                  <button
                    type="button"
                    disabled={resuming}
                    onClick={() => void handleQuickResume(activeDetail.job_id)}
                    className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-600 transition hover:bg-sky-500/25 disabled:opacity-50 dark:text-sky-300"
                  >
                    {resuming ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RotateCcw className="h-3.5 w-3.5" />
                    )}
                    <span>断点续扫（跳过已完成）</span>
                  </button>
                )
              )}

              <button
                type="button"
                disabled={loadingDetail}
                onClick={() => void fetchJobDetail(activeDetail.job_id)}
                className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingDetail ? 'animate-spin' : ''}`} />
                <span>刷新</span>
              </button>
            </div>
          </div>

          {activeDetail.error?.message && (
            <div className="mt-3 flex items-center gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-500 dark:text-red-400">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>任务失败：{activeDetail.error.message}</span>
            </div>
          )}

          {/* 5-stage visual funnel */}
          <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-5">
            {funnelStages.map((st) => (
              <div
                key={st.key}
                className={[
                  'rounded-xl border px-3 py-2.5 transition',
                  st.highlight
                    ? 'border-emerald-500/45 bg-emerald-500/10'
                    : st.active
                      ? 'border-sky-500/60 bg-sky-500/10'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65',
                ].join(' ')}
              >
                <div className="flex items-center justify-between gap-1 text-[11px] text-[var(--text-muted)]">
                  <span>{st.label}</span>
                  <span className="font-mono tabular-nums">{st.ratio}</span>
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span
                    className={`text-xl font-bold tabular-nums ${
                      st.highlight
                        ? 'text-emerald-600 dark:text-emerald-300'
                        : 'text-[var(--text-primary)]'
                    }`}
                  >
                    {st.count}
                  </span>
                  {st.active && (
                    <span className="text-[10px] font-medium text-sky-500">进行中…</span>
                  )}
                </div>
                <div className="mt-0.5 truncate text-[11px] text-[var(--text-muted)]">{st.sub}</div>
              </div>
            ))}
          </div>

          {/* Live progress bar + CNY cost & token meter */}
          <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-12">
            {/* Stage progress bar */}
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 p-3 lg:col-span-6">
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-1.5 font-medium text-[var(--text-primary)]">
                  <Zap className="h-3.5 w-3.5 text-sky-500" />
                  <span>
                    {isRunningStatus(activeDetail.status) && liveProgress
                      ? `当前阶段：${STAGE_LABEL[liveProgress.stage] ?? liveProgress.stage}`
                      : `任务创建于 ${formatTimeShort(activeDetail.created_at_ms)}`}
                  </span>
                </div>
                <span className="font-mono text-[11px] text-[var(--text-secondary)] tabular-nums">
                  {isRunningStatus(activeDetail.status) && liveProgress
                    ? `${liveProgress.done} / ${liveProgress.total} (${stageProgressPct}%)`
                    : `更新于 ${formatTimeShort(activeDetail.updated_at_ms)}`}
                </span>
              </div>

              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    activeDetail.status === 'failed'
                      ? 'bg-red-500'
                      : activeDetail.status === 'cancelled'
                        ? 'bg-amber-500'
                        : activeDetail.status === 'completed'
                          ? 'bg-emerald-500'
                          : 'bg-sky-500'
                  }`}
                  style={{
                    width: `${
                      activeDetail.status === 'completed'
                        ? 100
                        : isRunningStatus(activeDetail.status)
                          ? Math.max(4, stageProgressPct)
                          : activeSummary.total_symbols > 0
                            ? Math.min(
                                100,
                                Math.round(
                                  (activeSummary.fetched_count / activeSummary.total_symbols) * 100,
                                ),
                              )
                            : 0
                    }%`,
                  }}
                />
              </div>

              <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                <span className="truncate font-mono">
                  {isRunningStatus(activeDetail.status) && liveProgress?.current_symbol
                    ? `正在处理：${liveProgress.current_symbol}`
                    : activeDetail.params?.resume_job_id
                      ? `续扫自：${activeDetail.params.resume_job_id}`
                      : '断点文件自动持久化于 logs/scanner/'}
                </span>
                <span className="shrink-0">
                  {activeDetail.params?.long_only ? '仅做多' : '多空双向'} · 并发{' '}
                  {activeDetail.params?.concurrency ?? 4}
                </span>
              </div>
            </div>

            {/* Live CNY spend & Token meter */}
            <div className="grid grid-cols-1 gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 p-3 sm:grid-cols-2 lg:col-span-6">
              <div>
                <div className="flex items-center gap-1 text-[11px] text-[var(--text-muted)]">
                  <Coins className="h-3.5 w-3.5 text-amber-500" />
                  <span>实时估算费用 (CNY)</span>
                </div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-lg font-bold text-[var(--text-primary)] tabular-nums">
                    ¥{(activeSummary.total_cost_cny ?? 0).toFixed(4)}
                  </span>
                  {activeMaxBudget !== null && (
                    <span className="text-[11px] text-[var(--text-muted)] tabular-nums">
                      / ¥{activeMaxBudget.toFixed(2)}
                    </span>
                  )}
                </div>
                {budgetPct !== null ? (
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
                    <div
                      className={`h-full rounded-full transition-all ${
                        budgetPct >= 90 ? 'bg-red-500' : budgetPct >= 65 ? 'bg-amber-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${budgetPct}%` }}
                    />
                  </div>
                ) : (
                  <div className="mt-1 text-[11px] text-[var(--text-muted)]">
                    档位：{activeDetail.params?.pricing_preset ?? 'deepseek_flash_offpeak'}
                  </div>
                )}
              </div>

              <div>
                <div className="text-[11px] text-[var(--text-muted)]">实耗 Token 与缓存命中</div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-lg font-bold text-[var(--text-primary)] tabular-nums">
                    {formatTokens(activeSummary.total_tokens)}
                  </span>
                  {cacheHitRate !== null && (
                    <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-600 tabular-nums dark:text-emerald-300">
                      Hit {cacheHitRate.toFixed(1)}%
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
                  In {formatTokens(activeSummary.total_prompt_tokens)} (Hit{' '}
                  {formatTokens(activeSummary.total_cached_prompt_tokens)}) · Out{' '}
                  {formatTokens(activeSummary.total_completion_tokens)}
                </div>
              </div>
            </div>
          </div>

          {/* Live stream feed while running */}
          {recentActivity.length > 0 && isRunningStatus(activeDetail.status) && (
            <div className="mt-3 flex items-center gap-2 overflow-x-auto border-t border-[var(--border-subtle)] pt-2.5 text-[11px]">
              <span className="shrink-0 text-[var(--text-muted)]">实时动态：</span>
              {recentActivity.slice(0, 6).map((act) => (
                <span
                  key={`${act.id}-${act.symbol}`}
                  className={[
                    'shrink-0 rounded-md border px-2 py-0.5 font-mono',
                    act.isError
                      ? 'border-red-500/35 bg-red-500/10 text-red-500 dark:text-red-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]',
                  ].join(' ')}
                >
                  {act.symbol}
                  {act.name ? ` ${act.name}` : ''} · {act.note}
                  {act.fromCache ? ' [缓存]' : ''}
                </span>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Results table section */}
      <section className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            <Filter className="h-4 w-4 text-sky-500" />
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">扫描结果筛选表</h2>
            {activeDetail && (
              <span className="rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px] text-[var(--text-muted)] tabular-nums">
                匹配 {activeDetail.filtered_items} / 共 {activeDetail.total_items} 条
              </span>
            )}
          </div>

          {/* Export downloads */}
          {activeDetail && (
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  { fmt: 'csv', label: 'CSV' },
                  { fmt: 'md', label: 'Markdown' },
                  { fmt: 'json', label: 'JSON' },
                ] as Array<{ fmt: ScannerExportFormat; label: string }>
              ).map(({ fmt, label }) => (
                <a
                  key={fmt}
                  href={getScannerExportUrl(activeDetail.job_id, fmt)}
                  download
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-sky-500/50 hover:text-[var(--text-primary)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </a>
              ))}
            </div>
          )}
        </div>

        {/* Filter & sort controls */}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <div className="relative w-full min-w-0 sm:min-w-[160px] sm:max-w-xs sm:flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="text"
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              placeholder="搜索代码或名称…"
              aria-label="搜索结果代码或名称"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-1.5 pr-3 pl-8 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            />
          </div>

          <select
            value={filterDirection}
            onChange={(e) => {
              setFilterDirection(e.target.value);
              setPageOffset(0);
            }}
            aria-label="按方向筛选"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            <option value="all">全部方向</option>
            <option value="做多">做多 / Bullish</option>
            <option value="做空">做空 / Bearish</option>
            <option value="neutral">中性 / 震荡</option>
          </select>

          <select
            value={filterAction}
            onChange={(e) => {
              setFilterAction(e.target.value);
              setPageOffset(0);
            }}
            aria-label="按快扫动作筛选"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            <option value="all">全部动作</option>
            <option value="actionable">高优 / 可执行</option>
            <option value="deep_dive">快扫: deep_dive</option>
            <option value="watch">快扫: watch</option>
            <option value="skip">快扫: skip</option>
            <option value="passed">预筛通过</option>
            <option value="rejected">预筛淘汰</option>
            <option value="fetch_error">拉取失败</option>
          </select>

          <select
            value={filterOrderType}
            onChange={(e) => {
              setFilterOrderType(e.target.value);
              setPageOffset(0);
            }}
            aria-label="按下单类型筛选"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            <option value="all">全部订单类型</option>
            <option value="actionable">仅可下单</option>
            <option value="限价单">限价单</option>
            <option value="突破单">突破单</option>
            <option value="市价单">市价单</option>
            <option value="不下单">不下单</option>
          </select>

          <input
            type="number"
            min={0}
            max={100}
            value={filterMinScore}
            onChange={(e) => {
              setFilterMinScore(e.target.value);
              setPageOffset(0);
            }}
            placeholder="最低分"
            aria-label="最低分筛选"
            className="w-24 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
          />

          <div className="flex flex-wrap items-center gap-1.5 sm:ml-auto">
            <select
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value as ScannerSortField);
                setPageOffset(0);
              }}
              aria-label="排序字段"
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            >
              <option value="rank">综合排序</option>
              <option value="score">综合分</option>
              <option value="deep_confidence">精析信心分</option>
              <option value="fast_score">快扫分</option>
              <option value="prefilter_score">预筛分</option>
              <option value="stage">漏斗阶段</option>
              <option value="symbol">标的代码</option>
            </select>

            <button
              type="button"
              onClick={() => {
                setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'));
                setPageOffset(0);
              }}
              title={sortDir === 'desc' ? '当前降序，点击切换升序' : '当前升序，点击切换降序'}
              className="flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              {sortDir === 'desc' ? (
                <>
                  <ArrowDown className="h-3.5 w-3.5" />
                  <span>降序</span>
                </>
              ) : (
                <>
                  <ArrowUp className="h-3.5 w-3.5" />
                  <span>升序</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleResetFilters}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              重置
            </button>
          </div>
        </div>

        {detailError && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-500 dark:text-red-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{detailError}</span>
          </div>
        )}

        {/* Table body */}
        {!activeDetail ? (
          <div className="py-12 text-center text-xs text-[var(--text-muted)]">
            配置上方参数并点击「启动批扫」，或从顶部选择历史任务查看结果。
          </div>
        ) : activeDetail.items.length === 0 ? (
          <div className="py-12 text-center text-xs text-[var(--text-muted)]">
            {isRunningStatus(activeDetail.status)
              ? '正在拉取与分析标的，结果将实时更新…'
              : '当前筛选条件下暂无匹配结果。'}
          </div>
        ) : (
          <>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[960px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] text-[11px] font-medium text-[var(--text-muted)]">
                    <th className="py-2 pr-3">标的 / 名称</th>
                    <th className="px-2 py-2">方向 / 周期</th>
                    <th className="px-2 py-2 text-right">预筛分</th>
                    <th className="px-2 py-2">快扫 (动作/分)</th>
                    <th className="px-2 py-2">精析结论</th>
                    <th className="px-2 py-2 text-right">入场 / 止损</th>
                    <th className="px-2 py-2 text-right">TP1 / TP2</th>
                    <th className="px-2 py-2 text-right">胜率 / 信心</th>
                    <th className="px-2 py-2">简评 / 状态</th>
                    <th className="py-2 pl-2 text-right">操作</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {activeDetail.items.map((item: ScannerFunnelItem) => {
                    const p = item.prefilter;
                    const f = item.fast;
                    const d = item.deep;
                    const dir = item.effective_direction;
                    const isLong = dir === '做多' || dir === 'bullish';
                    const isShort = dir === '做空' || dir === 'bearish';
                    const cycleRaw = d?.cycle_position || f?.cycle_position || '';
                    const cycleLabel = CYCLE_ZH[cycleRaw] || cycleRaw || '—';

                    const entryVal = d?.entry_price ?? f?.entry_hint ?? null;
                    const stopVal = d?.stop_loss_price ?? f?.stop_hint ?? null;
                    const tp1Val = d?.take_profit_price ?? f?.tp1_hint ?? null;
                    const tp2Val = d?.take_profit_price_2 ?? null;
                    const errMsg = item.fetch_error || d?.error || f?.error || '';
                    const noteText =
                      errMsg ||
                      d?.reasoning ||
                      f?.summary ||
                      (p && !p.passed ? `淘汰: ${p.reject_reason}` : p?.reasons?.join(', ') || '');

                    const hasActionableOrder = Boolean(
                      d && !d.error && d.order_type && d.order_type !== '不下单',
                    );

                    const workbenchUrl = `/?source=${encodeURIComponent(
                      workbenchSource,
                    )}&symbol=${encodeURIComponent(item.symbol)}&tf=${encodeURIComponent(
                      item.timeframe,
                    )}`;

                    return (
                      <tr
                        key={`${item.symbol}-${item.timeframe}`}
                        className="transition hover:bg-[var(--bg-elevated)]/65"
                      >
                        <td className="py-2.5 pr-3 align-top">
                          <div className="font-mono font-semibold text-[var(--text-primary)]">
                            {item.symbol}
                          </div>
                          {item.name && (
                            <div className="max-w-[120px] truncate text-[11px] text-[var(--text-muted)]">
                              {item.name}
                            </div>
                          )}
                        </td>

                        <td className="px-2 py-2.5 align-top">
                          <div className="flex flex-col items-start gap-1">
                            <span
                              className={[
                                'rounded px-1.5 py-0.5 text-[10px] font-medium',
                                isLong
                                  ? palette.upBadgeClass
                                  : isShort
                                    ? palette.downBadgeClass
                                    : 'border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)]',
                              ].join(' ')}
                            >
                              {isLong ? '做多' : isShort ? '做空' : '中性'}
                            </span>
                            <span className="text-[11px] text-[var(--text-secondary)]">
                              {cycleLabel}
                            </span>
                          </div>
                        </td>

                        <td className="px-2 py-2.5 text-right align-top font-mono tabular-nums">
                          {p ? (
                            <span
                              className={
                                p.passed
                                  ? 'font-medium text-[var(--text-primary)]'
                                  : 'text-[var(--text-muted)] line-through'
                              }
                            >
                              {p.score}
                            </span>
                          ) : (
                            <span className="text-[var(--text-muted)]">—</span>
                          )}
                        </td>

                        <td className="px-2 py-2.5 align-top">
                          {f ? (
                            <div className="flex items-center gap-1.5">
                              <span
                                className={[
                                  'rounded px-1.5 py-0.5 text-[10px] font-medium',
                                  f.action === 'deep_dive'
                                    ? 'bg-sky-500/15 text-sky-600 dark:text-sky-300'
                                    : f.action === 'watch'
                                      ? 'bg-amber-500/15 text-amber-600 dark:text-amber-300'
                                      : 'bg-[var(--bg-elevated)] text-[var(--text-muted)]',
                                ].join(' ')}
                              >
                                {f.action}
                              </span>
                              <span className="font-mono font-semibold text-[var(--text-primary)] tabular-nums">
                                {f.score}
                              </span>
                              {f.from_cache && (
                                <span className="text-[10px] text-[var(--text-muted)]">缓存</span>
                              )}
                            </div>
                          ) : (
                            <span className="text-[var(--text-muted)]">—</span>
                          )}
                        </td>

                        <td className="px-2 py-2.5 align-top">
                          {d ? (
                            <div className="flex flex-col items-start gap-0.5">
                              <span
                                className={[
                                  'rounded px-1.5 py-0.5 text-[11px] font-semibold',
                                  hasActionableOrder
                                    ? d.order_direction === '做空'
                                      ? palette.downBadgeClass
                                      : palette.upBadgeClass
                                    : 'bg-[var(--bg-elevated)] text-[var(--text-muted)]',
                                ].join(' ')}
                              >
                                {d.order_type}
                                {d.order_direction ? ` · ${d.order_direction}` : ''}
                              </span>
                              {d.from_cache && (
                                <span className="text-[10px] text-[var(--text-muted)]">缓存复用</span>
                              )}
                            </div>
                          ) : (
                            <span className="text-[var(--text-muted)]">—</span>
                          )}
                        </td>

                        <td className="px-2 py-2.5 text-right align-top font-mono tabular-nums">
                          <div className="text-[var(--text-primary)]">{formatPrice(entryVal)}</div>
                          <div
                            className={`text-[11px] ${
                              stopVal !== null ? palette.downTextClass : 'text-[var(--text-muted)]'
                            }`}
                          >
                            {formatPrice(stopVal)}
                          </div>
                        </td>

                        <td className="px-2 py-2.5 text-right align-top font-mono tabular-nums">
                          <div
                            className={
                              tp1Val !== null ? palette.upTextClass : 'text-[var(--text-primary)]'
                            }
                          >
                            {formatPrice(tp1Val)}
                          </div>
                          <div className="text-[11px] text-[var(--text-muted)]">
                            {formatPrice(tp2Val)}
                          </div>
                        </td>

                        <td className="px-2 py-2.5 text-right align-top font-mono tabular-nums">
                          {d && (d.estimated_win_rate !== null || d.trade_confidence !== null) ? (
                            <>
                              <div className="text-[var(--text-primary)]">
                                {d.estimated_win_rate !== null ? `${d.estimated_win_rate}%` : '—'}
                              </div>
                              <div className="text-[11px] text-[var(--text-muted)]">
                                信心 {d.trade_confidence !== null ? d.trade_confidence : '—'}
                              </div>
                            </>
                          ) : (
                            <span className="text-[var(--text-muted)]">—</span>
                          )}
                        </td>

                        <td className="max-w-[260px] px-2 py-2.5 align-top">
                          {errMsg ? (
                            <span className="inline-block rounded bg-red-500/12 px-1.5 py-0.5 text-[11px] text-red-500 dark:text-red-300">
                              {errMsg}
                            </span>
                          ) : (
                            <p
                              className="line-clamp-2 text-[11px] leading-relaxed text-[var(--text-secondary)]"
                              title={noteText}
                            >
                              {noteText || '—'}
                            </p>
                          )}
                        </td>

                        <td className="py-2.5 pl-2 text-right align-top">
                          <Link
                            to={workbenchUrl}
                            className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/12 px-2.5 py-1 text-[11px] font-medium text-sky-600 transition hover:bg-sky-500/20 dark:text-sky-300"
                          >
                            <span>深析</span>
                            <ExternalLink className="h-3 w-3" />
                          </Link>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination bar */}
            {activeDetail.filtered_items > PAGE_SIZE && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3 text-xs text-[var(--text-muted)]">
                <span className="tabular-nums">
                  显示 {pageOffset + 1}–
                  {Math.min(pageOffset + PAGE_SIZE, activeDetail.filtered_items)} / 共{' '}
                  {activeDetail.filtered_items} 条
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={pageOffset <= 0}
                    onClick={() => setPageOffset((o) => Math.max(0, o - PAGE_SIZE))}
                    className="flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--text-primary)] disabled:opacity-40"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                    <span>上一页</span>
                  </button>
                  <button
                    type="button"
                    disabled={pageOffset + PAGE_SIZE >= activeDetail.filtered_items}
                    onClick={() => setPageOffset((o) => o + PAGE_SIZE)}
                    className="flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--text-primary)] disabled:opacity-40"
                  >
                    <span>下一页</span>
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
