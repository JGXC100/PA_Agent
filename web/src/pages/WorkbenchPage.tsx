import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Brain,
  GitBranch,
  Loader2,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Target,
  X,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';
import { useSearchParams } from 'react-router-dom';

import {
  cancelAnalysisRun,
  getAnalysisRun,
  notifyAnalysisRun,
  startAnalysisRun,
  streamAnalysisRun,
  type AnalysisKronosNotice,
  type AnalysisMode,
  type AnalysisRunStatusResponse,
  type AnalysisStageStatus,
  type DecisionStance,
  type ProjectedAnalysisResult,
  type ProjectedUsage,
} from '../api/analysis';
import { ApiError, webApi } from '../api/client';
import {
  cancelKronosForecast,
  getKronosForecastJob,
  getKronosStatus,
  startKronosForecast,
  streamKronosForecast,
  type KronosForecastJobResponse,
  type KronosForecastResult,
  type KronosForecastStage,
  type KronosStatusSnapshot,
} from '../api/kronos';
import type {
  MarketKlinesResponse,
  MarketSourceInfo,
  MarketSymbolItem,
  SSEEventFrame,
  WebSourceKind,
} from '../api/types';
import { KlineChart } from '../components/chart';
import {
  DecisionCard,
  DecisionTraceTimeline,
  StreamingPanel,
  buildChartOverlays,
} from '../components/decision';
import { KronosSummaryCard } from '../components/kronos';
import { useAuth } from '../stores/auth';
import { usePreferences } from '../stores/preferences';
import { useSettings } from '../stores/settings';

const QUICK_TIMEFRAMES = ['15m', '1h', '4h', '1d', '1w'] as const;
const BAR_COUNT_OPTIONS = [60, 100, 120, 200, 300] as const;
const KRONOS_HORIZON_OPTIONS = [5, 10, 20, 30, 60] as const;

const STANCE_OPTIONS: readonly { value: DecisionStance; label: string }[] = [
  { value: 'conservative', label: '保守' },
  { value: 'balanced', label: '均衡' },
  { value: 'aggressive', label: '激进' },
  { value: 'extreme_aggressive', label: '极度激进' },
];

const ACTIVE_JOB_STORAGE_KEY = 'pa_web_active_analysis_job';

type PanelTab = 'decision' | 'stream' | 'trace';

interface StoredAnalysisJob {
  jobId: string;
  mode: AnalysisMode;
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  bars: number;
}

const FALLBACK_SOURCES: MarketSourceInfo[] = [
  {
    id: 'ashare',
    label: 'A股（专属数据源）',
    default_symbol: '000001',
    timeframes: ['1m', '5m', '15m', '30m', '1h', '4h', '1d', '1w', '1M'],
    enabled_v1: true,
    supports_exchange: false,
    exchanges: [],
    description: 'A股专属数据源',
  },
  {
    id: 'tradingview',
    label: 'TradingView',
    default_symbol: 'XAUUSD',
    timeframes: ['1m', '3m', '5m', '15m', '30m', '45m', '1h', '2h', '3h', '4h', '1d', '1w', '1M'],
    enabled_v1: true,
    supports_exchange: true,
    exchanges: ['OANDA', 'BINANCE', 'SSE', 'SZSE', 'HKEX', 'NASDAQ', 'NYSE'],
    description: 'TradingView 全球市场',
  },
];

function readStoredJob(): StoredAnalysisJob | null {
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredAnalysisJob>;
    if (!parsed || typeof parsed.jobId !== 'string' || !parsed.jobId) return null;
    return {
      jobId: parsed.jobId,
      mode: parsed.mode === 'fast' ? 'fast' : 'two_stage',
      source: parsed.source === 'tradingview' ? 'tradingview' : 'ashare',
      symbol: typeof parsed.symbol === 'string' ? parsed.symbol : '000001',
      exchange: typeof parsed.exchange === 'string' ? parsed.exchange : '',
      timeframe: typeof parsed.timeframe === 'string' ? parsed.timeframe : '1d',
      bars: typeof parsed.bars === 'number' ? parsed.bars : 120,
    };
  } catch {
    return null;
  }
}

function writeStoredJob(job: StoredAnalysisJob | null): void {
  try {
    if (!job) {
      window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    } else {
      window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, JSON.stringify(job));
    }
  } catch {
    // Ignore storage quota/privacy mode failures
  }
}

function formatFeaturePercent(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${(value * 100).toFixed(1)}%`;
}

function formatFeatureText(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (typeof value === 'number') return Number.isFinite(value) ? value.toFixed(2) : '—';
  return String(value);
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === 'string' && item.length > 0);
}

function asUsage(value: unknown): ProjectedUsage | null {
  if (!value || typeof value !== 'object') return null;
  const obj = value as Record<string, unknown>;
  if (typeof obj.total_tokens !== 'number' && typeof obj.prompt_tokens !== 'number') {
    return null;
  }
  return {
    prompt_tokens: Number(obj.prompt_tokens ?? 0),
    cached_prompt_tokens: Number(obj.cached_prompt_tokens ?? 0),
    completion_tokens: Number(obj.completion_tokens ?? 0),
    total_tokens: Number(obj.total_tokens ?? 0),
    cache_hit_rate_pct: Number(obj.cache_hit_rate_pct ?? 0),
    stage1_cache_hit_pct:
      typeof obj.stage1_cache_hit_pct === 'number' ? obj.stage1_cache_hit_pct : null,
    stage2_cache_hit_pct:
      typeof obj.stage2_cache_hit_pct === 'number' ? obj.stage2_cache_hit_pct : null,
    context_used: typeof obj.context_used === 'number' ? obj.context_used : null,
    context_window: typeof obj.context_window === 'number' ? obj.context_window : null,
    cost_cny: typeof obj.cost_cny === 'number' ? obj.cost_cny : null,
  };
}

const VALID_STANCES = new Set<DecisionStance>([
  'conservative',
  'balanced',
  'aggressive',
  'extreme_aggressive',
]);

function clampWorkbenchBars(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 120;
  return Math.max(10, Math.min(500, Math.round(raw)));
}

function clampKronosPredLen(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 20;
  return Math.max(1, Math.min(120, Math.round(raw)));
}

function clampKronosSampleCount(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return 10;
  return Math.max(1, Math.min(30, Math.round(raw)));
}

function isV1WebSource(raw: string | null | undefined): raw is 'ashare' | 'tradingview' {
  return raw === 'ashare' || raw === 'tradingview';
}

export function WorkbenchPage() {
  const { palette } = usePreferences();
  const { status: authStatus, loading: authLoading } = useAuth();
  const { settings } = useSettings();
  const [searchParams] = useSearchParams();

  const hasExplicitSourceParam = isV1WebSource(searchParams.get('source')?.trim());
  const hasExplicitSymbolParam = Boolean(searchParams.get('symbol')?.trim());
  const rawBarsParam = searchParams.get('bars')?.trim();
  const parsedBarsParam = rawBarsParam ? Number.parseInt(rawBarsParam, 10) : Number.NaN;
  const hasExplicitBarsParam = Number.isFinite(parsedBarsParam) && parsedBarsParam >= 10;
  const rawStanceParam = searchParams.get('stance')?.trim() as DecisionStance | undefined;
  const hasExplicitStanceParam = Boolean(rawStanceParam && VALID_STANCES.has(rawStanceParam));

  const settingsDefaultSource: 'ashare' | 'tradingview' | null = isV1WebSource(
    settings?.general.last_data_source,
  )
    ? settings.general.last_data_source
    : null;

  const initialSourceParam = searchParams.get('source')?.trim();
  const initialSource: WebSourceKind = hasExplicitSourceParam
    ? (initialSourceParam as 'ashare' | 'tradingview')
    : !hasExplicitSymbolParam && settingsDefaultSource
      ? settingsDefaultSource
      : 'ashare';
  const initialSymbol =
    searchParams.get('symbol')?.trim() ||
    (initialSource === 'tradingview' ? 'XAUUSD' : '000001');
  const initialTf = searchParams.get('tf')?.trim() || '1d';
  const initialExchange = searchParams.get('exchange')?.trim() || '';
  const initialModeParam = searchParams.get('mode');
  const initialMode: AnalysisMode = initialModeParam === 'fast' ? 'fast' : 'two_stage';
  const initialBars = hasExplicitBarsParam
    ? clampWorkbenchBars(parsedBarsParam)
    : clampWorkbenchBars(settings?.general.analysis_bar_count);
  const initialStance: DecisionStance = hasExplicitStanceParam
    ? rawStanceParam!
    : (settings?.general.decision_stance ?? 'balanced');

  const [sources, setSources] = useState<MarketSourceInfo[]>(FALLBACK_SOURCES);
  const [source, setSource] = useState<WebSourceKind>(initialSource);
  const [symbol, setSymbol] = useState<string>(initialSymbol);
  const [symbolInput, setSymbolInput] = useState<string>(initialSymbol);
  const [exchange, setExchange] = useState<string>(initialExchange);
  const [timeframe, setTimeframe] = useState<string>(initialTf);
  const [barsCount, setBarsCount] = useState<number>(initialBars);

  // Analysis controls state
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>(initialMode);
  const [decisionStance, setDecisionStance] = useState<DecisionStance>(initialStance);
  const [longOnly, setLongOnly] = useState<boolean>(initialSource === 'ashare');
  const [useIncremental, setUseIncremental] = useState<boolean>(true);
  const [includeKronos, setIncludeKronos] = useState<boolean>(() =>
    Boolean(settings?.kronos.inject_into_analysis),
  );

  const userModifiedSourceRef = useRef<boolean>(false);
  const userModifiedBarsRef = useRef<boolean>(false);
  const userModifiedStanceRef = useRef<boolean>(false);
  const userModifiedIncludeKronosRef = useRef<boolean>(false);
  const userModifiedKronosPredLenRef = useRef<boolean>(false);
  const userModifiedKronosSamplesRef = useRef<boolean>(false);
  const restoredJobAppliedRef = useRef<boolean>(false);

  const canFetchMarket =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  // Chart layer toggles
  const [showEma20, setShowEma20] = useState<boolean>(true);
  const [showVolume, setShowVolume] = useState<boolean>(true);
  const [showLimitLabels, setShowLimitLabels] = useState<boolean>(true);
  const [showBarSeqMarkers, setShowBarSeqMarkers] = useState<boolean>(true);
  const [showAnalysisOverlays, setShowAnalysisOverlays] = useState<boolean>(true);
  const [showKronosOverlay, setShowKronosOverlay] = useState<boolean>(true);

  // On-demand Kronos forecasting state (never auto-triggered on symbol/timeframe switch)
  const [kronosStatus, setKronosStatus] = useState<KronosStatusSnapshot | null>(null);
  const [kronosPredLen, setKronosPredLen] = useState<number>(() =>
    clampKronosPredLen(settings?.kronos.pred_len),
  );
  const [kronosSampleCount, setKronosSampleCount] = useState<number>(() =>
    clampKronosSampleCount(settings?.kronos.sample_count),
  );
  const [kronosSampleInput, setKronosSampleInput] = useState<string>(() =>
    String(clampKronosSampleCount(settings?.kronos.sample_count)),
  );
  const [kronosJobId, setKronosJobId] = useState<string | null>(null);
  const [isKronosRunning, setIsKronosRunning] = useState<boolean>(false);
  const [isKronosCancelling, setIsKronosCancelling] = useState<boolean>(false);
  const [kronosStage, setKronosStage] = useState<KronosForecastStage | null>(null);
  const [kronosStageMessage, setKronosStageMessage] = useState<string>('');
  const [kronosForecast, setKronosForecast] = useState<KronosForecastResult | null>(null);
  const [kronosCached, setKronosCached] = useState<boolean>(false);
  const [kronosError, setKronosError] = useState<string | null>(null);
  const kronosSseAbortRef = useRef<AbortController | null>(null);
  const kronosLastEventIdRef = useRef<number>(0);

  // Symbol dropdown search state
  const [suggestions, setSuggestions] = useState<MarketSymbolItem[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState<boolean>(false);
  const [searchingSymbols, setSearchingSymbols] = useState<boolean>(false);
  const searchBoxRef = useRef<HTMLDivElement | null>(null);

  // Market klines state
  const [klineData, setKlineData] = useState<MarketKlinesResponse | null>(null);
  const [loadingKlines, setLoadingKlines] = useState<boolean>(false);
  const [klineError, setKlineError] = useState<string | null>(null);

  // Live streaming analysis state
  const [activePanelTab, setActivePanelTab] = useState<PanelTab>('decision');
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isCancelling, setIsCancelling] = useState<boolean>(false);
  const [analysisStage, setAnalysisStage] = useState<AnalysisStageStatus>('queued');
  const [stageMessage, setStageMessage] = useState<string>('');
  const [stage1Reasoning, setStage1Reasoning] = useState<string>('');
  const [stage1Content, setStage1Content] = useState<string>('');
  const [stage2Reasoning, setStage2Reasoning] = useState<string>('');
  const [stage2Content, setStage2Content] = useState<string>('');
  const [stage1Files, setStage1Files] = useState<string[]>([]);
  const [stage2Files, setStage2Files] = useState<string[]>([]);
  const [liveUsage, setLiveUsage] = useState<ProjectedUsage | null>(null);
  const [analysisResult, setAnalysisResult] = useState<ProjectedAnalysisResult | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysisKronosNotice, setAnalysisKronosNotice] = useState<AnalysisKronosNotice | null>(
    null,
  );
  const [runRecordId, setRunRecordId] = useState<string | null>(null);

  const sseAbortRef = useRef<AbortController | null>(null);
  const lastEventIdRef = useRef<number>(0);
  const restoredOnceRef = useRef<boolean>(false);

  const activeSourceInfo = useMemo(
    () => sources.find((s) => s.id === source) ?? sources[0] ?? FALLBACK_SOURCES[0]!,
    [sources, source],
  );

  const barCountOptions = useMemo(() => {
    const opts = new Set<number>(BAR_COUNT_OPTIONS);
    opts.add(barsCount);
    return Array.from(opts).sort((a, b) => a - b);
  }, [barsCount]);

  const kronosHorizonOptions = useMemo(() => {
    const opts = new Set<number>(KRONOS_HORIZON_OPTIONS);
    opts.add(kronosPredLen);
    return Array.from(opts).sort((a, b) => a - b);
  }, [kronosPredLen]);

  // Honor saved defaults from global settings store when not overridden by URL params or user edits
  useEffect(() => {
    if (!settings) return;
    if (!userModifiedKronosPredLenRef.current) {
      setKronosPredLen(clampKronosPredLen(settings.kronos.pred_len));
    }
    if (!userModifiedKronosSamplesRef.current) {
      const nextSamples = clampKronosSampleCount(settings.kronos.sample_count);
      setKronosSampleCount(nextSamples);
      setKronosSampleInput(String(nextSamples));
    }
    if (!userModifiedIncludeKronosRef.current && !restoredJobAppliedRef.current) {
      setIncludeKronos(Boolean(settings.kronos.inject_into_analysis));
    }
    if (restoredJobAppliedRef.current) return;

    if (!hasExplicitBarsParam && !userModifiedBarsRef.current) {
      setBarsCount(clampWorkbenchBars(settings.general.analysis_bar_count));
    }
    if (!hasExplicitStanceParam && !userModifiedStanceRef.current) {
      setDecisionStance(settings.general.decision_stance);
    }
    if (
      !hasExplicitSourceParam &&
      !hasExplicitSymbolParam &&
      !userModifiedSourceRef.current &&
      isV1WebSource(settings.general.last_data_source)
    ) {
      const nextSource = settings.general.last_data_source;
      setSource((prev) => {
        if (prev === nextSource) return prev;
        setLongOnly(nextSource === 'ashare');
        const nextDefaultSym = nextSource === 'tradingview' ? 'XAUUSD' : '000001';
        setSymbol(nextDefaultSym);
        setSymbolInput(nextDefaultSym);
        setExchange('');
        return nextSource;
      });
    }
  }, [
    settings,
    hasExplicitBarsParam,
    hasExplicitStanceParam,
    hasExplicitSourceParam,
    hasExplicitSymbolParam,
  ]);

  // Clean up active SSE connections on unmount
  useEffect(() => {
    return () => {
      sseAbortRef.current?.abort();
      kronosSseAbortRef.current?.abort();
    };
  }, []);

  // Probe read-only Kronos environment readiness once authenticated (never triggers inference)
  useEffect(() => {
    if (!canFetchMarket) return;
    const ctrl = new AbortController();
    getKronosStatus(ctrl.signal)
      .then((snap) => setKronosStatus(snap))
      .catch(() => {
        // Non-fatal: pure PA workbench remains unaffected if status probe fails
      });
    return () => ctrl.abort();
  }, [canFetchMarket]);

  // Load enabled sources from backend once authenticated
  useEffect(() => {
    if (!canFetchMarket) return;
    const ctrl = new AbortController();
    webApi
      .getMarketSources(ctrl.signal)
      .then((res) => {
        if (res.sources.length > 0) {
          setSources(res.sources);
        }
      })
      .catch(() => {
        // Keep fallback metadata if offline
      });
    return () => ctrl.abort();
  }, [canFetchMarket]);

  // Close symbol dropdown on outside click
  useEffect(() => {
    const onPointerDown = (ev: MouseEvent) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(ev.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, []);

  // Debounced symbol search
  useEffect(() => {
    if (!dropdownOpen || !canFetchMarket) return;
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setSearchingSymbols(true);
      webApi
        .searchMarketSymbols(source, symbolInput.trim(), 20, ctrl.signal)
        .then((res) => setSuggestions(res.items))
        .catch(() => {
          // Ignore transient cancel/error in autocomplete
        })
        .finally(() => setSearchingSymbols(false));
    }, 180);

    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [source, symbolInput, dropdownOpen, canFetchMarket]);

  // Fetch K-line snapshot
  const fetchKlines = useCallback(
    async (
      targetSource: WebSourceKind,
      targetSymbol: string,
      targetTf: string,
      targetBars: number,
      targetExchange: string,
      signal?: AbortSignal,
    ) => {
      const cleanedSymbol = targetSymbol.trim();
      if (!cleanedSymbol) return;
      setLoadingKlines(true);
      setKlineError(null);
      try {
        const res = await webApi.getMarketKlines(
          {
            source: targetSource,
            symbol: cleanedSymbol,
            tf: targetTf,
            bars: targetBars,
            exchange: targetSource === 'tradingview' ? targetExchange : '',
          },
          signal,
        );
        setKlineData(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError) {
          setKlineError(`${err.message} (${err.code})`);
        } else {
          setKlineError('获取 K 线行情失败，请检查数据源连接后重试');
        }
      } finally {
        setLoadingKlines(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (!canFetchMarket) return;
    setKronosError(null);
    setAnalysisKronosNotice(null);
    const ctrl = new AbortController();
    void fetchKlines(source, symbol, timeframe, barsCount, exchange, ctrl.signal);
    return () => ctrl.abort();
  }, [canFetchMarket, source, symbol, timeframe, barsCount, exchange, fetchKlines]);

  // Hydrate full snapshot from GET /api/analysis/runs/{job_id}
  const hydrateSnapshot = useCallback((snap: AnalysisRunStatusResponse) => {
    setActiveJobId(snap.job_id);
    setAnalysisMode(snap.mode);
    setDecisionStance(snap.decision_stance);
    setLongOnly(snap.long_only);
    setUseIncremental(snap.use_incremental);
    if (typeof snap.include_kronos === 'boolean') {
      setIncludeKronos(snap.include_kronos);
    }
    setAnalysisKronosNotice(snap.kronos_notice ?? null);
    setAnalysisStage(snap.current_stage);
    setStage1Files(snap.stage1_files ?? []);
    setStage2Files(snap.stage2_files ?? []);
    setRunRecordId(snap.record_id ?? null);
    if (snap.usage) {
      setLiveUsage(snap.usage);
    }
    const snapKronos = snap.result?.kronos_forecast ?? snap.kronos_forecast ?? null;
    if (snapKronos) {
      setKronosForecast(snapKronos);
      setKronosCached(Boolean(snap.kronos_cached));
      setKronosError(null);
      setShowKronosOverlay(true);
    }
    if (snap.result) {
      setAnalysisResult(snap.result);
      const s1Stage = snap.result.stream_stages?.find((s) => s.stage === 'stage1');
      const s2Stage = snap.result.stream_stages?.find((s) => s.stage === 'stage2');
      if (s1Stage) {
        setStage1Reasoning((prev) => prev || s1Stage.reasoning || '');
        setStage1Content((prev) => prev || s1Stage.content_json || '');
      }
      if (s2Stage) {
        setStage2Reasoning((prev) => prev || s2Stage.reasoning || '');
        setStage2Content((prev) => prev || s2Stage.content_json || '');
      }
      if (snap.result.usage) {
        setLiveUsage(snap.result.usage);
      }
    }
    if (snap.status === 'completed') {
      setIsAnalyzing(false);
      setIsCancelling(false);
      setAnalysisError(null);
      setActivePanelTab('decision');
    } else if (snap.status === 'cancelled') {
      setIsAnalyzing(false);
      setIsCancelling(false);
      setStageMessage('分析已取消');
    } else if (snap.status === 'failed') {
      setIsAnalyzing(false);
      setIsCancelling(false);
      const msg =
        (snap.error && typeof snap.error.message === 'string' && snap.error.message) ||
        snap.result?.exception?.detail ||
        '分析执行失败';
      setAnalysisError(msg);
    }
  }, []);

  // Attach SSE listener with reload-safe replay & terminal snapshot fallback
  const attachSSE = useCallback(
    (jobId: string, afterId: number, retryAllowed = true) => {
      sseAbortRef.current?.abort();
      const ctrl = new AbortController();
      sseAbortRef.current = ctrl;

      let sawTerminalEvent = false;

      const handleFrame = (frame: SSEEventFrame) => {
        if (frame.id > lastEventIdRef.current) {
          lastEventIdRef.current = frame.id;
        }
        const data = frame.data ?? {};
        switch (frame.event) {
          case 'stage_status': {
            const st = String(data.stage ?? '') as AnalysisStageStatus;
            if (st) setAnalysisStage(st);
            if (typeof data.message === 'string') setStageMessage(data.message);
            if (st === 'stage1_retry') {
              setStage1Reasoning((prev) => (prev ? `${prev}\n\n--- 阶段一自动纠偏重试 ---\n` : prev));
              setStage1Content('');
            } else if (st === 'stage2_retry') {
              setStage2Reasoning((prev) => (prev ? `${prev}\n\n--- 阶段二自动纠偏重试 ---\n` : prev));
              setStage2Content('');
            }
            if (st === 'completed' || st === 'cancelled' || st === 'failed') {
              sawTerminalEvent = true;
              setIsAnalyzing(false);
              setIsCancelling(false);
            }
            break;
          }
          case 'stage1_reasoning': {
            if (typeof data.delta === 'string') {
              setStage1Reasoning((prev) => prev + data.delta);
            }
            break;
          }
          case 'stage1_content': {
            if (typeof data.delta === 'string') {
              setStage1Content((prev) => prev + data.delta);
            }
            break;
          }
          case 'stage2_reasoning': {
            if (typeof data.delta === 'string') {
              setStage2Reasoning((prev) => prev + data.delta);
            }
            break;
          }
          case 'stage2_content': {
            if (typeof data.delta === 'string') {
              setStage2Content((prev) => prev + data.delta);
            }
            break;
          }
          case 'stage_files': {
            const files = asStringArray(data.files);
            if (data.stage === 'stage1') {
              setStage1Files(files);
            } else if (data.stage === 'stage2') {
              setStage2Files(files);
            }
            break;
          }
          case 'usage': {
            const parsedUsage = asUsage(data);
            if (parsedUsage) setLiveUsage(parsedUsage);
            break;
          }
          case 'kronos_forecast': {
            const fc = data.forecast as KronosForecastResult | undefined;
            if (fc && typeof fc === 'object') {
              setKronosForecast(fc);
              setKronosCached(Boolean(data.cached));
              setKronosError(null);
              setShowKronosOverlay(true);
            }
            break;
          }
          case 'kronos_notice': {
            const msg =
              typeof data.message === 'string' && data.message
                ? data.message
                : 'Kronos 参考预测不可用，已自动回退纯价格行为分析';
            setAnalysisKronosNotice({
              level: data.level === 'info' ? 'info' : 'warning',
              code: typeof data.code === 'string' ? data.code : 'kronos_preflight_failed',
              message: msg,
              install_hint: typeof data.install_hint === 'string' ? data.install_hint : undefined,
              missing_packages: asStringArray(data.missing_packages),
            });
            break;
          }
          case 'result': {
            const proj = data.result as ProjectedAnalysisResult | undefined;
            if (proj && typeof proj === 'object') {
              setAnalysisResult(proj);
              setRunRecordId(proj.record_id ?? null);
              if (proj.usage) setLiveUsage(proj.usage);
              if (proj.kronos_forecast) {
                setKronosForecast(proj.kronos_forecast);
                setKronosError(null);
                setShowKronosOverlay(true);
              }
              setActivePanelTab('decision');
            }
            break;
          }
          case 'error': {
            const msg = typeof data.message === 'string' ? data.message : '分析执行出错';
            setAnalysisError(msg);
            break;
          }
          default:
            break;
        }
      };

      void streamAnalysisRun(jobId, {
        afterId,
        signal: ctrl.signal,
        onEvent: handleFrame,
        onDone: () => {
          if (!sawTerminalEvent) {
            void getAnalysisRun(jobId)
              .then((snap) => hydrateSnapshot(snap))
              .catch(() => {
                setIsAnalyzing(false);
              });
          }
        },
        onError: () => {
          if (ctrl.signal.aborted) return;
          void getAnalysisRun(jobId)
            .then((snap) => {
              if (
                snap.status === 'completed' ||
                snap.status === 'cancelled' ||
                snap.status === 'failed'
              ) {
                hydrateSnapshot(snap);
              } else if (retryAllowed) {
                attachSSE(jobId, lastEventIdRef.current, false);
              } else {
                setIsAnalyzing(false);
                setAnalysisError('SSE 实时流中断，请刷新页面或重新分析');
              }
            })
            .catch(() => {
              setIsAnalyzing(false);
            });
        },
      }).catch(() => {
        // Handled via onError callback
      });
    },
    [hydrateSnapshot],
  );

  // Restore active or recently finished job from sessionStorage on page reload
  useEffect(() => {
    if (!canFetchMarket || restoredOnceRef.current) return;
    restoredOnceRef.current = true;

    const stored = readStoredJob();
    if (!stored) return;

    // If user navigated via explicit URL params to a different symbol, don't override URL selection
    if (
      hasExplicitSymbolParam &&
      (stored.symbol !== initialSymbol || stored.timeframe !== initialTf)
    ) {
      return;
    }

    const ctrl = new AbortController();
    void getAnalysisRun(stored.jobId, ctrl.signal)
      .then((snap) => {
        restoredJobAppliedRef.current = true;
        if (!hasExplicitSymbolParam) {
          setSource(snap.source);
          setSymbol(snap.symbol);
          setSymbolInput(snap.symbol);
          setExchange(snap.exchange);
          setTimeframe(snap.timeframe);
          setBarsCount(snap.bars);
        }
        hydrateSnapshot(snap);
        if (snap.status === 'queued' || snap.status === 'running') {
          setIsAnalyzing(true);
          setActivePanelTab('stream');
          lastEventIdRef.current = 0;
          attachSSE(snap.job_id, 0);
        }
      })
      .catch((err) => {
        if (err instanceof ApiError && err.status === 404) {
          writeStoredJob(null);
        }
      });

    return () => ctrl.abort();
  }, [canFetchMarket, hasExplicitSymbolParam, initialSymbol, initialTf, hydrateSnapshot, attachSSE]);

  const handleStartAnalysis = async () => {
    const targetSymbol = (klineData?.symbol ?? symbol).trim();
    if (!targetSymbol || isAnalyzing) return;

    sseAbortRef.current?.abort();
    lastEventIdRef.current = 0;
    setAnalysisError(null);
    setAnalysisKronosNotice(null);
    setAnalysisResult(null);
    setRunRecordId(null);
    setStage1Reasoning('');
    setStage1Content('');
    setStage2Reasoning('');
    setStage2Content('');
    setStage1Files([]);
    setStage2Files([]);
    setLiveUsage(null);
    setAnalysisStage('queued');
    setStageMessage('正在提交分析任务…');
    setIsAnalyzing(true);
    setIsCancelling(false);
    setActivePanelTab('stream');

    try {
      const clampedSamples = clampKronosSampleCount(kronosSampleCount);
      const created = await startAnalysisRun({
        source,
        symbol: targetSymbol,
        timeframe,
        bars: barsCount,
        exchange: source === 'tradingview' ? exchange : '',
        mode: analysisMode,
        decision_stance: decisionStance,
        long_only: longOnly,
        use_incremental: analysisMode === 'two_stage' ? useIncremental : false,
        include_kronos: includeKronos,
        ...(includeKronos
          ? {
              kronos_pred_len: kronosPredLen,
              kronos_sample_count: clampedSamples,
            }
          : {}),
      });
      setActiveJobId(created.job_id);
      writeStoredJob({
        jobId: created.job_id,
        mode: created.mode,
        source: created.source,
        symbol: created.symbol,
        exchange: created.exchange,
        timeframe: created.timeframe,
        bars: created.bars,
      });
      attachSSE(created.job_id, 0);
    } catch (err) {
      setIsAnalyzing(false);
      setAnalysisStage('failed');
      if (err instanceof ApiError) {
        setAnalysisError(`${err.message} (${err.code})`);
      } else {
        setAnalysisError('提交分析任务失败，请检查后端服务状态');
      }
    }
  };

  const handleStopAnalysis = async () => {
    if (!activeJobId || isCancelling) return;
    setIsCancelling(true);
    setStageMessage('正在停止分析…');
    try {
      await cancelAnalysisRun(activeJobId);
    } catch {
      setIsCancelling(false);
    }
  };

  const handleNotify = useCallback(async () => {
    if (!activeJobId) {
      throw new Error('当前无关联的分析任务 ID');
    }
    return notifyAnalysisRun(activeJobId);
  }, [activeJobId]);

  // Hydrate completed/failed/cancelled Kronos forecast snapshot
  const hydrateKronosJob = useCallback((snap: KronosForecastJobResponse) => {
    setKronosJobId(snap.job_id);
    setKronosStage(snap.current_stage);
    if (snap.status === 'completed' && snap.result) {
      setKronosForecast(snap.result);
      setKronosCached(Boolean(snap.cached));
      setKronosError(null);
      setIsKronosRunning(false);
      setIsKronosCancelling(false);
      setShowKronosOverlay(true);
    } else if (snap.status === 'cancelled') {
      setIsKronosRunning(false);
      setIsKronosCancelling(false);
      setKronosStageMessage('Kronos 预测已取消');
    } else if (snap.status === 'failed') {
      setIsKronosRunning(false);
      setIsKronosCancelling(false);
      const msg =
        (snap.error && typeof snap.error.message === 'string' && snap.error.message) ||
        'Kronos 预测执行失败';
      setKronosError(msg);
    }
  }, []);

  const attachKronosSSE = useCallback(
    (jobId: string, afterId: number, retryAllowed = true) => {
      kronosSseAbortRef.current?.abort();
      const ctrl = new AbortController();
      kronosSseAbortRef.current = ctrl;

      let sawTerminal = false;

      const handleFrame = (frame: SSEEventFrame) => {
        if (frame.id > kronosLastEventIdRef.current) {
          kronosLastEventIdRef.current = frame.id;
        }
        const data = frame.data ?? {};
        const ev = frame.event as KronosForecastStage;
        if (typeof data.message === 'string' && data.message) {
          setKronosStageMessage(data.message);
        }
        switch (ev) {
          case 'queued':
          case 'fetching_bars':
          case 'loading_model':
          case 'predicting': {
            setKronosStage(ev);
            break;
          }
          case 'completed': {
            sawTerminal = true;
            setKronosStage('completed');
            setIsKronosRunning(false);
            setIsKronosCancelling(false);
            setKronosError(null);
            const result = data.result as KronosForecastResult | undefined;
            if (result && typeof result === 'object') {
              setKronosForecast(result);
              setKronosCached(Boolean(data.cached));
              setShowKronosOverlay(true);
            }
            break;
          }
          case 'cancelled': {
            sawTerminal = true;
            setKronosStage('cancelled');
            setIsKronosRunning(false);
            setIsKronosCancelling(false);
            break;
          }
          case 'failed': {
            sawTerminal = true;
            setKronosStage('failed');
            setIsKronosRunning(false);
            setIsKronosCancelling(false);
            const errObj = data.error as Record<string, unknown> | undefined;
            const msg =
              (errObj && typeof errObj.message === 'string' && errObj.message) ||
              (typeof data.message === 'string' && data.message) ||
              'Kronos 预测执行失败';
            setKronosError(msg);
            break;
          }
          default:
            break;
        }
      };

      void streamKronosForecast(jobId, {
        afterId,
        signal: ctrl.signal,
        onEvent: handleFrame,
        onDone: () => {
          if (!sawTerminal) {
            void getKronosForecastJob(jobId)
              .then((snap) => hydrateKronosJob(snap))
              .catch(() => setIsKronosRunning(false));
          }
        },
        onError: () => {
          if (ctrl.signal.aborted) return;
          void getKronosForecastJob(jobId)
            .then((snap) => {
              if (
                snap.status === 'completed' ||
                snap.status === 'cancelled' ||
                snap.status === 'failed'
              ) {
                hydrateKronosJob(snap);
              } else if (retryAllowed) {
                attachKronosSSE(jobId, kronosLastEventIdRef.current, false);
              } else {
                setIsKronosRunning(false);
                setKronosError('Kronos 实时进度流中断，请重新发起预测');
              }
            })
            .catch(() => setIsKronosRunning(false));
        },
      }).catch(() => {
        // Handled via onError callback
      });
    },
    [hydrateKronosJob],
  );

  const handleStartKronosForecast = async (forceRefresh = false) => {
    const targetSymbol = (klineData?.symbol ?? symbol).trim();
    if (!targetSymbol || isKronosRunning) return;

    const targetExchange =
      source === 'tradingview' ? (klineData?.exchange ?? exchange).trim().toUpperCase() : '';
    const clampedSamples = clampKronosSampleCount(kronosSampleCount);
    setKronosSampleCount(clampedSamples);

    kronosSseAbortRef.current?.abort();
    kronosLastEventIdRef.current = 0;
    setKronosError(null);
    setKronosStage('queued');
    setKronosStageMessage('正在提交 Kronos 预测任务…');
    setIsKronosRunning(true);
    setIsKronosCancelling(false);

    const chartLatest =
      klineData && klineData.bars.length > 0
        ? klineData.bars[klineData.bars.length - 1] ?? null
        : null;

    try {
      const created = await startKronosForecast({
        source,
        symbol: targetSymbol,
        exchange: targetExchange,
        timeframe: klineData?.timeframe ?? timeframe,
        pred_len: kronosPredLen,
        sample_count: clampedSamples,
        force_refresh: forceRefresh,
        k1_ts_open_ms: !forceRefresh && chartLatest ? chartLatest.ts_open_ms : undefined,
      });
      setKronosJobId(created.job_id);
      if (created.cached && created.result) {
        setKronosForecast(created.result);
        setKronosCached(true);
        setKronosStage('completed');
        setKronosStageMessage('命中 Kronos 缓存，直接复用预测结果');
        setIsKronosRunning(false);
        setShowKronosOverlay(true);
        return;
      }
      attachKronosSSE(created.job_id, 0);
    } catch (err) {
      setIsKronosRunning(false);
      setKronosStage('failed');
      if (err instanceof ApiError) {
        setKronosError(`${err.message} (${err.code})`);
        if (err.code === 'kronos_dependencies_missing') {
          void getKronosStatus()
            .then((snap) => setKronosStatus(snap))
            .catch(() => {});
        }
      } else {
        setKronosError('提交 Kronos 预测任务失败，请检查后端服务状态');
      }
    }
  };

  const handleCancelKronosForecast = async () => {
    if (!kronosJobId || isKronosCancelling) return;
    setIsKronosCancelling(true);
    setKronosStageMessage('正在取消 Kronos 预测…');
    try {
      await cancelKronosForecast(kronosJobId);
    } catch {
      setIsKronosCancelling(false);
    }
  };

  const handleSourceChange = (nextSource: WebSourceKind) => {
    userModifiedSourceRef.current = true;
    setSource(nextSource);
    setLongOnly(nextSource === 'ashare');
    const meta = sources.find((s) => s.id === nextSource);
    const nextDefault = meta?.default_symbol ?? (nextSource === 'ashare' ? '000001' : 'XAUUSD');
    setSymbol(nextDefault);
    setSymbolInput(nextDefault);
    setExchange('');
    if (meta && !meta.timeframes.includes(timeframe)) {
      setTimeframe(meta.timeframes.includes('1d') ? '1d' : meta.timeframes[0] ?? '1d');
    }
  };

  const handleSelectSuggestion = (item: MarketSymbolItem) => {
    userModifiedSourceRef.current = true;
    setSymbol(item.symbol);
    setSymbolInput(item.symbol);
    if (source === 'tradingview' && item.exchange) {
      setExchange(item.exchange);
    }
    setDropdownOpen(false);
  };

  const handleSymbolSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = symbolInput.trim();
    if (!cleaned) return;
    userModifiedSourceRef.current = true;
    setSymbol(cleaned);
    setDropdownOpen(false);
  };

  const latestBar =
    klineData && klineData.bars.length > 0
      ? klineData.bars[klineData.bars.length - 1] ?? null
      : null;

  const latestUp = latestBar
    ? latestBar.pct_chg !== null
      ? latestBar.pct_chg >= 0
      : latestBar.close >= latestBar.open
    : true;

  const features = klineData?.program_features ?? {};

  // Only overlay price lines / zones when the analysis result matches the active chart symbol & timeframe
  const activeSymbol = klineData?.symbol ?? symbol;
  const activeTimeframe = klineData?.timeframe ?? timeframe;
  const activeExchange = (
    klineData?.exchange ?? (source === 'tradingview' ? exchange : '')
  ).toUpperCase();
  const overlaysMatchChart =
    Boolean(analysisResult) &&
    analysisResult?.symbol === activeSymbol &&
    analysisResult?.timeframe === activeTimeframe;

  const kronosMatchesChart =
    Boolean(kronosForecast) &&
    kronosForecast?.source === source &&
    kronosForecast?.symbol.toUpperCase() === activeSymbol.toUpperCase() &&
    kronosForecast?.exchange.toUpperCase() === activeExchange &&
    kronosForecast?.timeframe === activeTimeframe;

  const kronosDepsMissing = kronosStatus !== null && !kronosStatus.available;
  const showKronosCard =
    isKronosRunning || Boolean(kronosError) || kronosMatchesChart || kronosDepsMissing;

  const { priceLines: chartPriceLines, zones: chartZones } = useMemo(
    () =>
      buildChartOverlays(
        showAnalysisOverlays && overlaysMatchChart ? analysisResult?.chart_overlays : null,
        palette,
      ),
    [showAnalysisOverlays, overlaysMatchChart, analysisResult, palette],
  );

  return (
    <div className="mx-auto flex w-full min-w-0 max-w-[1600px] flex-col gap-4">
      {/* Top control bar */}
      <section className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Data source selector */}
          <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {sources.map((src) => (
              <button
                key={src.id}
                type="button"
                onClick={() => handleSourceChange(src.id)}
                className={[
                  'rounded-md px-2.5 py-1 text-xs font-medium transition',
                  source === src.id
                    ? 'bg-sky-600 text-white shadow-sm'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {src.id === 'ashare' ? 'A股' : src.label}
              </button>
            ))}
          </div>

          {/* Symbol search combobox */}
          <form
            onSubmit={handleSymbolSubmit}
            className="relative w-full min-w-0 sm:min-w-[190px] sm:max-w-xs sm:flex-1"
          >
            <div ref={searchBoxRef} className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
              <input
                type="text"
                value={symbolInput}
                onFocus={() => setDropdownOpen(true)}
                onChange={(e) => {
                  setSymbolInput(e.target.value);
                  setDropdownOpen(true);
                }}
                placeholder={
                  source === 'ashare'
                    ? '代码/名称 如 300725 / 茅台'
                    : '如 XAUUSD / BTCUSDT / 小米'
                }
                aria-label="标的代码或名称搜索"
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-1.5 pr-8 pl-8 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
              />
              {searchingSymbols && (
                <Loader2 className="absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 animate-spin text-[var(--text-muted)]" />
              )}

              {dropdownOpen && suggestions.length > 0 && (
                <ul className="absolute top-full right-0 left-0 z-30 mt-1 max-h-64 overflow-y-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-1 shadow-xl">
                  {suggestions.map((item) => (
                    <li key={`${item.source}:${item.exchange}:${item.symbol}`}>
                      <button
                        type="button"
                        onClick={() => handleSelectSuggestion(item)}
                        className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-xs transition hover:bg-[var(--bg-elevated)]"
                      >
                        <span className="font-mono font-semibold text-[var(--text-primary)]">
                          {item.symbol}
                        </span>
                        <span className="truncate text-[var(--text-secondary)]">{item.name}</span>
                        {item.exchange && (
                          <span className="shrink-0 rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
                            {item.exchange}
                          </span>
                        )}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </form>

          {/* TradingView Exchange selector */}
          {activeSourceInfo.supports_exchange && (
            <select
              value={exchange}
              onChange={(e) => setExchange(e.target.value)}
              aria-label="TradingView 交易所"
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            >
              <option value="">交易所：自动</option>
              {activeSourceInfo.exchanges.map((ex) => (
                <option key={ex} value={ex}>
                  {ex}
                </option>
              ))}
            </select>
          )}

          {/* Quick timeframe pills */}
          <div className="flex max-w-full flex-wrap items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {QUICK_TIMEFRAMES.filter((tf) => activeSourceInfo.timeframes.includes(tf)).map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => setTimeframe(tf)}
                className={[
                  'rounded-md px-2 py-1 text-xs font-medium transition',
                  timeframe === tf
                    ? 'bg-sky-600 text-white'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {tf}
              </button>
            ))}
            <select
              value={timeframe}
              onChange={(e) => setTimeframe(e.target.value)}
              aria-label="全部周期"
              className="bg-transparent px-1.5 py-1 text-xs text-[var(--text-secondary)] focus:outline-none"
            >
              {activeSourceInfo.timeframes.map((tf) => (
                <option key={tf} value={tf} className="bg-[var(--bg-panel)]">
                  {tf}
                </option>
              ))}
            </select>
          </div>

          {/* Bar count selector */}
          <select
            value={barsCount}
            onChange={(e) => {
              userModifiedBarsRef.current = true;
              setBarsCount(Number(e.target.value));
            }}
            aria-label="K 线根数"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            {barCountOptions.map((count) => (
              <option key={count} value={count}>
                {count} 根
              </option>
            ))}
          </select>

          {/* Refresh button */}
          <button
            type="button"
            disabled={loadingKlines}
            onClick={() => void fetchKlines(source, symbol, timeframe, barsCount, exchange)}
            className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-sky-500/60 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingKlines ? 'animate-spin' : ''}`} />
            <span>刷新</span>
          </button>
        </div>

        {/* Row 2: Analysis mode, stance, long_only, incremental & Start/Stop CTA */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-[var(--border-subtle)] pt-2.5">
          <div className="flex flex-wrap items-center gap-2">
            {/* Analysis mode toggle */}
            <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 text-xs">
              <button
                type="button"
                disabled={isAnalyzing}
                onClick={() => setAnalysisMode('two_stage')}
                className={[
                  'rounded-md px-2.5 py-1 font-medium transition disabled:opacity-60',
                  analysisMode === 'two_stage'
                    ? 'bg-sky-600 text-white shadow-sm'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                两阶段精析
              </button>
              <button
                type="button"
                disabled={isAnalyzing}
                onClick={() => setAnalysisMode('fast')}
                className={[
                  'rounded-md px-2.5 py-1 font-medium transition disabled:opacity-60',
                  analysisMode === 'fast'
                    ? 'bg-violet-600 text-white shadow-sm'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                单阶段极速
              </button>
            </div>

            {/* Decision stance selector */}
            <select
              value={decisionStance}
              disabled={isAnalyzing}
              onChange={(e) => {
                userModifiedStanceRef.current = true;
                setDecisionStance(e.target.value as DecisionStance);
              }}
              aria-label="决策档位"
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none disabled:opacity-60"
            >
              {STANCE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  档位：{opt.label}
                </option>
              ))}
            </select>

            {/* long_only toggle */}
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={() => setLongOnly((v) => !v)}
              className={[
                'rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:opacity-60',
                longOnly
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              {longOnly ? '仅做多 · 开' : '多空双向'}
            </button>

            {/* Incremental toggle (two-stage only) */}
            {analysisMode === 'two_stage' && (
              <button
                type="button"
                disabled={isAnalyzing}
                onClick={() => setUseIncremental((v) => !v)}
                className={[
                  'rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:opacity-60',
                  useIncremental
                    ? 'border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-300'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {useIncremental ? '增量复用 · 开' : '全量重析'}
              </button>
            )}

            {/* Kronos soft-reference injection toggle (synced with Settings default, overridable per run) */}
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={() => {
                userModifiedIncludeKronosRef.current = true;
                setIncludeKronos((v) => !v);
              }}
              aria-pressed={includeKronos}
              title="开启后，开始分析时会在预检阶段优先复用缓存或自动运行 Kronos，并仅向 Stage 2（及极速模式）注入软参考；Stage 1 保持纯价格行为"
              className={[
                'inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:opacity-60',
                includeKronos
                  ? 'border-violet-500/45 bg-violet-500/15 text-violet-700 dark:text-violet-300'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              <Activity className="h-3.5 w-3.5" />
              <span>{includeKronos ? '注入 Kronos 参考 · 开' : '注入 Kronos 参考'}</span>
            </button>
          </div>

          {/* Kronos on-demand controls + Analysis Start/Stop CTA */}
          <div className="flex w-full flex-wrap items-center justify-end gap-2 sm:w-auto">
            {/* Compact Kronos horizon & sample-count quick selectors */}
            <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-violet-500/25 bg-violet-500/5 px-2 py-1">
              <select
                value={kronosPredLen}
                disabled={isKronosRunning}
                onChange={(e) => {
                  userModifiedKronosPredLenRef.current = true;
                  setKronosPredLen(clampKronosPredLen(Number(e.target.value)));
                }}
                aria-label="Kronos 预测步数"
                title="Kronos 预测步数 (未来 K 线根数)"
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[11px] text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none disabled:opacity-60"
              >
                {kronosHorizonOptions.map((step) => (
                  <option key={step} value={step}>
                    预测 {step} 步
                  </option>
                ))}
              </select>

              <label className="inline-flex items-center gap-1 text-[11px] text-[var(--text-secondary)]">
                <span>路径</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={kronosSampleInput}
                  disabled={isKronosRunning}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setKronosSampleInput(raw);
                    const parsed = Number.parseInt(raw, 10);
                    if (!Number.isNaN(parsed)) {
                      userModifiedKronosSamplesRef.current = true;
                      setKronosSampleCount(clampKronosSampleCount(parsed));
                    }
                  }}
                  onBlur={() => {
                    const parsed = Number.parseInt(kronosSampleInput, 10);
                    const clamped = clampKronosSampleCount(
                      Number.isNaN(parsed) ? kronosSampleCount : parsed,
                    );
                    setKronosSampleCount(clamped);
                    setKronosSampleInput(String(clamped));
                  }}
                  aria-label="Kronos 采样路径数"
                  title="蒙特卡洛采样路径数 (1–30)"
                  className="w-12 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 text-center font-mono text-[11px] text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none disabled:opacity-60"
                />
              </label>

              {!isKronosRunning ? (
                <button
                  type="button"
                  disabled={!canFetchMarket || loadingKlines || kronosDepsMissing}
                  title={
                    kronosDepsMissing
                      ? `缺少可选依赖，请执行: ${kronosStatus?.install_hint ?? 'pip install -e ".[kronos]"'}`
                      : '按需运行 Kronos 概率 K 线预测（不会自动触发）'
                  }
                  onClick={() => void handleStartKronosForecast(false)}
                  className="inline-flex items-center gap-1 rounded-md bg-violet-600 px-2.5 py-1 text-xs font-semibold text-white shadow-sm transition hover:bg-violet-500 disabled:opacity-50"
                >
                  <Activity className="h-3.5 w-3.5" />
                  <span>Kronos 预测</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={isKronosCancelling}
                  onClick={() => void handleCancelKronosForecast()}
                  className="inline-flex items-center gap-1 rounded-md bg-amber-600 px-2.5 py-1 text-xs font-semibold text-white shadow-sm transition hover:bg-amber-500 disabled:opacity-60"
                >
                  {isKronosCancelling ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Square className="h-3 w-3 fill-current" />
                  )}
                  <span>{isKronosCancelling ? '取消中…' : '取消预测'}</span>
                </button>
              )}
            </div>

            {!isAnalyzing ? (
              <button
                type="button"
                disabled={!canFetchMarket || loadingKlines}
                onClick={() => void handleStartAnalysis()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-sky-500 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                <span>开始分析</span>
              </button>
            ) : (
              <button
                type="button"
                disabled={isCancelling}
                onClick={() => void handleStopAnalysis()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-red-500 disabled:opacity-60"
              >
                {isCancelling ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Square className="h-3.5 w-3.5 fill-current" />
                )}
                <span>{isCancelling ? '停止中…' : '停止分析'}</span>
              </button>
            )}
          </div>
        </div>

        {/* Row 3: Chart overlay quick switches */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[var(--text-muted)]">图层：</span>
            {[
              { label: 'EMA20', active: showEma20, toggle: () => setShowEma20((v) => !v) },
              { label: '成交量', active: showVolume, toggle: () => setShowVolume((v) => !v) },
              {
                label: '涨跌停标注',
                active: showLimitLabels,
                toggle: () => setShowLimitLabels((v) => !v),
              },
              {
                label: 'K线序号 (K1-K20)',
                active: showBarSeqMarkers,
                toggle: () => setShowBarSeqMarkers((v) => !v),
              },
              {
                label: '三价与支撑阻力',
                active: showAnalysisOverlays,
                toggle: () => setShowAnalysisOverlays((v) => !v),
              },
              {
                label: 'Kronos 预测叠加',
                active: showKronosOverlay,
                toggle: () => setShowKronosOverlay((v) => !v),
              },
            ].map((item) => (
              <button
                key={item.label}
                type="button"
                onClick={item.toggle}
                className={[
                  'rounded-md border px-2 py-0.5 font-medium transition',
                  item.active
                    ? 'border-sky-500/40 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                    : 'border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {item.label}
              </button>
            ))}
          </div>

          {klineData && (
            <div className="text-[var(--text-muted)] tabular-nums">
              已收盘 {klineData.bar_count} 根 · {klineData.source.toUpperCase()}
              {klineData.exchange ? `:${klineData.exchange}` : ''}
              {overlaysMatchChart && chartPriceLines.length > 0 && (
                <span className="ml-2 text-sky-500 dark:text-sky-400">
                  · 已叠加 {chartPriceLines.length} 条三价线
                </span>
              )}
              {kronosMatchesChart && showKronosOverlay && kronosForecast && (
                <span className="ml-2 text-violet-500 dark:text-violet-300">
                  · Kronos +{kronosForecast.pred_len} 步
                </span>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Main grid: K-line chart + AI Workbench panel */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-3 xl:col-span-7 2xl:col-span-8">
          {klineError && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-3 text-xs text-red-600 dark:text-red-400">
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{klineError}</span>
              </div>
              <button
                type="button"
                onClick={() => void fetchKlines(source, symbol, timeframe, barsCount, exchange)}
                className="shrink-0 rounded-md border border-red-400/40 px-2.5 py-1 font-medium hover:bg-red-500/15"
              >
                重试
              </button>
            </div>
          )}

          <div className="relative">
            <KlineChart
              bars={klineData?.bars ?? []}
              symbol={activeSymbol}
              displayName={klineData?.display_name ?? ''}
              timeframe={activeTimeframe}
              showEma20={showEma20}
              showVolume={showVolume}
              showLimitLabels={showLimitLabels && source === 'ashare'}
              showBarSeqMarkers={showBarSeqMarkers}
              kronosForecast={kronosMatchesChart ? kronosForecast : null}
              showKronosOverlay={showKronosOverlay}
              priceLines={chartPriceLines}
              zones={chartZones}
              height={520}
            />

            {loadingKlines && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-xl bg-[var(--bg-panel)]/55 backdrop-blur-[1px]">
                <div className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2 text-xs text-[var(--text-primary)] shadow-lg">
                  <Loader2 className="h-4 w-4 animate-spin text-sky-500" />
                  <span>
                    正在拉取 {symbol} ({timeframe}) 已收盘 K 线…
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Concise program-computed features strip */}
          <section className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">最新收盘 (K1)</div>
              <div
                className={`mt-0.5 text-sm font-semibold tabular-nums ${
                  latestUp ? palette.upTextClass : palette.downTextClass
                }`}
              >
                {latestBar ? latestBar.close.toFixed(2) : '—'}
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">ATR14</div>
              <div className="mt-0.5 text-sm font-semibold text-[var(--text-primary)] tabular-nums">
                {latestBar?.atr14 !== null && latestBar?.atr14 !== undefined
                  ? latestBar.atr14.toFixed(3)
                  : '—'}
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">区间位置</div>
              <div className="mt-0.5 text-sm font-semibold text-[var(--text-primary)] tabular-nums">
                {formatFeaturePercent(features.price_position)}{' '}
                <span className="text-[11px] font-normal text-[var(--text-muted)]">
                  {formatFeatureText(features.zone)}
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">波段结构</div>
              <div className="mt-0.5 truncate text-sm font-semibold text-[var(--text-primary)]">
                {formatFeatureText(features.swing_structure)}
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">突破质量</div>
              <div className="mt-0.5 truncate text-sm font-semibold text-[var(--text-primary)]">
                {formatFeatureText(features.breakout_quality)}
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
              <div className="text-[11px] text-[var(--text-muted)]">铁丝网评分</div>
              <div className="mt-0.5 text-sm font-semibold text-[var(--text-primary)] tabular-nums">
                {formatFeatureText(features.barbwire_score)}
                {features.barbwire_candidate ? (
                  <span className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.5 text-[10px] text-amber-700 dark:text-amber-400">
                    震荡
                  </span>
                ) : null}
              </div>
            </div>
          </section>

          {/* On-demand Kronos probabilistic summary card / non-intrusive install guidance */}
          {showKronosCard && (
            <KronosSummaryCard
              forecast={kronosMatchesChart ? kronosForecast : null}
              status={kronosStatus}
              cached={kronosMatchesChart ? kronosCached : false}
              isRunning={isKronosRunning}
              stage={kronosStage}
              stageMessage={kronosStageMessage}
              error={kronosError}
              onForceRefresh={() => void handleStartKronosForecast(true)}
              onRetry={() => void handleStartKronosForecast(false)}
            />
          )}
        </div>

        {/* Right AI Analysis Workbench panel */}
        <aside className="flex min-w-0 flex-col gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4 xl:col-span-5 2xl:col-span-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-sky-500" />
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                AI 价格行为分析工作台
              </h2>
            </div>

            {/* Sub-tabs: Decision / Stream / Trace */}
            <div className="flex w-full flex-wrap items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 text-[11px] sm:w-auto">
              <button
                type="button"
                onClick={() => setActivePanelTab('decision')}
                className={[
                  'inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium transition',
                  activePanelTab === 'decision'
                    ? 'bg-sky-600 text-white'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                <Target className="h-3 w-3" />
                <span>交易决策</span>
              </button>

              <button
                type="button"
                onClick={() => setActivePanelTab('stream')}
                className={[
                  'inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium transition',
                  activePanelTab === 'stream'
                    ? 'bg-sky-600 text-white'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                <Brain className="h-3 w-3" />
                <span>流式思考</span>
                {isAnalyzing && (
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                )}
              </button>

              <button
                type="button"
                onClick={() => setActivePanelTab('trace')}
                className={[
                  'inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium transition',
                  activePanelTab === 'trace'
                    ? 'bg-sky-600 text-white'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                <GitBranch className="h-3 w-3" />
                <span>§1–§14 轨迹</span>
                {analysisResult && analysisResult.trace.total_nodes > 0 && (
                  <span className="rounded bg-black/20 px-1 text-[10px] tabular-nums">
                    {analysisResult.trace.total_nodes}
                  </span>
                )}
              </button>
            </div>
          </div>

          {analysisKronosNotice && (
            <div className="flex items-start justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
              <div className="flex min-w-0 items-start gap-2">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
                <div className="min-w-0 space-y-1">
                  <div className="break-words leading-relaxed">{analysisKronosNotice.message}</div>
                  {analysisKronosNotice.install_hint && (
                    <div className="text-[11px] text-[var(--text-muted)]">
                      安装命令：
                      <code className="rounded border border-amber-500/30 bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[var(--text-primary)]">
                        {analysisKronosNotice.install_hint}
                      </code>
                    </div>
                  )}
                </div>
              </div>
              <button
                type="button"
                aria-label="关闭 Kronos 提示"
                onClick={() => setAnalysisKronosNotice(null)}
                className="shrink-0 rounded p-0.5 text-amber-700/80 transition hover:bg-amber-500/15 hover:text-amber-900 dark:text-amber-300"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {analysisError && (
            <div className="flex items-start gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="min-w-0 break-words leading-relaxed">{analysisError}</span>
            </div>
          )}

          <div className="min-h-[420px] flex-1 overflow-y-auto pr-0.5">
            {activePanelTab === 'decision' && (
              <DecisionCard
                decision={analysisResult?.decision ?? null}
                recordId={runRecordId ?? analysisResult?.record_id ?? null}
                exception={analysisResult?.exception ?? null}
                kronosAlignment={analysisResult?.kronos_alignment ?? null}
                onNotify={activeJobId ? handleNotify : undefined}
              />
            )}

            {activePanelTab === 'stream' && (
              <StreamingPanel
                mode={analysisResult?.mode ?? analysisMode}
                stage={analysisStage}
                stageMessage={stageMessage}
                isRunning={isAnalyzing}
                stage1Reasoning={stage1Reasoning}
                stage1Content={stage1Content}
                stage2Reasoning={stage2Reasoning}
                stage2Content={stage2Content}
                stage1Files={stage1Files}
                stage2Files={stage2Files}
                usage={liveUsage ?? analysisResult?.usage ?? null}
              />
            )}

            {activePanelTab === 'trace' && (
              <DecisionTraceTimeline trace={analysisResult?.trace ?? null} />
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
