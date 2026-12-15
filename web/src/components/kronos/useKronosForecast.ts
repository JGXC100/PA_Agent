import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { ApiError } from '../../api/client';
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
} from '../../api/kronos';
import type { SettingsResponse } from '../../api/settings';
import type { MarketKlinesResponse, SSEEventFrame, WebSourceKind } from '../../api/types';
import {
  clampKronosPredLen,
  clampKronosSampleCount,
  kronosForecastMatchesChart,
  resolveWorkbenchExchange,
} from './kronosMatching';

const KRONOS_HORIZON_OPTIONS = [5, 10, 20, 30, 60] as const;

export interface UseKronosForecastOptions {
  canFetchMarket: boolean;
  settings: SettingsResponse | null;
  source: WebSourceKind;
  symbol: string;
  exchange: string;
  timeframe: string;
  barsCount: number;
  klineData: MarketKlinesResponse | null;
}

export interface UseKronosForecastReturn {
  status: KronosStatusSnapshot | null;
  predLen: number;
  sampleCount: number;
  sampleInput: string;
  horizonOptions: number[];
  isRunning: boolean;
  isCancelling: boolean;
  stage: KronosForecastStage | null;
  stageMessage: string;
  forecast: KronosForecastResult | null;
  activeForecast: KronosForecastResult | null;
  cached: boolean;
  error: string | null;
  showOverlay: boolean;
  matchesChart: boolean;
  depsMissing: boolean;
  showCard: boolean;
  setPredLen: (next: number) => void;
  handleSampleInputChange: (raw: string) => void;
  handleSampleInputBlur: () => void;
  toggleOverlay: () => void;
  startForecast: (forceRefresh?: boolean) => Promise<void>;
  cancelForecast: () => Promise<void>;
  applyExternalForecast: (nextForecast: KronosForecastResult, isCached?: boolean) => void;
}

export function useKronosForecast({
  canFetchMarket,
  settings,
  source,
  symbol,
  exchange,
  timeframe,
  barsCount,
  klineData,
}: UseKronosForecastOptions): UseKronosForecastReturn {
  const [status, setStatus] = useState<KronosStatusSnapshot | null>(null);
  const [predLen, setPredLenState] = useState<number>(() =>
    clampKronosPredLen(settings?.kronos.pred_len),
  );
  const [sampleCount, setSampleCount] = useState<number>(() =>
    clampKronosSampleCount(settings?.kronos.sample_count),
  );
  const [sampleInput, setSampleInput] = useState<string>(() =>
    String(clampKronosSampleCount(settings?.kronos.sample_count)),
  );
  const [jobId, setJobId] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [isCancelling, setIsCancelling] = useState<boolean>(false);
  const [stage, setStage] = useState<KronosForecastStage | null>(null);
  const [stageMessage, setStageMessage] = useState<string>('');
  const [forecast, setForecast] = useState<KronosForecastResult | null>(null);
  const [cached, setCached] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);

  const userModifiedPredLenRef = useRef<boolean>(false);
  const userModifiedSamplesRef = useRef<boolean>(false);
  const sseAbortRef = useRef<AbortController | null>(null);
  const lastEventIdRef = useRef<number>(0);

  const horizonOptions = useMemo(() => {
    const opts = new Set<number>(KRONOS_HORIZON_OPTIONS);
    opts.add(predLen);
    return Array.from(opts).sort((a, b) => a - b);
  }, [predLen]);

  // Sync saved Kronos defaults until user edits controls locally
  useEffect(() => {
    if (!settings) return;
    if (!userModifiedPredLenRef.current) {
      setPredLenState(clampKronosPredLen(settings.kronos.pred_len));
    }
    if (!userModifiedSamplesRef.current) {
      const nextSamples = clampKronosSampleCount(settings.kronos.sample_count);
      setSampleCount(nextSamples);
      setSampleInput(String(nextSamples));
    }
  }, [settings]);

  // Abort active Kronos SSE stream on unmount
  useEffect(() => {
    return () => {
      sseAbortRef.current?.abort();
    };
  }, []);

  // Probe read-only Kronos environment readiness once authenticated (never triggers inference)
  useEffect(() => {
    if (!canFetchMarket) return;
    const ctrl = new AbortController();
    getKronosStatus(ctrl.signal)
      .then((snap) => setStatus(snap))
      .catch(() => {
        // Non-fatal: pure PA workbench remains unaffected if status probe fails
      });
    return () => ctrl.abort();
  }, [canFetchMarket]);

  // Clear stale forecast error whenever chart query inputs change
  useEffect(() => {
    if (!canFetchMarket) return;
    setError(null);
  }, [canFetchMarket, source, symbol, timeframe, barsCount, exchange]);

  const setPredLen = useCallback((next: number) => {
    userModifiedPredLenRef.current = true;
    setPredLenState(clampKronosPredLen(next));
  }, []);

  const handleSampleInputChange = useCallback((raw: string) => {
    setSampleInput(raw);
    const parsed = Number.parseInt(raw, 10);
    if (!Number.isNaN(parsed)) {
      userModifiedSamplesRef.current = true;
      setSampleCount(clampKronosSampleCount(parsed));
    }
  }, []);

  const handleSampleInputBlur = useCallback(() => {
    const parsed = Number.parseInt(sampleInput, 10);
    const clamped = clampKronosSampleCount(Number.isNaN(parsed) ? sampleCount : parsed);
    setSampleCount(clamped);
    setSampleInput(String(clamped));
  }, [sampleInput, sampleCount]);

  const toggleOverlay = useCallback(() => {
    setShowOverlay((prev) => !prev);
  }, []);

  const applyExternalForecast = useCallback(
    (nextForecast: KronosForecastResult, isCached?: boolean) => {
      setForecast(nextForecast);
      if (isCached !== undefined) {
        setCached(isCached);
      }
      setError(null);
      setShowOverlay(true);
    },
    [],
  );

  const hydrateJob = useCallback((snap: KronosForecastJobResponse) => {
    setJobId(snap.job_id);
    setStage(snap.current_stage);
    if (snap.status === 'completed' && snap.result) {
      setForecast(snap.result);
      setCached(Boolean(snap.cached));
      setError(null);
      setIsRunning(false);
      setIsCancelling(false);
      setShowOverlay(true);
    } else if (snap.status === 'cancelled') {
      setIsRunning(false);
      setIsCancelling(false);
      setStageMessage('Kronos 预测已取消');
    } else if (snap.status === 'failed') {
      setIsRunning(false);
      setIsCancelling(false);
      const msg =
        (snap.error && typeof snap.error.message === 'string' && snap.error.message) ||
        'Kronos 预测执行失败';
      setError(msg);
    }
  }, []);

  const attachSSE = useCallback(
    (nextJobId: string, afterId: number, retryAllowed = true) => {
      sseAbortRef.current?.abort();
      const ctrl = new AbortController();
      sseAbortRef.current = ctrl;

      let sawTerminal = false;

      const handleFrame = (frame: SSEEventFrame) => {
        if (frame.id > lastEventIdRef.current) {
          lastEventIdRef.current = frame.id;
        }
        const data = frame.data ?? {};
        const ev = frame.event as KronosForecastStage;
        if (typeof data.message === 'string' && data.message) {
          setStageMessage(data.message);
        }
        switch (ev) {
          case 'queued':
          case 'fetching_bars':
          case 'loading_model':
          case 'predicting': {
            setStage(ev);
            break;
          }
          case 'completed': {
            sawTerminal = true;
            setStage('completed');
            setIsRunning(false);
            setIsCancelling(false);
            setError(null);
            const result = data.result as KronosForecastResult | undefined;
            if (result && typeof result === 'object') {
              setForecast(result);
              setCached(Boolean(data.cached));
              setShowOverlay(true);
            }
            break;
          }
          case 'cancelled': {
            sawTerminal = true;
            setStage('cancelled');
            setIsRunning(false);
            setIsCancelling(false);
            break;
          }
          case 'failed': {
            sawTerminal = true;
            setStage('failed');
            setIsRunning(false);
            setIsCancelling(false);
            const errObj = data.error as Record<string, unknown> | undefined;
            const msg =
              (errObj && typeof errObj.message === 'string' && errObj.message) ||
              (typeof data.message === 'string' && data.message) ||
              'Kronos 预测执行失败';
            setError(msg);
            break;
          }
          default:
            break;
        }
      };

      void streamKronosForecast(nextJobId, {
        afterId,
        signal: ctrl.signal,
        onEvent: handleFrame,
        onDone: () => {
          if (!sawTerminal) {
            void getKronosForecastJob(nextJobId)
              .then((snap) => hydrateJob(snap))
              .catch(() => setIsRunning(false));
          }
        },
        onError: () => {
          if (ctrl.signal.aborted) return;
          void getKronosForecastJob(nextJobId)
            .then((snap) => {
              if (
                snap.status === 'completed' ||
                snap.status === 'cancelled' ||
                snap.status === 'failed'
              ) {
                hydrateJob(snap);
              } else if (retryAllowed) {
                attachSSE(nextJobId, lastEventIdRef.current, false);
              } else {
                setIsRunning(false);
                setError('Kronos 实时进度流中断，请重新发起预测');
              }
            })
            .catch(() => setIsRunning(false));
        },
      }).catch(() => {
        // Handled via onError callback
      });
    },
    [hydrateJob],
  );

  const startForecast = useCallback(
    async (forceRefresh = false) => {
      const targetSymbol = (klineData?.symbol ?? symbol).trim();
      if (!targetSymbol || isRunning) return;

      const targetExchange = resolveWorkbenchExchange(source, exchange, klineData?.exchange);
      const clampedSamples = clampKronosSampleCount(sampleCount);
      setSampleCount(clampedSamples);

      sseAbortRef.current?.abort();
      lastEventIdRef.current = 0;
      setError(null);
      setStage('queued');
      setStageMessage('正在提交 Kronos 预测任务…');
      setIsRunning(true);
      setIsCancelling(false);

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
          pred_len: predLen,
          sample_count: clampedSamples,
          force_refresh: forceRefresh,
          k1_ts_open_ms: !forceRefresh && chartLatest ? chartLatest.ts_open_ms : undefined,
        });
        setJobId(created.job_id);
        if (created.cached && created.result) {
          setForecast(created.result);
          setCached(true);
          setStage('completed');
          setStageMessage('命中 Kronos 缓存，直接复用预测结果');
          setIsRunning(false);
          setShowOverlay(true);
          return;
        }
        attachSSE(created.job_id, 0);
      } catch (err) {
        setIsRunning(false);
        setStage('failed');
        if (err instanceof ApiError) {
          setError(`${err.message} (${err.code})`);
          if (err.code === 'kronos_dependencies_missing') {
            void getKronosStatus()
              .then((snap) => setStatus(snap))
              .catch(() => {});
          }
        } else {
          setError('提交 Kronos 预测任务失败，请检查后端服务状态');
        }
      }
    },
    [klineData, symbol, isRunning, source, exchange, sampleCount, timeframe, predLen, attachSSE],
  );

  const cancelForecast = useCallback(async () => {
    if (!jobId || isCancelling) return;
    setIsCancelling(true);
    setStageMessage('正在取消 Kronos 预测…');
    try {
      await cancelKronosForecast(jobId);
    } catch {
      setIsCancelling(false);
    }
  }, [jobId, isCancelling]);

  const latestBar =
    klineData && klineData.bars.length > 0
      ? klineData.bars[klineData.bars.length - 1] ?? null
      : null;

  const activeSymbol = klineData?.symbol ?? symbol;
  const activeTimeframe = klineData?.timeframe ?? timeframe;
  const activeExchange = resolveWorkbenchExchange(source, exchange, klineData?.exchange);

  const matchesChart = kronosForecastMatchesChart(forecast, {
    source,
    symbol: activeSymbol,
    exchange: activeExchange,
    timeframe: activeTimeframe,
    latestBarTime: latestBar ? latestBar.time : null,
  });

  const depsMissing = status !== null && !status.available;
  const showCard = isRunning || Boolean(error) || matchesChart || depsMissing;

  return {
    status,
    predLen,
    sampleCount,
    sampleInput,
    horizonOptions,
    isRunning,
    isCancelling,
    stage,
    stageMessage,
    forecast,
    activeForecast: matchesChart ? forecast : null,
    cached,
    error,
    showOverlay,
    matchesChart,
    depsMissing,
    showCard,
    setPredLen,
    handleSampleInputChange,
    handleSampleInputBlur,
    toggleOverlay,
    startForecast,
    cancelForecast,
    applyExternalForecast,
  };
}
