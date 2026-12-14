import {
  AlertCircle,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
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

import { ApiError, webApi } from '../api/client';
import type {
  MarketKlinesResponse,
  MarketSourceInfo,
  MarketSymbolItem,
  WebSourceKind,
} from '../api/types';
import { KlineChart } from '../components/chart';
import { useAuth } from '../stores/auth';
import { usePreferences } from '../stores/preferences';

const QUICK_TIMEFRAMES = ['15m', '1h', '4h', '1d', '1w'] as const;
const BAR_COUNT_OPTIONS = [60, 100, 120, 200, 300] as const;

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

export function WorkbenchPage() {
  const { palette } = usePreferences();
  const { status: authStatus, loading: authLoading } = useAuth();
  const [searchParams] = useSearchParams();

  const initialSourceParam = searchParams.get('source');
  const initialSource: WebSourceKind =
    initialSourceParam === 'tradingview' ? 'tradingview' : 'ashare';
  const initialSymbol =
    searchParams.get('symbol')?.trim() ||
    (initialSource === 'tradingview' ? 'XAUUSD' : '000001');
  const initialTf = searchParams.get('tf')?.trim() || '1d';
  const initialExchange = searchParams.get('exchange')?.trim() || '';

  const [sources, setSources] = useState<MarketSourceInfo[]>(FALLBACK_SOURCES);
  const [source, setSource] = useState<WebSourceKind>(initialSource);
  const [symbol, setSymbol] = useState<string>(initialSymbol);
  const [symbolInput, setSymbolInput] = useState<string>(initialSymbol);
  const [exchange, setExchange] = useState<string>(initialExchange);
  const [timeframe, setTimeframe] = useState<string>(initialTf);
  const [barsCount, setBarsCount] = useState<number>(120);

  const canFetchMarket =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  // Chart toggles
  const [showEma20, setShowEma20] = useState<boolean>(true);
  const [showVolume, setShowVolume] = useState<boolean>(true);
  const [showLimitLabels, setShowLimitLabels] = useState<boolean>(true);
  const [showBarSeqMarkers, setShowBarSeqMarkers] = useState<boolean>(false);

  // Symbol dropdown search state
  const [suggestions, setSuggestions] = useState<MarketSymbolItem[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState<boolean>(false);
  const [searchingSymbols, setSearchingSymbols] = useState<boolean>(false);
  const searchBoxRef = useRef<HTMLDivElement | null>(null);

  // Market klines state
  const [klineData, setKlineData] = useState<MarketKlinesResponse | null>(null);
  const [loadingKlines, setLoadingKlines] = useState<boolean>(false);
  const [klineError, setKlineError] = useState<string | null>(null);

  const activeSourceInfo = useMemo(
    () => sources.find((s) => s.id === source) ?? sources[0] ?? FALLBACK_SOURCES[0]!,
    [sources, source],
  );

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
    const ctrl = new AbortController();
    void fetchKlines(source, symbol, timeframe, barsCount, exchange, ctrl.signal);
    return () => ctrl.abort();
  }, [canFetchMarket, source, symbol, timeframe, barsCount, exchange, fetchKlines]);

  const handleSourceChange = (nextSource: WebSourceKind) => {
    setSource(nextSource);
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

  return (
    <div className="mx-auto flex max-w-[1600px] flex-col gap-4">
      {/* Top control bar */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3">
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
          <form onSubmit={handleSymbolSubmit} className="relative flex-1 min-w-[200px] max-w-xs">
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
                        <span className="truncate text-[var(--text-secondary)]">
                          {item.name}
                        </span>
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
          <div className="flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {QUICK_TIMEFRAMES.filter((tf) => activeSourceInfo.timeframes.includes(tf)).map(
              (tf) => (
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
              ),
            )}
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
            onChange={(e) => setBarsCount(Number(e.target.value))}
            aria-label="K 线根数"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            {BAR_COUNT_OPTIONS.map((count) => (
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

        {/* Chart overlay quick switches */}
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
                label: 'K线序号',
                active: showBarSeqMarkers,
                toggle: () => setShowBarSeqMarkers((v) => !v),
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
            </div>
          )}
        </div>
      </section>

      {/* Main grid: K-line chart + AI Workbench panel */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex flex-col gap-3 xl:col-span-8">
          {klineError && (
            <div className="flex items-center justify-between gap-3 rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-3 text-xs text-red-400">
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
              symbol={klineData?.symbol ?? symbol}
              displayName={klineData?.display_name ?? ''}
              timeframe={klineData?.timeframe ?? timeframe}
              showEma20={showEma20}
              showVolume={showVolume}
              showLimitLabels={showLimitLabels && source === 'ashare'}
              showBarSeqMarkers={showBarSeqMarkers}
              height={500}
            />

            {loadingKlines && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-xl bg-[var(--bg-panel)]/55 backdrop-blur-[1px]">
                <div className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2 text-xs text-[var(--text-primary)] shadow-lg">
                  <Loader2 className="h-4 w-4 animate-spin text-sky-500" />
                  <span>正在拉取 {symbol} ({timeframe}) 已收盘 K 线…</span>
                </div>
              </div>
            )}
          </div>

          {/* Concise program-computed features strip */}
          <section className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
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
                  <span className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.5 text-[10px] text-amber-400">
                    震荡
                  </span>
                ) : null}
              </div>
            </div>
          </section>
        </div>

        {/* Right AI Analysis panel mount slot (wired in T3) */}
        <aside className="flex flex-col rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 xl:col-span-4">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-sky-500" />
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                AI 价格行为分析面板
              </h2>
            </div>
            <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-muted)]">
              Stage 1 + Stage 2
            </span>
          </div>

          <div className="flex flex-1 flex-col items-center justify-center gap-3 py-10 text-center">
            <div className="rounded-full bg-sky-500/10 p-3 text-sky-500">
              <Sparkles className="h-6 w-6" />
            </div>
            <div className="max-w-xs space-y-1">
              <p className="text-sm font-medium text-[var(--text-primary)]">
                实时流式诊断与三价叠加即将就绪
              </p>
              <p className="text-xs leading-relaxed text-[var(--text-muted)]">
                当前 K 线图表已支持 Entry / Stop / TP1 / TP2 价格线与支撑阻力区叠加。
                两阶段流式推理、决策卡片与 §1–§14 节点时间线将在后续模块接入此处。
              </p>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
