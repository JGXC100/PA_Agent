import {
  ChevronDown,
  ChevronUp,
  Loader2,
  Play,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Square,
} from 'lucide-react';
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from 'react';

import type {
  BacktestEngineKind,
  BacktestJobCreateRequest,
  DecisionStance,
  MarketRule,
  PricingPreset,
} from '../../api/backtest';
import { webApi } from '../../api/client';
import type {
  MarketSourceInfo,
  MarketSymbolItem,
  WebSourceKind,
} from '../../api/types';

const FALLBACK_SOURCES: MarketSourceInfo[] = [
  {
    id: 'ashare',
    label: 'A股（专属数据源）',
    default_symbol: '600519',
    timeframes: ['15m', '30m', '1h', '4h', '1d', '1w'],
    enabled_v1: true,
    supports_exchange: false,
    exchanges: [],
    description: 'A股专属源',
  },
  {
    id: 'tradingview',
    label: 'TradingView',
    default_symbol: 'XAUUSD',
    timeframes: ['15m', '1h', '4h', '1d', '1w'],
    enabled_v1: true,
    supports_exchange: true,
    exchanges: ['OANDA', 'BINANCE', 'SSE', 'SZSE', 'HKEX', 'NASDAQ', 'NYSE'],
    description: 'TradingView 全球市场',
  },
];

const QUICK_TIMEFRAMES = ['15m', '1h', '4h', '1d', '1w'] as const;

export interface BacktestConfigPanelProps {
  canFetchMarket: boolean;
  isRunning: boolean;
  isSubmitting: boolean;
  onSubmit: (payload: BacktestJobCreateRequest) => void;
  onCancel: () => void;
}

export function BacktestConfigPanel({
  canFetchMarket,
  isRunning,
  isSubmitting,
  onSubmit,
  onCancel,
}: BacktestConfigPanelProps) {
  const [sources, setSources] = useState<MarketSourceInfo[]>(FALLBACK_SOURCES);
  const [source, setSource] = useState<WebSourceKind>('ashare');
  const [symbol, setSymbol] = useState<string>('600519');
  const [exchange, setExchange] = useState<string>('');
  const [timeframe, setTimeframe] = useState<string>('1d');
  const [engine, setEngine] = useState<BacktestEngineKind>('prefilter');
  const [bars, setBars] = useState<number>(260);
  const [windowBars, setWindowBars] = useState<number>(100);
  const [stepBars, setStepBars] = useState<number>(1);
  const [marketRule, setMarketRule] = useState<MarketRule>('ashare');
  const [longOnly, setLongOnly] = useState<boolean>(true);
  const [useCache, setUseCache] = useState<boolean>(true);
  const [maxBudgetCny, setMaxBudgetCny] = useState<string>('10');

  // Advanced settings drawer
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [orderExpiryBars, setOrderExpiryBars] = useState<number>(3);
  const [maxHoldBars, setMaxHoldBars] = useState<number>(20);
  const [initialEquity, setInitialEquity] = useState<number>(100000);
  const [riskPerTradePct, setRiskPerTradePct] = useState<number>(1.0); // shown as % -> sent as fraction
  const [decisionStance, setDecisionStance] = useState<DecisionStance>('balanced');
  const [pricingPreset, setPricingPreset] = useState<PricingPreset>('deepseek_flash_offpeak');
  const [prefilterMinScore, setPrefilterMinScore] = useState<number>(70);

  // Symbol autocomplete
  const [suggestions, setSuggestions] = useState<MarketSymbolItem[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState<boolean>(false);
  const [searching, setSearching] = useState<boolean>(false);
  const searchRef = useRef<HTMLDivElement | null>(null);

  const activeSource = useMemo(
    () => sources.find((s) => s.id === source) ?? sources[0] ?? FALLBACK_SOURCES[0]!,
    [sources, source],
  );

  useEffect(() => {
    if (!canFetchMarket) return;
    const ctrl = new AbortController();
    webApi
      .getMarketSources(ctrl.signal)
      .then((res) => {
        if (res.sources.length > 0) setSources(res.sources);
      })
      .catch(() => {
        // fallback metadata already populated
      });
    return () => ctrl.abort();
  }, [canFetchMarket]);

  useEffect(() => {
    const onPointerDown = (ev: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(ev.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, []);

  useEffect(() => {
    if (!dropdownOpen || !canFetchMarket) return;
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setSearching(true);
      webApi
        .searchMarketSymbols(source, symbol.trim(), 16, ctrl.signal)
        .then((res) => setSuggestions(res.items))
        .catch(() => {
          // ignore transient autocomplete error
        })
        .finally(() => setSearching(false));
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [source, symbol, dropdownOpen, canFetchMarket]);

  const handleSourceSwitch = (nextSource: WebSourceKind) => {
    setSource(nextSource);
    if (nextSource === 'ashare') {
      setSymbol('600519');
      setExchange('');
      setMarketRule('ashare');
      setLongOnly(true);
    } else {
      setSymbol('XAUUSD');
      setExchange('OANDA');
      setMarketRule('general');
      setLongOnly(false);
    }
  };

  const handleSelectSuggestion = (item: MarketSymbolItem) => {
    setSymbol(item.symbol);
    if (source === 'tradingview' && item.exchange) {
      setExchange(item.exchange);
    }
    setDropdownOpen(false);
  };

  const handleFormSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleanedSymbol = symbol.trim();
    if (!cleanedSymbol) return;
    const parsedBudget = maxBudgetCny.trim() === '' ? null : Number(maxBudgetCny);
    const safeBudget =
      parsedBudget !== null && Number.isFinite(parsedBudget) && parsedBudget >= 0
        ? parsedBudget
        : null;

    const safeWindow = Math.max(20, Math.min(windowBars, bars - 2));
    onSubmit({
      source,
      symbol: cleanedSymbol,
      timeframe,
      exchange: source === 'tradingview' ? exchange.trim() : '',
      engine,
      bars: Math.max(40, Math.min(2000, bars)),
      window_bars: safeWindow,
      step_bars: Math.max(1, Math.min(60, stepBars)),
      market_rule: marketRule,
      long_only: longOnly,
      decision_stance: decisionStance,
      order_expiry_bars: Math.max(1, Math.min(30, orderExpiryBars)),
      max_hold_bars: Math.max(1, Math.min(200, maxHoldBars)),
      initial_equity: Math.max(1000, initialEquity),
      risk_per_trade_pct: Math.max(0.001, Math.min(0.25, riskPerTradePct / 100)),
      max_budget_cny: engine === 'prefilter' ? null : safeBudget,
      pricing_preset: pricingPreset,
      use_cache: useCache,
      prefilter_min_score: Math.max(0, Math.min(100, prefilterMinScore)),
    });
  };

  return (
    <form
      onSubmit={handleFormSubmit}
      className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4"
    >
      {/* Row 1: Primary Target, Engine & Mode Controls */}
      <div className="flex flex-wrap items-end gap-3">
        {/* Source Toggle */}
        <div>
          <label className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
            数据源
          </label>
          <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {sources.map((src) => (
              <button
                key={src.id}
                type="button"
                onClick={() => handleSourceSwitch(src.id)}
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
        </div>

        {/* Symbol Search */}
        <div className="relative w-full min-w-0 sm:min-w-[180px] sm:max-w-xs sm:flex-1" ref={searchRef}>
          <label
            htmlFor="bt-symbol-input"
            className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]"
          >
            回测标的
          </label>
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="bt-symbol-input"
              type="text"
              value={symbol}
              onFocus={() => setDropdownOpen(true)}
              onChange={(e) => {
                setSymbol(e.target.value);
                setDropdownOpen(true);
              }}
              placeholder={source === 'ashare' ? '如 600519 / 300750' : '如 XAUUSD / BTCUSDT'}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-1.5 pr-8 pl-8 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            />
            {searching && (
              <Loader2 className="absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 animate-spin text-[var(--text-muted)]" />
            )}
          </div>
          {dropdownOpen && suggestions.length > 0 && (
            <ul className="absolute top-full right-0 left-0 z-30 mt-1 max-h-56 overflow-y-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-1 shadow-xl">
              {suggestions.map((item) => (
                <li key={`${item.source}:${item.exchange}:${item.symbol}`}>
                  <button
                    type="button"
                    onClick={() => handleSelectSuggestion(item)}
                    className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-xs hover:bg-[var(--bg-elevated)]"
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

        {/* TradingView Exchange */}
        {activeSource.supports_exchange && (
          <div>
            <label
              htmlFor="bt-exchange"
              className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]"
            >
              交易所
            </label>
            <select
              id="bt-exchange"
              value={exchange}
              onChange={(e) => setExchange(e.target.value)}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            >
              <option value="">自动探测</option>
              {activeSource.exchanges.map((ex) => (
                <option key={ex} value={ex}>
                  {ex}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Timeframe */}
        <div>
          <label
            htmlFor="bt-timeframe"
            className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]"
          >
            周期
          </label>
          <select
            id="bt-timeframe"
            value={timeframe}
            onChange={(e) => setTimeframe(e.target.value)}
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
          >
            {QUICK_TIMEFRAMES.filter((tf) => activeSource.timeframes.includes(tf)).map((tf) => (
              <option key={tf} value={tf}>
                {tf}
              </option>
            ))}
          </select>
        </div>

        {/* Engine */}
        <div className="max-w-full">
          <label className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
            决策引擎
          </label>
          <div className="flex flex-wrap items-center gap-0.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {(
              [
                { id: 'prefilter', label: 'Prefilter (0 Token)' },
                { id: 'fast', label: 'Fast 单阶段 AI' },
                { id: 'deep', label: 'Deep 两阶段 AI' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setEngine(opt.id)}
                className={[
                  'rounded-md px-2.5 py-1 text-xs font-medium transition',
                  engine === opt.id
                    ? 'bg-sky-600 text-white shadow-sm'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Step Bars Preset */}
        <div className="max-w-full">
          <label className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
            评估步长
          </label>
          <div className="flex flex-wrap items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            {[
              { value: 1, label: '每日 (1)' },
              { value: 5, label: '每周 (5)' },
            ].map((preset) => (
              <button
                key={preset.value}
                type="button"
                onClick={() => setStepBars(preset.value)}
                className={[
                  'rounded-md px-2 py-1 text-xs font-medium transition',
                  stepBars === preset.value
                    ? 'bg-sky-600 text-white'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {preset.label}
              </button>
            ))}
            <input
              type="number"
              min={1}
              max={60}
              value={stepBars}
              onChange={(e) => setStepBars(Math.max(1, Number(e.target.value) || 1))}
              aria-label="自定义评估步长"
              className="w-12 rounded bg-transparent px-1.5 py-0.5 text-center text-xs text-[var(--text-primary)] tabular-nums focus:outline-none"
            />
          </div>
        </div>

        {/* Market Rule */}
        <div className="max-w-full">
          <label className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
            执行规则
          </label>
          <div className="flex flex-wrap items-center gap-0.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            <button
              type="button"
              onClick={() => setMarketRule('ashare')}
              className={[
                'rounded-md px-2 py-1 text-xs font-medium transition',
                marketRule === 'ashare'
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              A股 (T+1/涨跌停)
            </button>
            <button
              type="button"
              onClick={() => setMarketRule('general')}
              className={[
                'rounded-md px-2 py-1 text-xs font-medium transition',
                marketRule === 'general'
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              通用 (T+0)
            </button>
          </div>
        </div>

        {/* Direction Mode */}
        <div>
          <label className="mb-1 block text-[11px] font-medium text-[var(--text-muted)]">
            方向模式
          </label>
          <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5">
            <button
              type="button"
              onClick={() => setLongOnly(true)}
              className={[
                'rounded-md px-2.5 py-1 text-xs font-medium transition',
                longOnly
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              仅做多
            </button>
            <button
              type="button"
              onClick={() => setLongOnly(false)}
              className={[
                'rounded-md px-2.5 py-1 text-xs font-medium transition',
                !longOnly
                  ? 'bg-sky-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              多空双向
            </button>
          </div>
        </div>
      </div>

      {/* Row 2: Bars, Window, Cache, Budget & Run CTA */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-3">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
            <span>历史 K 线</span>
            <input
              type="number"
              min={60}
              max={2000}
              step={20}
              value={bars}
              onChange={(e) => setBars(Math.max(60, Number(e.target.value) || 260))}
              className="w-20 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
          </label>

          <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
            <span>观察窗口</span>
            <input
              type="number"
              min={20}
              max={500}
              step={10}
              value={windowBars}
              onChange={(e) => setWindowBars(Math.max(20, Number(e.target.value) || 100))}
              className="w-18 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
          </label>

          {engine !== 'prefilter' && (
            <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
              <span>预算上限 (¥)</span>
              <input
                type="number"
                min={0}
                step={0.5}
                value={maxBudgetCny}
                onChange={(e) => setMaxBudgetCny(e.target.value)}
                placeholder="不限"
                className="w-20 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
              />
            </label>
          )}

          <label className="flex cursor-pointer items-center gap-1.5 select-none text-[var(--text-secondary)]">
            <input
              type="checkbox"
              checked={useCache}
              onChange={(e) => setUseCache(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-sky-600"
            />
            <span>复用决策缓存 (0 Token 重放)</span>
          </label>

          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>风控与高级参数</span>
            {showAdvanced ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </button>
        </div>

        <div className="flex w-full items-center justify-end gap-2 sm:w-auto">
          <span className="hidden items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-700 sm:inline-flex dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            严格防未来函数
          </span>

          {isRunning ? (
            <button
              type="button"
              onClick={onCancel}
              className="flex items-center gap-1.5 rounded-lg bg-red-600 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-red-500"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>停止回测</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={isSubmitting || !symbol.trim()}
              className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-sky-500 disabled:opacity-50"
            >
              {isSubmitting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current" />
              )}
              <span>开始回测</span>
            </button>
          )}
        </div>
      </div>

      {/* Collapsible Advanced Risk & Execution Parameters */}
      {showAdvanced && (
        <div className="mt-3 grid grid-cols-2 gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3 text-xs sm:grid-cols-4 lg:grid-cols-7">
          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>挂单有效期 (根)</span>
            <input
              type="number"
              min={1}
              max={30}
              value={orderExpiryBars}
              onChange={(e) => setOrderExpiryBars(Math.max(1, Number(e.target.value) || 3))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums"
            />
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>最大持仓 (根)</span>
            <input
              type="number"
              min={1}
              max={200}
              value={maxHoldBars}
              onChange={(e) => setMaxHoldBars(Math.max(1, Number(e.target.value) || 20))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums"
            />
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>初始资金 (¥)</span>
            <input
              type="number"
              min={1000}
              step={10000}
              value={initialEquity}
              onChange={(e) => setInitialEquity(Math.max(1000, Number(e.target.value) || 100000))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums"
            />
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>单笔风险 (%)</span>
            <input
              type="number"
              min={0.1}
              max={20}
              step={0.1}
              value={riskPerTradePct}
              onChange={(e) => setRiskPerTradePct(Math.max(0.1, Number(e.target.value) || 1.0))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums"
            />
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>决策档位</span>
            <select
              value={decisionStance}
              onChange={(e) => setDecisionStance(e.target.value as DecisionStance)}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)]"
            >
              <option value="conservative">保守 (Conservative)</option>
              <option value="balanced">均衡 (Balanced)</option>
              <option value="aggressive">进取 (Aggressive)</option>
              <option value="extreme_aggressive">极度进取</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>规则初筛阈值</span>
            <input
              type="number"
              min={0}
              max={100}
              value={prefilterMinScore}
              onChange={(e) => setPrefilterMinScore(Math.max(0, Math.min(100, Number(e.target.value) || 70)))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)] tabular-nums"
            />
          </label>

          <label className="flex flex-col gap-1 text-[var(--text-secondary)]">
            <span>AI 费率预设</span>
            <select
              value={pricingPreset}
              onChange={(e) => setPricingPreset(e.target.value as PricingPreset)}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--text-primary)]"
            >
              <option value="deepseek_flash_offpeak">Flash 错峰</option>
              <option value="deepseek_flash_std">Flash 标准</option>
              <option value="deepseek_pro_offpeak">Pro 错峰</option>
              <option value="deepseek_pro_std">Pro 标准</option>
            </select>
          </label>
        </div>
      )}
    </form>
  );
}
