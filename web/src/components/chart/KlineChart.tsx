import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type LineData,
  type MouseEventParams,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { useEffect, useMemo, useRef, useState } from 'react';

import type { MarketKlineBar } from '../../api/types';
import { usePreferences } from '../../stores/preferences';

export interface PriceLineOverlay {
  id: string;
  price: number;
  title: string;
  color: string;
  lineStyle?: 'solid' | 'dashed' | 'dotted';
  lineWidth?: 1 | 2 | 3 | 4;
}

export interface ZoneOverlay {
  id: string;
  kind: 'support' | 'resistance';
  low: number;
  high: number;
  label: string;
}

export interface ChartMarkerItem {
  time: number; // Unix seconds
  position: 'aboveBar' | 'belowBar' | 'inBar';
  shape: 'arrowUp' | 'arrowDown' | 'circle' | 'square';
  color: string;
  text: string;
  id?: string;
  size?: number;
}

export interface TradePathOverlay {
  id: string;
  entryTime: number; // Unix seconds
  entryPrice: number;
  exitTime: number; // Unix seconds
  exitPrice: number;
  profitable: boolean;
  highlighted?: boolean;
  color?: string;
}

export interface ChartFocusRange {
  from: number; // Unix seconds
  to: number; // Unix seconds
  nonce?: number;
}

export interface KlineChartProps {
  bars: MarketKlineBar[];
  symbol: string;
  displayName?: string;
  timeframe: string;
  showEma20?: boolean;
  showVolume?: boolean;
  showLimitLabels?: boolean;
  showBarSeqMarkers?: boolean;
  priceLines?: PriceLineOverlay[];
  zones?: ZoneOverlay[];
  markers?: ChartMarkerItem[];
  tradePaths?: TradePathOverlay[];
  focusRange?: ChartFocusRange | null;
  height?: number;
  onCrosshairBarChange?: (bar: MarketKlineBar | null) => void;
}

function toLineStyle(style?: 'solid' | 'dashed' | 'dotted'): LineStyle {
  if (style === 'dashed') return LineStyle.Dashed;
  if (style === 'dotted') return LineStyle.Dotted;
  return LineStyle.Solid;
}

function formatPrice(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 1000) return value.toFixed(2);
  if (abs >= 10) return value.toFixed(2);
  if (abs >= 1) return value.toFixed(3);
  return value.toFixed(4);
}

function formatVolume(value: number): string {
  if (!Number.isFinite(value)) return '0';
  if (value >= 1e8) return `${(value / 1e8).toFixed(2)}亿`;
  if (value >= 1e4) return `${(value / 1e4).toFixed(1)}万`;
  return value.toFixed(0);
}

function formatBarTime(tsSec: number, timeframe: string): string {
  const dt = new Date(tsSec * 1000);
  const yyyy = dt.getFullYear();
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  if (timeframe === '1d' || timeframe === '1w' || timeframe === '1M') {
    return `${yyyy}-${mm}-${dd}`;
  }
  const hh = String(dt.getHours()).padStart(2, '0');
  const min = String(dt.getMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hh}:${min}`;
}

export function KlineChart({
  bars,
  symbol,
  displayName = '',
  timeframe,
  showEma20 = true,
  showVolume = true,
  showLimitLabels = true,
  showBarSeqMarkers = false,
  priceLines = [],
  zones = [],
  markers = [],
  tradePaths = [],
  focusRange = null,
  height = 480,
  onCrosshairBarChange,
}: KlineChartProps) {
  const { theme, palette } = usePreferences();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const emaSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLineHandlesRef = useRef<IPriceLine[]>([]);
  const tradePathSeriesRef = useRef<ISeriesApi<'Line'>[]>([]);
  const lastFitKeyRef = useRef<string>('');
  const barsByTimeRef = useRef<Map<number, MarketKlineBar>>(new Map());
  const onCrosshairRef = useRef(onCrosshairBarChange);
  onCrosshairRef.current = onCrosshairBarChange;

  const [hoveredBar, setHoveredBar] = useState<MarketKlineBar | null>(null);
  const [isCompactViewport, setIsCompactViewport] = useState<boolean>(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia('(max-width: 639px)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(max-width: 639px)');
    const onChange = (ev: MediaQueryListEvent) => setIsCompactViewport(ev.matches);
    setIsCompactViewport(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const effectiveHeight = isCompactViewport ? Math.min(height, 340) : height;

  const barsByTime = useMemo(() => {
    const map = new Map<number, MarketKlineBar>();
    for (const bar of bars) {
      map.set(bar.time, bar);
    }
    return map;
  }, [bars]);

  useEffect(() => {
    barsByTimeRef.current = barsByTime;
  }, [barsByTime]);

  // Create chart instance once per mount
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      width: container.clientWidth || 320,
      height: effectiveHeight,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#9fb0c8',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(148, 163, 184, 0.12)' },
        horzLines: { color: 'rgba(148, 163, 184, 0.12)' },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
      },
      rightPriceScale: {
        borderColor: 'rgba(148, 163, 184, 0.2)',
        scaleMargins: { top: 0.08, bottom: 0.24 },
      },
      timeScale: {
        borderColor: 'rgba(148, 163, 184, 0.2)',
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 6,
      },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#ef4444',
      downColor: '#22c55e',
      borderVisible: false,
      wickUpColor: '#ef4444',
      wickDownColor: '#22c55e',
    });

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 },
    });

    const emaSeries = chart.addSeries(LineSeries, {
      color: '#f59e0b',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: true,
      crosshairMarkerRadius: 3,
      title: 'EMA20',
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);

    const handleCrosshair = (param: MouseEventParams<Time>) => {
      if (!param.time || typeof param.time !== 'number') {
        setHoveredBar(null);
        onCrosshairRef.current?.(null);
        return;
      }
      const match = barsByTimeRef.current.get(param.time) ?? null;
      setHoveredBar(match);
      onCrosshairRef.current?.(match);
    };
    chart.subscribeCrosshairMove(handleCrosshair);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volumeSeriesRef.current = volumeSeries;
    emaSeriesRef.current = emaSeries;
    markersPluginRef.current = markersPlugin;

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const nextWidth = Math.floor(entry.contentRect.width);
        if (nextWidth > 0) {
          chart.applyOptions({ width: nextWidth });
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      chart.unsubscribeCrosshairMove(handleCrosshair);
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
      emaSeriesRef.current = null;
      markersPluginRef.current = null;
      priceLineHandlesRef.current = [];
      tradePathSeriesRef.current = [];
    };
  }, [effectiveHeight]);

  // Sync theme & up/down colors reactively without destroying chart
  useEffect(() => {
    const chart = chartRef.current;
    const candleSeries = candleSeriesRef.current;
    if (!chart || !candleSeries) return;

    const isDark = theme === 'dark';
    chart.applyOptions({
      layout: {
        background: { type: ColorType.Solid, color: isDark ? '#111824' : '#ffffff' },
        textColor: isDark ? '#9fb0c8' : '#475569',
      },
      grid: {
        vertLines: { color: isDark ? 'rgba(148, 163, 184, 0.10)' : 'rgba(15, 23, 42, 0.06)' },
        horzLines: { color: isDark ? 'rgba(148, 163, 184, 0.10)' : 'rgba(15, 23, 42, 0.06)' },
      },
      rightPriceScale: {
        borderColor: isDark ? '#243044' : '#dbe2ea',
        scaleMargins: { top: 0.08, bottom: showVolume ? 0.24 : 0.08 },
      },
      timeScale: {
        borderColor: isDark ? '#243044' : '#dbe2ea',
        timeVisible: timeframe !== '1d' && timeframe !== '1w' && timeframe !== '1M',
      },
    });

    candleSeries.applyOptions({
      upColor: palette.upColor,
      downColor: palette.downColor,
      wickUpColor: palette.upColor,
      wickDownColor: palette.downColor,
      borderVisible: false,
    });
  }, [theme, palette, timeframe, showVolume]);

  // Sync bar data, volume, EMA20
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    const emaSeries = emaSeriesRef.current;
    const chart = chartRef.current;
    if (!candleSeries || !volumeSeries || !emaSeries || !chart) return;

    const candles: CandlestickData<Time>[] = bars.map((b) => ({
      time: b.time as UTCTimestamp,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }));

    const volumes: HistogramData<Time>[] = showVolume
      ? bars.map((b) => ({
          time: b.time as UTCTimestamp,
          value: b.volume,
          color: b.close >= b.open ? palette.upVolumeColor : palette.downVolumeColor,
        }))
      : [];

    const emaPoints: LineData<Time>[] = showEma20
      ? bars
          .filter((b): b is MarketKlineBar & { ema20: number } => b.ema20 !== null)
          .map((b) => ({
            time: b.time as UTCTimestamp,
            value: b.ema20,
          }))
      : [];

    candleSeries.setData(candles);
    volumeSeries.setData(volumes);
    emaSeries.setData(emaPoints);

    const fitKey = `${symbol}|${timeframe}|${bars.length}`;
    if (bars.length > 0 && lastFitKeyRef.current !== fitKey) {
      chart.timeScale().fitContent();
      lastFitKeyRef.current = fitKey;
    }
  }, [bars, symbol, timeframe, showVolume, showEma20, palette]);

  // Sync merged markers (A-share limit labels + near-term bar seq + external markers)
  useEffect(() => {
    const plugin = markersPluginRef.current;
    if (!plugin) return;

    const merged: SeriesMarker<Time>[] = [];

    if (showLimitLabels) {
      for (const bar of bars) {
        if (!bar.limit_label) continue;
        const isUpLimit = bar.limit_label.includes('涨停');
        merged.push({
          time: bar.time as UTCTimestamp,
          position: isUpLimit ? 'aboveBar' : 'belowBar',
          shape: isUpLimit ? 'circle' : 'square',
          color: isUpLimit ? palette.upColor : palette.downColor,
          text: bar.limit_label,
        });
      }
    }

    if (showBarSeqMarkers) {
      for (const bar of bars) {
        if (bar.seq >= 1 && bar.seq <= 20 && (bar.seq === 1 || bar.seq % 2 === 0)) {
          merged.push({
            time: bar.time as UTCTimestamp,
            position: 'belowBar',
            shape: 'circle',
            color: '#64748b',
            text: `K${bar.seq}`,
          });
        }
      }
    }

    for (const m of markers) {
      merged.push({
        time: m.time as UTCTimestamp,
        position: m.position,
        shape: m.shape,
        color: m.color,
        text: m.text,
        id: m.id,
        ...(m.size !== undefined ? { size: m.size } : {}),
      });
    }

    merged.sort((a, b) => Number(a.time) - Number(b.time));
    plugin.setMarkers(merged);
  }, [bars, showLimitLabels, showBarSeqMarkers, markers, palette]);

  // Sync optional dashed entry-to-exit trade path overlays (used by Backtest Lab)
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;

    for (const series of tradePathSeriesRef.current) {
      try {
        chart.removeSeries(series);
      } catch {
        // Ignore cleanup if series was already removed
      }
    }
    tradePathSeriesRef.current = [];

    if (tradePaths.length === 0 || bars.length === 0) return;

    const created: ISeriesApi<'Line'>[] = [];
    for (const path of tradePaths) {
      if (
        !Number.isFinite(path.entryPrice) ||
        !Number.isFinite(path.exitPrice) ||
        path.exitTime <= path.entryTime
      ) {
        continue;
      }
      const baseColor = path.color ?? (path.profitable ? palette.upColor : palette.downColor);
      const lineSeries = chart.addSeries(LineSeries, {
        color: path.highlighted ? '#38bdf8' : baseColor,
        lineWidth: path.highlighted ? 3 : 2,
        lineStyle: LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        pointMarkersVisible: true,
        pointMarkersRadius: path.highlighted ? 4 : 3,
      });
      lineSeries.setData([
        { time: path.entryTime as UTCTimestamp, value: path.entryPrice },
        { time: path.exitTime as UTCTimestamp, value: path.exitPrice },
      ]);
      created.push(lineSeries);
    }
    tradePathSeriesRef.current = created;
  }, [tradePaths, bars, palette]);

  // Sync optional focus time range (zoom/scroll to selected trade bar window)
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !focusRange || bars.length === 0) return;

    const firstTime = bars[0]?.time;
    const lastTime = bars[bars.length - 1]?.time;
    if (firstTime === undefined || lastTime === undefined) return;

    const clampedFrom = Math.max(firstTime, Math.min(focusRange.from, lastTime));
    const clampedTo = Math.max(clampedFrom, Math.min(focusRange.to, lastTime));
    if (clampedTo > clampedFrom) {
      try {
        chart.timeScale().setVisibleRange({
          from: clampedFrom as UTCTimestamp,
          to: clampedTo as UTCTimestamp,
        });
      } catch {
        // Ignore if time scale has not yet rendered the requested window
      }
    } else {
      chart.timeScale().fitContent();
    }
  }, [focusRange, bars]);

  // Sync Entry/Stop/TP price lines & Support/Resistance zones
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    if (!candleSeries) return;

    for (const handle of priceLineHandlesRef.current) {
      candleSeries.removePriceLine(handle);
    }
    priceLineHandlesRef.current = [];

    const nextHandles: IPriceLine[] = [];

    for (const line of priceLines) {
      if (!Number.isFinite(line.price)) continue;
      nextHandles.push(
        candleSeries.createPriceLine({
          price: line.price,
          color: line.color,
          lineWidth: line.lineWidth ?? 2,
          lineStyle: toLineStyle(line.lineStyle),
          axisLabelVisible: true,
          title: line.title,
        }),
      );
    }

    for (const zone of zones) {
      const color = zone.kind === 'support' ? '#10b981' : '#f97316';
      const mid = (zone.low + zone.high) / 2;
      if (Math.abs(zone.high - zone.low) < 1e-6) {
        nextHandles.push(
          candleSeries.createPriceLine({
            price: mid,
            color,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: zone.label,
          }),
        );
      } else {
        nextHandles.push(
          candleSeries.createPriceLine({
            price: zone.high,
            color,
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: false,
            title: `${zone.label} 上沿`,
          }),
        );
        nextHandles.push(
          candleSeries.createPriceLine({
            price: zone.low,
            color,
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: true,
            title: `${zone.label} 下沿`,
          }),
        );
      }
    }

    priceLineHandlesRef.current = nextHandles;
  }, [priceLines, zones]);

  const activeBar = hoveredBar ?? (bars.length > 0 ? bars[bars.length - 1] ?? null : null);
  const isPositive = activeBar
    ? activeBar.pct_chg !== null
      ? activeBar.pct_chg >= 0
      : activeBar.close >= activeBar.open
    : true;

  return (
    <div className="relative w-full min-w-0 overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)]">
      {/* OHLCV crosshair HUD: dedicated top strip on <640px mobile (zero candle occlusion), floating on sm+ */}
      {activeBar && (
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 px-2.5 py-1.5 text-[11px] tabular-nums sm:pointer-events-none sm:absolute sm:top-2 sm:right-16 sm:left-3 sm:z-10 sm:gap-x-3 sm:rounded-lg sm:border-0 sm:bg-[var(--bg-panel)]/85 sm:py-1 sm:backdrop-blur-sm">
          <span className="font-semibold text-[var(--text-primary)]">
            {symbol}
            {displayName ? ` ${displayName}` : ''}
          </span>
          <span className="rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
            K{activeBar.seq}
          </span>
          <span className="text-[var(--text-muted)]">
            {formatBarTime(activeBar.time, timeframe)}
          </span>
          <span>
            开 <strong className="font-medium">{formatPrice(activeBar.open)}</strong>
          </span>
          <span>
            高 <strong className="font-medium">{formatPrice(activeBar.high)}</strong>
          </span>
          <span>
            低 <strong className="font-medium">{formatPrice(activeBar.low)}</strong>
          </span>
          <span>
            收{' '}
            <strong
              className={`font-semibold ${isPositive ? palette.upTextClass : palette.downTextClass}`}
            >
              {formatPrice(activeBar.close)}
            </strong>
          </span>
          {activeBar.pct_chg !== null && (
            <span
              className={`font-semibold ${isPositive ? palette.upTextClass : palette.downTextClass}`}
            >
              {activeBar.pct_chg >= 0 ? '+' : ''}
              {activeBar.pct_chg.toFixed(2)}%
            </span>
          )}
          <span className="text-[var(--text-secondary)]">
            量 {formatVolume(activeBar.volume)}
          </span>
          {showEma20 && activeBar.ema20 !== null && (
            <span className="text-amber-600 dark:text-amber-400">
              EMA20 {formatPrice(activeBar.ema20)}
            </span>
          )}
          {activeBar.atr14 !== null && (
            <span className="text-sky-600 dark:text-sky-400">
              ATR14 {formatPrice(activeBar.atr14)}
            </span>
          )}
          {activeBar.limit_label && (
            <span
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                activeBar.limit_label.includes('涨停')
                  ? palette.upBadgeClass
                  : palette.downBadgeClass
              }`}
            >
              {activeBar.limit_label}
            </span>
          )}
        </div>
      )}

      <div
        ref={containerRef}
        className="w-full"
        style={{ height: `${effectiveHeight}px` }}
        aria-label={`${symbol} ${timeframe} K-line chart`}
      />
    </div>
  );
}
