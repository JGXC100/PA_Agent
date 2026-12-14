import {
  AreaSeries,
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type AreaData,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { useEffect, useMemo, useRef, useState } from 'react';

import type { BacktestEquityPoint } from '../../api/backtest';
import { usePreferences } from '../../stores/preferences';
import { formatMoney, formatSignedPercent, formatTimestamp } from './formatters';

interface EquityDrawdownChartProps {
  points: BacktestEquityPoint[];
  initialEquity: number;
  timeframe: string;
  height?: number;
}

export function EquityDrawdownChart({
  points,
  initialEquity,
  timeframe,
  height = 250,
}: EquityDrawdownChartProps) {
  const { theme, palette } = usePreferences();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const equitySeriesRef = useRef<ISeriesApi<'Area'> | null>(null);
  const ddSeriesRef = useRef<ISeriesApi<'Area'> | null>(null);
  const pointByTimeRef = useRef<Map<number, BacktestEquityPoint>>(new Map());

  const [hovered, setHovered] = useState<BacktestEquityPoint | null>(null);

  // Deduplicate timestamps (strictly ascending unique Unix seconds for Lightweight Charts)
  const cleanPoints = useMemo(() => {
    const byTime = new Map<number, BacktestEquityPoint>();
    for (const pt of points) {
      byTime.set(pt.time, pt);
    }
    return Array.from(byTime.values()).sort((a, b) => a.time - b.time);
  }, [points]);

  const hasChartData = cleanPoints.length > 1;

  useEffect(() => {
    const map = new Map<number, BacktestEquityPoint>();
    for (const pt of cleanPoints) {
      map.set(pt.time, pt);
    }
    pointByTimeRef.current = map;
    setHovered(null);
  }, [cleanPoints]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      width: container.clientWidth || 520,
      height,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: '#9fb0c8',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(148, 163, 184, 0.10)' },
        horzLines: { color: 'rgba(148, 163, 184, 0.10)' },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: {
        visible: true,
        borderColor: 'rgba(148, 163, 184, 0.2)',
        scaleMargins: { top: 0.1, bottom: 0.28 },
      },
      leftPriceScale: {
        visible: true,
        borderColor: 'rgba(148, 163, 184, 0.2)',
        scaleMargins: { top: 0.72, bottom: 0.04 },
      },
      timeScale: {
        borderColor: 'rgba(148, 163, 184, 0.2)',
        timeVisible: timeframe !== '1d' && timeframe !== '1w' && timeframe !== '1M',
        secondsVisible: false,
      },
    });

    const equitySeries = chart.addSeries(AreaSeries, {
      lineColor: '#38bdf8',
      topColor: 'rgba(56, 189, 248, 0.28)',
      bottomColor: 'rgba(56, 189, 248, 0.02)',
      lineWidth: 2,
      priceScaleId: 'right',
      title: '净值',
    });

    const ddSeries = chart.addSeries(AreaSeries, {
      lineColor: '#f59e0b',
      topColor: 'rgba(245, 158, 11, 0.05)',
      bottomColor: 'rgba(245, 158, 11, 0.28)',
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceScaleId: 'left',
      priceFormat: {
        type: 'custom',
        formatter: (v: number) => `${v.toFixed(1)}%`,
      },
      title: '回撤%',
    });

    const onMove = (param: MouseEventParams<Time>) => {
      if (!param.time || typeof param.time !== 'number') {
        setHovered(null);
        return;
      }
      setHovered(pointByTimeRef.current.get(param.time) ?? null);
    };
    chart.subscribeCrosshairMove(onMove);

    chartRef.current = chart;
    equitySeriesRef.current = equitySeries;
    ddSeriesRef.current = ddSeries;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        if (w > 0) chart.applyOptions({ width: w });
      }
    });
    ro.observe(container);

    return () => {
      ro.disconnect();
      chart.unsubscribeCrosshairMove(onMove);
      chart.remove();
      chartRef.current = null;
      equitySeriesRef.current = null;
      ddSeriesRef.current = null;
    };
  }, [height, timeframe]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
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
      rightPriceScale: { borderColor: isDark ? '#243044' : '#dbe2ea' },
      leftPriceScale: { borderColor: isDark ? '#243044' : '#dbe2ea' },
      timeScale: { borderColor: isDark ? '#243044' : '#dbe2ea' },
    });
  }, [theme]);

  useEffect(() => {
    const eqSeries = equitySeriesRef.current;
    const ddSeries = ddSeriesRef.current;
    const chart = chartRef.current;
    if (!eqSeries || !ddSeries || !chart) return;

    if (!hasChartData) {
      eqSeries.setData([]);
      ddSeries.setData([]);
      return;
    }

    const container = containerRef.current;
    if (container && container.clientWidth > 0) {
      chart.applyOptions({ width: container.clientWidth });
    }

    const eqData: AreaData<Time>[] = cleanPoints.map((p) => ({
      time: p.time as UTCTimestamp,
      value: p.equity,
    }));
    const ddData: AreaData<Time>[] = cleanPoints.map((p) => ({
      time: p.time as UTCTimestamp,
      value: -Math.abs(p.drawdown_pct),
    }));

    eqSeries.setData(eqData);
    ddSeries.setData(ddData);
    chart.timeScale().fitContent();
  }, [cleanPoints, hasChartData]);

  const active = hovered ?? (cleanPoints.length > 0 ? cleanPoints[cleanPoints.length - 1] ?? null : null);
  const activeRetPct =
    active && initialEquity > 0
      ? ((active.equity - initialEquity) / initialEquity) * 100
      : 0;

  return (
    <div className="flex min-w-0 flex-col rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 sm:p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-[var(--text-primary)]">
            净值与回撤曲线
          </h3>
          <p className="text-[11px] text-[var(--text-muted)]">
            右轴为账户净值（蓝），左轴为动态回撤百分比（橙虚线）
          </p>
        </div>

        {active && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] tabular-nums">
            <span className="text-[var(--text-muted)]">
              {formatTimestamp(active.time, timeframe)}
            </span>
            <span>
              净值 <strong className="text-[var(--text-primary)]">{formatMoney(active.equity)}</strong>
            </span>
            <span className={activeRetPct >= 0 ? palette.upTextClass : palette.downTextClass}>
              {formatSignedPercent(activeRetPct)}
            </span>
            <span className="text-amber-600 dark:text-amber-400">
              回撤 -{active.drawdown_pct.toFixed(2)}%
            </span>
          </div>
        )}
      </div>

      <div className="relative w-full" style={{ height: `${height}px` }}>
        <div
          ref={containerRef}
          className={`h-full w-full ${hasChartData ? '' : 'pointer-events-none opacity-0'}`}
          aria-label="账户净值与回撤曲线"
          aria-hidden={!hasChartData}
        />
        {!hasChartData && (
          <div className="absolute inset-0 z-10 flex items-center justify-center rounded-lg border border-dashed border-[var(--border-subtle)] bg-[var(--bg-panel)] text-xs text-[var(--text-muted)]">
            本次回测暂无已平仓成交，净值保持初始本金 {formatMoney(initialEquity)}
          </div>
        )}
      </div>
    </div>
  );
}
