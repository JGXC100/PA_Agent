import type { ProjectedChartOverlays } from '../../api/analysis';
import type { MarketColorPalette } from '../../stores/preferences';
import type { PriceLineOverlay, ZoneOverlay } from '../chart';

export interface ChartOverlayBundle {
  priceLines: PriceLineOverlay[];
  zones: ZoneOverlay[];
}

/**
 * Convert backend projected chart overlays into ``KlineChart`` priceLines & zones,
 * synchronized with the active market color palette (Red-Up/Green-Down vs Green-Up/Red-Down).
 */
export function buildChartOverlays(
  overlays: ProjectedChartOverlays | null | undefined,
  palette: MarketColorPalette,
): ChartOverlayBundle {
  if (!overlays) {
    return { priceLines: [], zones: [] };
  }

  const priceLines: PriceLineOverlay[] = (overlays.price_lines ?? [])
    .filter((line) => Number.isFinite(line.price))
    .map((line) => {
      if (line.kind === 'entry') {
        return {
          id: line.id,
          price: line.price,
          title: line.label,
          color: '#38bdf8',
          lineStyle: line.continuity ? 'dashed' : 'solid',
          lineWidth: 2,
        };
      }
      if (line.kind === 'stop_loss') {
        return {
          id: line.id,
          price: line.price,
          title: line.label,
          color: palette.downColor,
          lineStyle: 'dashed',
          lineWidth: 2,
        };
      }
      if (line.kind === 'tp1') {
        return {
          id: line.id,
          price: line.price,
          title: line.label,
          color: palette.upColor,
          lineStyle: 'solid',
          lineWidth: 2,
        };
      }
      // tp2
      return {
        id: line.id,
        price: line.price,
        title: line.label,
        color: palette.upColor,
        lineStyle: 'dotted',
        lineWidth: 2,
      };
    });

  const zones: ZoneOverlay[] = (overlays.zones ?? [])
    .filter((zone) => Number.isFinite(zone.low) && Number.isFinite(zone.high))
    .map((zone) => ({
      id: zone.id,
      kind: zone.kind,
      low: zone.low,
      high: zone.high,
      label: zone.label,
    }));

  return { priceLines, zones };
}
