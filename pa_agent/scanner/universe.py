"""Symbol universe resolution and DataSource-backed frame loading for the scanner."""
from __future__ import annotations

import csv
import logging
import threading
from pathlib import Path

from pa_agent.data.base import DataSource, KlineFrame
from pa_agent.data.factory import DataSourceKind, create_data_source
from pa_agent.data.snapshot import INDICATOR_WARMUP_BARS, build_analysis_frame

logger = logging.getLogger(__name__)


def load_symbols_from_file(path: Path) -> tuple[list[str], dict[str, str]]:
    """Load symbols (and optional display names) from a plain-text or CSV file."""
    symbols: list[str] = []
    names: dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames and "symbol" in reader.fieldnames:
                for row in reader:
                    sym = (row.get("symbol") or "").strip()
                    if sym:
                        symbols.append(sym)
                        nm = (row.get("name") or "").strip()
                        if nm:
                            names[sym] = nm
                return _dedup_preserve_order(symbols), names
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = [p.strip() for p in raw.replace("\t", ",").split(",")]
        sym = parts[0]
        if sym and sym.lower() != "symbol":
            symbols.append(sym)
            if len(parts) > 1 and parts[1]:
                names[sym] = parts[1]
    return _dedup_preserve_order(symbols), names


def fetch_ashare_universe() -> tuple[list[str], dict[str, str]]:
    """Fetch full live A-share stock list (symbol -> display name) via AkShare."""
    import akshare as ak

    df = ak.stock_info_a_code_name()
    symbols: list[str] = []
    names: dict[str, str] = {}
    for _, row in df.iterrows():
        code = str(row.get("code") or "").strip()
        name = str(row.get("name") or "").strip()
        if code:
            symbols.append(code)
            if name:
                names[code] = name
    return _dedup_preserve_order(symbols), names


class DataSourceFrameLoader:
    """Reusable, thread-safe ``FrameLoader`` backed by any ``pa_agent.data`` source."""

    def __init__(self, source_kind: DataSourceKind = "akshare") -> None:
        self._source_kind: DataSourceKind = source_kind
        self._source: DataSource | None = None
        self._lock = threading.Lock()

    def _ensure_connected(self) -> DataSource:
        if self._source is None:
            src = create_data_source(self._source_kind)
            src.connect()
            self._source = src
        return self._source

    def load(self, symbol: str, timeframe: str, bars_limit: int) -> KlineFrame | None:
        """Fetch *bars_limit* closed bars + warmup and return a ``KlineFrame``."""
        with self._lock:
            src = self._ensure_connected()
            src.subscribe(symbol, timeframe)
            raw_bars = src.latest_snapshot(bars_limit + INDICATOR_WARMUP_BARS + 2)
        if not raw_bars:
            return None
        return build_analysis_frame(raw_bars, bars_limit, symbol, timeframe)

    def close(self) -> None:
        with self._lock:
            if self._source is not None:
                try:
                    self._source.disconnect()
                except Exception:
                    logger.debug("Ignoring disconnect error for %s", self._source_kind)
                self._source = None


def _dedup_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
