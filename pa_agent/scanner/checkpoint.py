"""Thread-safe JSONL checkpoint store for resumable batch market scans."""
from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from pa_agent.scanner.models import DeepScanResult, FastScanResult

CheckpointKind = Literal["fast", "deep"]
CheckpointKey = tuple[CheckpointKind, str, str, int]


class ScanCheckpointStore:
    """Append-only JSONL checkpoint cache keyed by ``(kind, symbol, timeframe, last_bar_ts_ms)``.

    Re-running a batch scan on the same closed bar automatically skips symbols
    that already succeeded while retrying any symbols that previously errored.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._fast: dict[tuple[str, str, int], FastScanResult] = {}
        self._deep: dict[tuple[str, str, int], DeepScanResult] = {}
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw_lines = self._path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind")
            payload = entry.get("payload")
            if not isinstance(payload, dict):
                continue
            if payload.get("error"):
                continue
            if kind == "fast":
                item = FastScanResult.from_dict(payload)
                key = (item.symbol, item.timeframe, item.last_bar_ts_ms)
                self._fast[key] = replace(item, from_cache=True)
            elif kind == "deep":
                item_d = DeepScanResult.from_dict(payload)
                key = (item_d.symbol, item_d.timeframe, item_d.last_bar_ts_ms)
                self._deep[key] = replace(item_d, from_cache=True)

    def get_fast(
        self,
        symbol: str,
        timeframe: str,
        last_bar_ts_ms: int,
    ) -> FastScanResult | None:
        with self._lock:
            return self._fast.get((symbol, timeframe, last_bar_ts_ms))

    def get_deep(
        self,
        symbol: str,
        timeframe: str,
        last_bar_ts_ms: int,
    ) -> DeepScanResult | None:
        with self._lock:
            return self._deep.get((symbol, timeframe, last_bar_ts_ms))

    def put_fast(self, result: FastScanResult) -> None:
        if result.error:
            return
        self._append("fast", result.to_dict())
        with self._lock:
            self._fast[(result.symbol, result.timeframe, result.last_bar_ts_ms)] = replace(
                result, from_cache=True
            )

    def put_deep(self, result: DeepScanResult) -> None:
        if result.error:
            return
        self._append("deep", result.to_dict())
        with self._lock:
            self._deep[(result.symbol, result.timeframe, result.last_bar_ts_ms)] = replace(
                result, from_cache=True
            )

    def _append(self, kind: CheckpointKind, payload: dict[str, Any]) -> None:
        record = json.dumps({"kind": kind, "payload": payload}, ensure_ascii=False)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(record + "\n")
                fh.flush()
