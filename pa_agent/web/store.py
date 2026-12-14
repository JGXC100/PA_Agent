"""Lightweight SQLite store for PA Agent Web job history and analysis record index.

Shared across scanner (T5), backtest (T6), and record indexing (T4) so all
long-running web jobs and historical analysis listings survive browser refreshes
and server restarts without any external database dependency.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from pa_agent.config.paths import WEB_INDEX_DB_PATH
from pa_agent.records.schema import AnalysisRecord
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.presenters import is_actionable_order_type
from pa_agent.web.schemas import JobKind, JobStatus

logger = logging.getLogger(__name__)

_JOBS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    params_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    artifact_path TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_kind_created
    ON jobs (kind, created_at_ms DESC);
"""

_RECORDS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS records_index (
    record_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    cycle_position TEXT NOT NULL,
    direction TEXT NOT NULL,
    order_type TEXT NOT NULL,
    order_direction TEXT NOT NULL DEFAULT '',
    trade_confidence INTEGER,
    is_actionable INTEGER NOT NULL,
    is_partial INTEGER NOT NULL,
    file_mtime REAL NOT NULL,
    file_path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_ts
    ON records_index (timestamp_ms DESC, record_id DESC);
CREATE INDEX IF NOT EXISTS idx_records_symbol_tf_ts
    ON records_index (symbol, timeframe, timestamp_ms DESC);
CREATE INDEX IF NOT EXISTS idx_records_actionable_ts
    ON records_index (is_actionable, timestamp_ms DESC);
"""


@dataclass(frozen=True)
class StoredAnalysisRecordMeta:
    """Immutable row view of an indexed historical analysis record."""

    record_id: str
    symbol: str
    timeframe: str
    timestamp_ms: int
    cycle_position: str
    direction: str
    order_type: str
    order_direction: str | None
    trade_confidence: int | None
    is_actionable: bool
    is_partial: bool
    file_mtime: float
    file_path: str


@dataclass(frozen=True)
class RecordSyncStats:
    """Counters summarizing one incremental ``sync_records_dir`` pass."""

    scanned: int
    added: int
    updated: int
    removed: int
    skipped_unchanged: int
    failed: int


@dataclass(frozen=True)
class StoredJobRecord:
    """Immutable row view of a persisted job in the SQLite ``jobs`` table."""

    job_id: str
    kind: JobKind
    status: JobStatus
    params: dict[str, Any]
    summary: dict[str, Any]
    artifact_path: str | None
    created_at_ms: int
    updated_at_ms: int


def _decode_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _row_to_job_record(row: sqlite3.Row) -> StoredJobRecord:
    return StoredJobRecord(
        job_id=str(row["job_id"]),
        kind=cast(JobKind, str(row["kind"])),
        status=cast(JobStatus, str(row["status"])),
        params=_decode_json_dict(row["params_json"]),
        summary=_decode_json_dict(row["summary_json"]),
        artifact_path=str(row["artifact_path"]) if row["artifact_path"] is not None else None,
        created_at_ms=int(row["created_at_ms"]),
        updated_at_ms=int(row["updated_at_ms"]),
    )


def _clean_confidence(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(0, min(100, round(num)))


def _row_to_record_meta(row: sqlite3.Row) -> StoredAnalysisRecordMeta:
    raw_order_dir = row["order_direction"] if "order_direction" in row.keys() else ""  # noqa: SIM118
    order_dir = str(raw_order_dir).strip() if raw_order_dir else ""
    raw_conf = row["trade_confidence"]
    return StoredAnalysisRecordMeta(
        record_id=str(row["record_id"]),
        symbol=str(row["symbol"]),
        timeframe=str(row["timeframe"]),
        timestamp_ms=int(row["timestamp_ms"]),
        cycle_position=str(row["cycle_position"]),
        direction=str(row["direction"]),
        order_type=str(row["order_type"]),
        order_direction=order_dir or None,
        trade_confidence=int(raw_conf) if raw_conf is not None else None,
        is_actionable=bool(int(row["is_actionable"])),
        is_partial=bool(int(row["is_partial"])),
        file_mtime=float(row["file_mtime"]),
        file_path=str(row["file_path"]),
    )


def parse_record_file_for_index(
    path: Path,
    *,
    mtime: float | None = None,
) -> StoredAnalysisRecordMeta:
    """Parse one ``records/pending/{Record ID}.json`` file into index metadata.

    Handles both Web-created and legacy PyQt6 desktop records, including partial
    records carrying ``"_partial_reason"`` (popped prior to strict validation).
    """
    resolved = path.resolve()
    file_mtime = float(mtime) if mtime is not None else float(resolved.stat().st_mtime)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Record JSON root must be an object: {path.name}")

    partial_reason = raw.pop("_partial_reason", None)
    record = AnalysisRecord.model_validate(raw)

    s1: dict[str, Any] = record.stage1_diagnosis if isinstance(record.stage1_diagnosis, dict) else {}
    s2: dict[str, Any] = record.stage2_decision if isinstance(record.stage2_decision, dict) else {}
    raw_diag_summary = s2.get("diagnosis_summary")
    diag_summary: dict[str, Any] = raw_diag_summary if isinstance(raw_diag_summary, dict) else {}
    raw_decision = s2.get("decision")
    decision_dict: dict[str, Any] = raw_decision if isinstance(raw_decision, dict) else {}

    cycle_position = str(
        diag_summary.get("cycle_position") or s1.get("cycle_position") or ""
    ).strip()
    direction = str(diag_summary.get("direction") or s1.get("direction") or "").strip()

    raw_order_type = str(decision_dict.get("order_type") or "").strip()
    order_type = raw_order_type or "不下单"

    raw_order_dir = decision_dict.get("order_direction")
    order_direction = (
        str(raw_order_dir).strip()
        if raw_order_dir is not None and str(raw_order_dir).strip()
        else None
    )

    trade_confidence = _clean_confidence(decision_dict.get("trade_confidence"))
    is_partial = bool(partial_reason) or (record.exception is not None)
    is_actionable = is_actionable_order_type(order_type) and not is_partial

    return StoredAnalysisRecordMeta(
        record_id=path.stem,
        symbol=str(record.meta.symbol or "").strip(),
        timeframe=str(record.meta.timeframe or "").strip(),
        timestamp_ms=int(record.meta.timestamp_local_ms),
        cycle_position=cycle_position,
        direction=direction,
        order_type=order_type,
        order_direction=order_direction,
        trade_confidence=trade_confidence,
        is_actionable=is_actionable,
        is_partial=is_partial,
        file_mtime=file_mtime,
        file_path=str(resolved),
    )


class WebStore:
    """Thread-safe SQLite-backed store for ``jobs`` and ``records_index`` tables."""

    def __init__(self, db_path: Path = WEB_INDEX_DB_PATH) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_JOBS_SCHEMA_SQL)
            conn.executescript(_RECORDS_SCHEMA_SQL)
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(records_index)").fetchall()
            }
            if "order_direction" not in cols:
                conn.execute(
                    "ALTER TABLE records_index ADD COLUMN order_direction TEXT NOT NULL DEFAULT ''"
                )
            conn.commit()

    def upsert_job(
        self,
        *,
        job_id: str,
        kind: JobKind,
        status: JobStatus,
        params: dict[str, Any] | None = None,
        summary: dict[str, Any] | None = None,
        artifact_path: str | None = None,
        created_at_ms: int | None = None,
        updated_at_ms: int | None = None,
    ) -> StoredJobRecord:
        """Insert or update a job row, preserving omitted fields on update."""
        now_ms = now_local_ms()
        resolved_updated = int(updated_at_ms) if updated_at_ms is not None else now_ms

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing_row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            existing = _row_to_job_record(existing_row) if existing_row is not None else None

            resolved_params = (
                dict(params)
                if params is not None
                else (dict(existing.params) if existing is not None else {})
            )
            resolved_summary = (
                dict(summary)
                if summary is not None
                else (dict(existing.summary) if existing is not None else {})
            )
            resolved_artifact = (
                artifact_path
                if artifact_path is not None
                else (existing.artifact_path if existing is not None else None)
            )
            resolved_created = (
                int(created_at_ms)
                if created_at_ms is not None
                else (existing.created_at_ms if existing is not None else resolved_updated)
            )

            params_json = json.dumps(resolved_params, ensure_ascii=False, separators=(",", ":"))
            summary_json = json.dumps(resolved_summary, ensure_ascii=False, separators=(",", ":"))

            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, kind, status, params_json, summary_json,
                    artifact_path, created_at_ms, updated_at_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    kind = excluded.kind,
                    status = excluded.status,
                    params_json = excluded.params_json,
                    summary_json = excluded.summary_json,
                    artifact_path = excluded.artifact_path,
                    created_at_ms = excluded.created_at_ms,
                    updated_at_ms = excluded.updated_at_ms
                """,
                (
                    job_id,
                    kind,
                    status,
                    params_json,
                    summary_json,
                    resolved_artifact,
                    resolved_created,
                    resolved_updated,
                ),
            )
            conn.commit()

        return StoredJobRecord(
            job_id=job_id,
            kind=kind,
            status=status,
            params=resolved_params,
            summary=resolved_summary,
            artifact_path=resolved_artifact,
            created_at_ms=resolved_created,
            updated_at_ms=resolved_updated,
        )

    def get_job(self, job_id: str) -> StoredJobRecord | None:
        """Fetch a single job by ``job_id``, or ``None`` if absent."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return _row_to_job_record(row) if row is not None else None

    def list_jobs(
        self,
        *,
        kind: JobKind | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredJobRecord]:
        """List jobs ordered newest-first, optionally filtered by ``kind``."""
        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))
        with self._lock, contextlib.closing(self._connect()) as conn:
            if kind is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE kind = ?
                    ORDER BY created_at_ms DESC, rowid DESC
                    LIMIT ? OFFSET ?
                    """,
                    (kind, safe_limit, safe_offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    ORDER BY created_at_ms DESC, rowid DESC
                    LIMIT ? OFFSET ?
                    """,
                    (safe_limit, safe_offset),
                ).fetchall()
        return [_row_to_job_record(r) for r in rows]

    def count_jobs(self, *, kind: JobKind | None = None) -> int:
        """Return total persisted job count (optionally filtered by ``kind``)."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            if kind is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM jobs WHERE kind = ?",
                    (kind,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def delete_job(self, job_id: str) -> bool:
        """Delete a job row by ``job_id``. Returns ``True`` if a row was removed."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0

    # ── Historical analysis records index (T4) ───────────────────────────────

    def sync_records_dir(self, records_dir: Path) -> RecordSyncStats:
        """Incrementally synchronize ``records_index`` with ``*.json`` files in *records_dir*.

        Compares ``(record_id, file_mtime, file_path)`` against existing SQLite
        rows so unchanged files are never re-parsed. Corrupt or schema-invalid
        JSON files are tolerated and logged without aborting the sync.
        """
        root = Path(records_dir)
        disk_files: dict[str, tuple[Path, float, str]] = {}
        if root.is_dir():
            for entry in sorted(root.glob("*.json")):
                if not entry.is_file():
                    continue
                try:
                    resolved = entry.resolve()
                    mtime = float(resolved.stat().st_mtime)
                except OSError:
                    continue
                disk_files[entry.stem] = (entry, mtime, str(resolved))

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing_rows = conn.execute(
                "SELECT record_id, file_mtime, file_path FROM records_index"
            ).fetchall()
            existing: dict[str, tuple[float, str]] = {
                str(r["record_id"]): (float(r["file_mtime"]), str(r["file_path"]))
                for r in existing_rows
            }

            deleted_ids = sorted(set(existing) - set(disk_files))
            removed = 0
            if deleted_ids:
                conn.executemany(
                    "DELETE FROM records_index WHERE record_id = ?",
                    [(rid,) for rid in deleted_ids],
                )
                removed = len(deleted_ids)

            added = 0
            updated = 0
            skipped = 0
            failed = 0
            to_upsert: list[StoredAnalysisRecordMeta] = []
            failed_existing_ids: list[str] = []

            for record_id, (path, mtime, resolved_str) in disk_files.items():
                prev = existing.get(record_id)
                if (
                    prev is not None
                    and abs(prev[0] - mtime) < 1e-6
                    and prev[1] == resolved_str
                ):
                    skipped += 1
                    continue

                try:
                    meta = parse_record_file_for_index(path, mtime=mtime)
                except (OSError, json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
                    logger.warning(
                        "Skipping unreadable/corrupt record file %s during index sync: %s",
                        path.name,
                        exc,
                    )
                    failed += 1
                    if prev is not None:
                        failed_existing_ids.append(record_id)
                    continue

                to_upsert.append(meta)
                if prev is None:
                    added += 1
                else:
                    updated += 1

            if failed_existing_ids:
                conn.executemany(
                    "DELETE FROM records_index WHERE record_id = ?",
                    [(rid,) for rid in failed_existing_ids],
                )
                removed += len(failed_existing_ids)

            if to_upsert:
                conn.executemany(
                    """
                    INSERT INTO records_index (
                        record_id, symbol, timeframe, timestamp_ms,
                        cycle_position, direction, order_type, order_direction,
                        trade_confidence, is_actionable, is_partial,
                        file_mtime, file_path
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(record_id) DO UPDATE SET
                        symbol = excluded.symbol,
                        timeframe = excluded.timeframe,
                        timestamp_ms = excluded.timestamp_ms,
                        cycle_position = excluded.cycle_position,
                        direction = excluded.direction,
                        order_type = excluded.order_type,
                        order_direction = excluded.order_direction,
                        trade_confidence = excluded.trade_confidence,
                        is_actionable = excluded.is_actionable,
                        is_partial = excluded.is_partial,
                        file_mtime = excluded.file_mtime,
                        file_path = excluded.file_path
                    """,
                    [
                        (
                            m.record_id,
                            m.symbol,
                            m.timeframe,
                            m.timestamp_ms,
                            m.cycle_position,
                            m.direction,
                            m.order_type,
                            m.order_direction or "",
                            m.trade_confidence,
                            1 if m.is_actionable else 0,
                            1 if m.is_partial else 0,
                            m.file_mtime,
                            m.file_path,
                        )
                        for m in to_upsert
                    ],
                )

            conn.commit()

        return RecordSyncStats(
            scanned=len(disk_files),
            added=added,
            updated=updated,
            removed=removed,
            skipped_unchanged=skipped,
            failed=failed,
        )

    def upsert_record_meta(self, meta: StoredAnalysisRecordMeta) -> None:
        """Insert or update a single ``records_index`` entry."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO records_index (
                    record_id, symbol, timeframe, timestamp_ms,
                    cycle_position, direction, order_type, order_direction,
                    trade_confidence, is_actionable, is_partial,
                    file_mtime, file_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    timeframe = excluded.timeframe,
                    timestamp_ms = excluded.timestamp_ms,
                    cycle_position = excluded.cycle_position,
                    direction = excluded.direction,
                    order_type = excluded.order_type,
                    order_direction = excluded.order_direction,
                    trade_confidence = excluded.trade_confidence,
                    is_actionable = excluded.is_actionable,
                    is_partial = excluded.is_partial,
                    file_mtime = excluded.file_mtime,
                    file_path = excluded.file_path
                """,
                (
                    meta.record_id,
                    meta.symbol,
                    meta.timeframe,
                    meta.timestamp_ms,
                    meta.cycle_position,
                    meta.direction,
                    meta.order_type,
                    meta.order_direction or "",
                    meta.trade_confidence,
                    1 if meta.is_actionable else 0,
                    1 if meta.is_partial else 0,
                    meta.file_mtime,
                    meta.file_path,
                ),
            )
            conn.commit()

    def get_record_meta(self, record_id: str) -> StoredAnalysisRecordMeta | None:
        """Fetch one indexed analysis record by ``record_id``, or ``None``."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM records_index WHERE record_id = ?",
                (record_id,),
            ).fetchone()
        return _row_to_record_meta(row) if row is not None else None

    def list_records(
        self,
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        order_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[StoredAnalysisRecordMeta]]:
        """Query indexed records newest-first with optional filters and pagination."""
        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))

        where_clauses: list[str] = []
        params: list[Any] = []

        sym_query = (symbol or "").strip().lower()
        if sym_query:
            where_clauses.append("LOWER(symbol) LIKE ?")
            params.append(f"%{sym_query}%")

        tf_query = (timeframe or "").strip()
        if tf_query:
            where_clauses.append("timeframe = ?")
            params.append(tf_query)

        if order_only:
            where_clauses.append("is_actionable = 1")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._lock, contextlib.closing(self._connect()) as conn:
            count_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM records_index {where_sql}",
                params,
            ).fetchone()
            total = int(count_row["cnt"]) if count_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT * FROM records_index
                {where_sql}
                ORDER BY timestamp_ms DESC, record_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

        return total, [_row_to_record_meta(r) for r in rows]

    def list_distinct_timeframes(self) -> list[str]:
        """Return distinct timeframes present in ``records_index``."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT DISTINCT timeframe FROM records_index WHERE timeframe != '' ORDER BY timeframe ASC"
            ).fetchall()
        return [str(r["timeframe"]) for r in rows]

    def delete_record_meta(self, record_id: str) -> bool:
        """Remove a row from ``records_index``. Returns ``True`` if deleted."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM records_index WHERE record_id = ?", (record_id,))
            conn.commit()
            return cur.rowcount > 0
