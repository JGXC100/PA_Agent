"""Lightweight SQLite persistence for PA Agent Web background jobs."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pa_agent.config.paths import WEB_INDEX_DB_PATH
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.schemas import JobKind, JobStatus

_VALID_JOB_KINDS: frozenset[str] = frozenset(
    {"analysis", "followup", "scanner", "backtest", "generic"}
)
_VALID_JOB_STATUSES: frozenset[str] = frozenset(
    {"queued", "running", "completed", "cancelled", "failed"}
)

_CREATE_JOBS_TABLE_SQL = """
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
"""

_CREATE_JOBS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_jobs_kind_created
ON jobs (kind, created_at_ms DESC);
"""


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _dumps_json(payload: dict[str, Any]) -> str:
    return json.dumps(
        _sanitize_json(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _loads_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _coerce_kind(value: str) -> JobKind:
    if value in _VALID_JOB_KINDS:
        return cast(JobKind, value)
    return "generic"


def _coerce_status(value: str) -> JobStatus:
    if value in _VALID_JOB_STATUSES:
        return cast(JobStatus, value)
    return "failed"


@dataclass(frozen=True)
class StoredJobRow:
    """Persisted metadata row from the SQLite ``jobs`` table."""

    job_id: str
    kind: JobKind
    status: JobStatus
    params: dict[str, Any]
    summary: dict[str, Any]
    artifact_path: str | None
    created_at_ms: int
    updated_at_ms: int


class WebStore:
    """Thread-safe lightweight SQLite store for Web job history & metadata."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else WEB_INDEX_DB_PATH
        self._lock = threading.Lock()
        self._ensure_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(_CREATE_JOBS_TABLE_SQL)
                conn.execute(_CREATE_JOBS_INDEX_SQL)
                conn.commit()
            finally:
                conn.close()

    def _row_to_model(self, row: sqlite3.Row) -> StoredJobRow:
        return StoredJobRow(
            job_id=str(row["job_id"]),
            kind=_coerce_kind(str(row["kind"])),
            status=_coerce_status(str(row["status"])),
            params=_loads_dict(row["params_json"]),
            summary=_loads_dict(row["summary_json"]),
            artifact_path=(
                str(row["artifact_path"]) if row["artifact_path"] is not None else None
            ),
            created_at_ms=int(row["created_at_ms"]),
            updated_at_ms=int(row["updated_at_ms"]),
        )

    def upsert_job(
        self,
        job_id: str,
        *,
        kind: JobKind,
        status: JobStatus,
        params: dict[str, Any],
        summary: dict[str, Any] | None = None,
        artifact_path: str | None = None,
        created_at_ms: int | None = None,
        updated_at_ms: int | None = None,
    ) -> StoredJobRow:
        """Insert or update one job metadata row, preserving original ``created_at_ms``."""
        now_ms = now_local_ms()
        resolved_updated = int(updated_at_ms) if updated_at_ms is not None else now_ms
        params_json = _dumps_json(params)
        summary_json = _dumps_json(summary or {})

        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT created_at_ms, artifact_path FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if created_at_ms is not None:
                    resolved_created = int(created_at_ms)
                elif existing is not None:
                    resolved_created = int(existing["created_at_ms"])
                else:
                    resolved_created = resolved_updated

                resolved_artifact = (
                    artifact_path
                    if artifact_path is not None
                    else (
                        str(existing["artifact_path"])
                        if existing is not None and existing["artifact_path"] is not None
                        else None
                    )
                )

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
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                assert row is not None
                return self._row_to_model(row)
            finally:
                conn.close()

    def get_job(self, job_id: str) -> StoredJobRow | None:
        """Fetch one persisted job row by ``job_id``."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                return self._row_to_model(row) if row is not None else None
            finally:
                conn.close()

    def list_jobs(
        self,
        *,
        kind: JobKind | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredJobRow]:
        """List persisted jobs newest-first, optionally filtered by ``kind``."""
        cap = max(1, min(int(limit), 500))
        skip = max(0, int(offset))
        with self._lock:
            conn = self._connect()
            try:
                if kind is not None:
                    rows = conn.execute(
                        """
                        SELECT * FROM jobs
                        WHERE kind = ?
                        ORDER BY created_at_ms DESC, job_id DESC
                        LIMIT ? OFFSET ?
                        """,
                        (kind, cap, skip),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM jobs
                        ORDER BY created_at_ms DESC, job_id DESC
                        LIMIT ? OFFSET ?
                        """,
                        (cap, skip),
                    ).fetchall()
                return [self._row_to_model(r) for r in rows]
            finally:
                conn.close()
