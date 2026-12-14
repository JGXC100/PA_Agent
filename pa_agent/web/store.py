"""Lightweight SQLite store for PA Agent Web persistent job history.

Shared across scanner (T5), backtest (T6), and record indexing (T4) so all
long-running web jobs survive browser refreshes and server restarts without any
external database dependency.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pa_agent.config.paths import WEB_INDEX_DB_PATH
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.schemas import JobKind, JobStatus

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


class WebStore:
    """Thread-safe SQLite-backed store for ``jobs`` metadata and artifact pointers."""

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
