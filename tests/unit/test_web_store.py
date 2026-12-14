"""Unit tests for lightweight SQLite WebStore (jobs persistence)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from pa_agent.web.store import StoredJobRow, WebStore


def test_web_store_creates_exact_jobs_schema_and_round_trips_records(tmp_path: Path) -> None:
    db_path = tmp_path / "web_index.db"
    store = WebStore(db_path=db_path)

    # Verify exact table columns expected across T5/T6
    with sqlite3.connect(str(db_path)) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()]
    assert cols == [
        "job_id",
        "kind",
        "status",
        "params_json",
        "summary_json",
        "artifact_path",
        "created_at_ms",
        "updated_at_ms",
    ]

    created = store.upsert_job(
        "bt-001",
        kind="backtest",
        status="queued",
        params={"symbol": "600519", "timeframe": "1d", "engine": "prefilter"},
        summary={"total_evaluations": 0},
        created_at_ms=1_700_000_000_000,
        updated_at_ms=1_700_000_000_000,
    )
    assert isinstance(created, StoredJobRow)
    assert created.job_id == "bt-001"
    assert created.status == "queued"
    assert created.artifact_path is None

    # Update preserves created_at_ms and advances updated_at_ms + summary + artifact_path
    updated = store.upsert_job(
        "bt-001",
        kind="backtest",
        status="completed",
        params={"symbol": "600519", "timeframe": "1d", "engine": "prefilter"},
        summary={"filled_trades": 5, "win_rate": 0.6, "profit_factor": float("nan")},
        artifact_path=str(tmp_path / "bt-001.result.json"),
        updated_at_ms=1_700_000_005_000,
    )
    assert updated.created_at_ms == 1_700_000_000_000
    assert updated.updated_at_ms == 1_700_000_005_000
    assert updated.status == "completed"
    assert updated.summary["filled_trades"] == 5
    # NaN is sanitized to None so JSON stays valid
    assert updated.summary["profit_factor"] is None

    fetched = store.get_job("bt-001")
    assert fetched == updated
    assert store.get_job("missing-job") is None


def test_web_store_lists_jobs_filtered_by_kind_and_paginated(tmp_path: Path) -> None:
    store = WebStore(db_path=tmp_path / "web_index.db")
    store.upsert_job(
        "bt-1",
        kind="backtest",
        status="completed",
        params={"symbol": "600519"},
        summary={"filled_trades": 2},
        created_at_ms=1000,
        updated_at_ms=1000,
    )
    store.upsert_job(
        "scan-1",
        kind="scanner",
        status="completed",
        params={"mode": "funnel"},
        summary={"actionable": 3},
        created_at_ms=2000,
        updated_at_ms=2000,
    )
    store.upsert_job(
        "bt-2",
        kind="backtest",
        status="running",
        params={"symbol": "300750"},
        summary={"filled_trades": 0},
        created_at_ms=3000,
        updated_at_ms=3000,
    )
    store.upsert_job(
        "bt-3",
        kind="backtest",
        status="cancelled",
        params={"symbol": "000001"},
        summary={"filled_trades": 1},
        created_at_ms=4000,
        updated_at_ms=4000,
    )

    all_bt = store.list_jobs(kind="backtest", limit=10, offset=0)
    assert [j.job_id for j in all_bt] == ["bt-3", "bt-2", "bt-1"]

    paged_bt = store.list_jobs(kind="backtest", limit=1, offset=1)
    assert [j.job_id for j in paged_bt] == ["bt-2"]

    all_jobs = store.list_jobs(limit=10, offset=0)
    assert [j.job_id for j in all_jobs] == ["bt-3", "bt-2", "scan-1", "bt-1"]

    scanner_jobs = store.list_jobs(kind="scanner", limit=10, offset=0)
    assert [j.job_id for j in scanner_jobs] == ["scan-1"]
