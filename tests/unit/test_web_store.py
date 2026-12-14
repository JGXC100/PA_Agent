"""Unit tests for the shared lightweight SQLite WebStore (jobs table)."""
from __future__ import annotations

from pathlib import Path

from pa_agent.web.store import StoredJobRecord, WebStore


def test_web_store_upsert_get_update_preserves_metadata_and_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "web_index.db"
    store = WebStore(db_path)

    created = store.upsert_job(
        job_id="scan-001",
        kind="scanner",
        status="running",
        params={"mode": "funnel", "source": "ashare", "timeframe": "1d"},
        summary={"total_symbols": 10, "fast_scanned": 0},
        artifact_path=None,
        created_at_ms=1_700_000_001_000,
        updated_at_ms=1_700_000_001_000,
    )
    assert isinstance(created, StoredJobRecord)
    assert created.job_id == "scan-001"
    assert created.kind == "scanner"
    assert created.status == "running"
    assert created.params["mode"] == "funnel"
    assert created.summary["total_symbols"] == 10
    assert created.artifact_path is None

    # Update status, summary, and artifact_path while omitting params & created_at_ms
    updated = store.upsert_job(
        job_id="scan-001",
        kind="scanner",
        status="completed",
        summary={"total_symbols": 10, "fast_scanned": 6, "deep_actionable_orders": 2},
        artifact_path="logs/scanner/scan-001.summary.json",
        updated_at_ms=1_700_000_005_000,
    )
    assert updated.status == "completed"
    assert updated.params == {"mode": "funnel", "source": "ashare", "timeframe": "1d"}
    assert updated.summary["deep_actionable_orders"] == 2
    assert updated.artifact_path == "logs/scanner/scan-001.summary.json"
    assert updated.created_at_ms == 1_700_000_001_000
    assert updated.updated_at_ms == 1_700_000_005_000

    # Updating status alone preserves existing artifact_path and summary
    re_updated = store.upsert_job(
        job_id="scan-001",
        kind="scanner",
        status="cancelled",
        updated_at_ms=1_700_000_006_000,
    )
    assert re_updated.artifact_path == "logs/scanner/scan-001.summary.json"
    assert re_updated.summary["deep_actionable_orders"] == 2

    # Fresh instance against the same SQLite DB reads back persisted state
    reopened = WebStore(db_path)
    loaded = reopened.get_job("scan-001")
    assert loaded == re_updated
    assert reopened.get_job("does-not-exist") is None


def test_web_store_list_jobs_filters_by_kind_sorts_newest_first_and_paginates(
    tmp_path: Path,
) -> None:
    store = WebStore(tmp_path / "web_index.db")

    store.upsert_job(
        job_id="scan-a",
        kind="scanner",
        status="completed",
        params={"mode": "prefilter"},
        summary={"total_symbols": 3},
        created_at_ms=1000,
        updated_at_ms=1000,
    )
    store.upsert_job(
        job_id="bt-a",
        kind="backtest",
        status="completed",
        params={"symbol": "600519"},
        summary={"filled_trades": 4},
        created_at_ms=2000,
        updated_at_ms=2000,
    )
    store.upsert_job(
        job_id="scan-b",
        kind="scanner",
        status="cancelled",
        params={"mode": "fast"},
        summary={"total_symbols": 5},
        created_at_ms=3000,
        updated_at_ms=3000,
    )
    store.upsert_job(
        job_id="scan-c",
        kind="scanner",
        status="running",
        params={"mode": "funnel"},
        summary={"total_symbols": 100},
        created_at_ms=4000,
        updated_at_ms=4000,
    )

    assert store.count_jobs() == 4
    assert store.count_jobs(kind="scanner") == 3
    assert store.count_jobs(kind="backtest") == 1

    all_jobs = store.list_jobs(limit=10)
    assert [j.job_id for j in all_jobs] == ["scan-c", "scan-b", "bt-a", "scan-a"]

    scanner_page1 = store.list_jobs(kind="scanner", limit=2, offset=0)
    assert [j.job_id for j in scanner_page1] == ["scan-c", "scan-b"]

    scanner_page2 = store.list_jobs(kind="scanner", limit=2, offset=2)
    assert [j.job_id for j in scanner_page2] == ["scan-a"]

    assert store.delete_job("scan-b") is True
    assert store.delete_job("scan-b") is False
    assert store.count_jobs(kind="scanner") == 2
