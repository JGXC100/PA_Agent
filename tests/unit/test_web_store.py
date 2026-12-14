"""Unit tests for the shared lightweight SQLite WebStore (jobs & records_index tables)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pa_agent.web.store import (
    RecordSyncStats,
    StoredAnalysisRecordMeta,
    StoredJobRecord,
    WebStore,
)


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


def _make_record_json(
    *,
    symbol: str,
    timeframe: str,
    timestamp_ms: int,
    cycle_position: str = "broad_channel",
    direction: str = "bullish",
    order_type: str = "限价单",
    order_direction: str | None = "做多",
    trade_confidence: int | None = 78,
    partial_reason: str | None = None,
    legacy_fallback: bool = False,
) -> dict[str, Any]:
    ai_provider: dict[str, Any] = {}
    stage1_resp: dict[str, Any] = {"content": "{}", "reasoning_content": "s1"}
    stage2_dec: dict[str, Any] | None = {
        "decision": {
            "order_type": order_type,
            "order_direction": order_direction,
            "trade_confidence": trade_confidence,
        },
        "diagnosis_summary": {
            "cycle_position": cycle_position,
            "direction": direction,
        },
    }
    if legacy_fallback:
        ai_provider["backup_glm_api_key"] = "****9999"
        ai_provider["fallbacks"] = [{"model": "glm-4-flash"}]
        stage1_resp["fallback_provider"] = "legacy-gw"
        stage2_dec["lite_mode"] = True

    payload: dict[str, Any] = {
        "meta": {
            "timestamp_local_iso": "2026-12-10T10:00:00+08:00",
            "timestamp_local_ms": timestamp_ms,
            "symbol": symbol,
            "timeframe": timeframe,
            "bar_count": 2,
            "ai_provider": ai_provider,
            "decision_stance": "balanced",
        },
        "kline_data": [
            {
                "seq": 1,
                "ts_open": 1_760_235_300 if legacy_fallback else 1_760_235_300_000,
                "open": 10.0,
                "high": 10.5,
                "low": 9.8,
                "close": 10.4,
                "volume": 1000.0,
                "closed": True,
            },
        ],
        "htf_text": "",
        "stage1_messages": [],
        "stage1_response": stage1_resp,
        "stage1_diagnosis": {
            "cycle_position": cycle_position,
            "direction": direction,
            "gate_result": "proceed",
        },
        "stage2_messages": [],
        "stage2_response": {"content": "{}", "reasoning_content": "s2"} if partial_reason is None else None,
        "stage2_decision": None if partial_reason is not None else stage2_dec,
        "strategy_files_used": [],
        "experience_loaded": [],
        "exception": {"type": "network_error", "message": "timeout"} if partial_reason else None,
        "usage_total": {"prompt_tokens": 100, "completion_tokens": 50},
    }
    if partial_reason is not None:
        payload["_partial_reason"] = partial_reason
    return payload


def test_web_store_records_index_incremental_sync_handles_legacy_partial_and_corrupt(
    tmp_path: Path,
) -> None:
    store = WebStore(tmp_path / "web_index.db")
    records_dir = tmp_path / "pending"
    records_dir.mkdir()

    web_file = records_dir / "2026-12-12_15-00-00_300725_1d.json"
    web_file.write_text(
        json.dumps(
            _make_record_json(
                symbol="300725",
                timeframe="1d",
                timestamp_ms=1_797_058_800_000,
                cycle_position="broad_channel",
                direction="bullish",
                order_type="限价单",
                order_direction="做多",
                trade_confidence=82,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    legacy_file = records_dir / "2026-10-12_10-30-00_XAUUSDm_15m.json"
    legacy_file.write_text(
        json.dumps(
            _make_record_json(
                symbol="XAUUSDm",
                timeframe="15m",
                timestamp_ms=1_760_236_200_000,
                cycle_position="正常通道",
                direction="bearish",
                order_type="突破单",
                order_direction="做空",
                trade_confidence=75,
                legacy_fallback=True,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    no_order_file = records_dir / "2026-12-11_14-00-00_600519_1d.json"
    no_order_file.write_text(
        json.dumps(
            _make_record_json(
                symbol="600519",
                timeframe="1d",
                timestamp_ms=1_796_968_800_000,
                cycle_position="trading_range",
                direction="neutral",
                order_type="不下单",
                order_direction=None,
                trade_confidence=45,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    partial_file = records_dir / "2026-12-10_09-45-00_000001_1h.json"
    partial_file.write_text(
        json.dumps(
            _make_record_json(
                symbol="000001",
                timeframe="1h",
                timestamp_ms=1_796_867_100_000,
                cycle_position="tight_channel",
                direction="bullish",
                partial_reason="stage2_timeout",
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Corrupt & invalid JSON files must be tolerated without failing sync
    (records_dir / "corrupt_syntax.json").write_text("{not-valid-json", encoding="utf-8")
    (records_dir / "wrong_schema.json").write_text('{"hello": "world"}', encoding="utf-8")
    # Companion followups sidecar must not be treated as a record json
    (records_dir / "2026-12-12_15-00-00_300725_1d.followups.jsonl").write_text(
        '{"turn":1}\n', encoding="utf-8"
    )

    first_sync = store.sync_records_dir(records_dir)
    assert isinstance(first_sync, RecordSyncStats)
    assert first_sync.added == 4
    assert first_sync.updated == 0
    assert first_sync.removed == 0
    assert first_sync.skipped_unchanged == 0
    assert first_sync.failed == 2

    # Second sync with unchanged mtimes skips JSON parsing completely
    second_sync = store.sync_records_dir(records_dir)
    assert second_sync.added == 0
    assert second_sync.updated == 0
    assert second_sync.removed == 0
    assert second_sync.skipped_unchanged == 4

    # Verify parsed partial record metadata
    partial_meta = store.get_record_meta("2026-12-10_09-45-00_000001_1h")
    assert isinstance(partial_meta, StoredAnalysisRecordMeta)
    assert partial_meta.is_partial is True
    assert partial_meta.is_actionable is False
    assert partial_meta.order_type == "不下单"

    # Update one file (bump mtime + change trade_confidence) and delete another
    updated_payload = _make_record_json(
        symbol="600519",
        timeframe="1d",
        timestamp_ms=1_796_968_800_000,
        cycle_position="broad_channel",
        direction="bullish",
        order_type="市价单",
        order_direction="做多",
        trade_confidence=91,
    )
    no_order_file.write_text(json.dumps(updated_payload, ensure_ascii=False), encoding="utf-8")
    new_mtime = no_order_file.stat().st_mtime + 10.0
    os.utime(no_order_file, (new_mtime, new_mtime))
    partial_file.unlink()

    third_sync = store.sync_records_dir(records_dir)
    assert third_sync.added == 0
    assert third_sync.updated == 1
    assert third_sync.removed == 1
    assert third_sync.skipped_unchanged == 2

    refreshed = store.get_record_meta("2026-12-11_14-00-00_600519_1d")
    assert refreshed is not None
    assert refreshed.is_actionable is True
    assert refreshed.order_type == "市价单"
    assert refreshed.trade_confidence == 91
    assert store.get_record_meta("2026-12-10_09-45-00_000001_1h") is None


def test_web_store_records_list_filters_paginates_and_deletes(tmp_path: Path) -> None:
    store = WebStore(tmp_path / "web_index.db")
    records_dir = tmp_path / "pending"
    records_dir.mkdir()

    fixtures = [
        ("2026-12-01_10-00-00_300725_1d", "300725", "1d", 1_796_100_000_000, "限价单", "做多", 80),
        ("2026-12-02_10-00-00_300725_1h", "300725", "1h", 1_796_200_000_000, "不下单", None, 40),
        ("2026-12-03_10-00-00_XAUUSDm_15m", "XAUUSDm", "15m", 1_796_300_000_000, "突破单", "做空", 76),
        ("2026-12-04_10-00-00_600519_1d", "600519", "1d", 1_796_400_000_000, "市价单", "做多", 88),
    ]
    for rid, sym, tf, ts_ms, otype, odir, conf in fixtures:
        (records_dir / f"{rid}.json").write_text(
            json.dumps(
                _make_record_json(
                    symbol=sym,
                    timeframe=tf,
                    timestamp_ms=ts_ms,
                    order_type=otype,
                    order_direction=odir,
                    trade_confidence=conf,
                ),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    store.sync_records_dir(records_dir)

    total_all, all_items = store.list_records(limit=10, offset=0)
    assert total_all == 4
    assert [it.record_id for it in all_items] == [
        "2026-12-04_10-00-00_600519_1d",
        "2026-12-03_10-00-00_XAUUSDm_15m",
        "2026-12-02_10-00-00_300725_1h",
        "2026-12-01_10-00-00_300725_1d",
    ]

    # Case-insensitive symbol substring filter
    total_xau, xau_items = store.list_records(symbol="xau")
    assert total_xau == 1
    assert xau_items[0].symbol == "XAUUSDm"

    # Timeframe exact filter + pagination
    total_1d, page1 = store.list_records(timeframe="1d", limit=1, offset=0)
    assert total_1d == 2
    assert len(page1) == 1
    assert page1[0].symbol == "600519"
    _, page2 = store.list_records(timeframe="1d", limit=1, offset=1)
    assert len(page2) == 1
    assert page2[0].symbol == "300725"

    # Actionable/order-only filter
    total_orders, order_items = store.list_records(order_only=True)
    assert total_orders == 3
    assert all(it.is_actionable for it in order_items)

    # Distinct timeframes
    assert set(store.list_distinct_timeframes()) == {"1d", "1h", "15m"}

    # Delete row
    assert store.delete_record_meta("2026-12-03_10-00-00_XAUUSDm_15m") is True
    assert store.delete_record_meta("2026-12-03_10-00-00_XAUUSDm_15m") is False
    total_after, _ = store.list_records()
    assert total_after == 3

