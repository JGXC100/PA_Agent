"""Unit tests for canonical Record ID derivation and stem parity."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.orchestrator.free_chat import FreeChatSession
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta, derive_record_id
from pa_agent.util.threading import CancelToken


def _make_record(
    *,
    year: int = 2026,
    month: int = 12,
    day: int = 8,
    hour: int = 14,
    minute: int = 7,
    second: int = 35,
    symbol: str = "XAUUSD",
    timeframe: str = "15m",
) -> AnalysisRecord:
    local_dt = datetime(year, month, day, hour, minute, second).astimezone()
    ts_ms = int(local_dt.timestamp() * 1000)
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso=local_dt.isoformat(timespec="milliseconds"),
            timestamp_local_ms=ts_ms,
            symbol=symbol,
            timeframe=timeframe,
            bar_count=50,
            ai_provider={"model": "deepseek-chat"},
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=[],
        stage1_response=None,
        stage1_diagnosis=None,
        stage2_messages=[],
        stage2_response=None,
        stage2_decision={"decision": {"order_type": "不下单"}},
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={"prompt_tokens": 0, "completion_tokens": 0},
    )


def test_derive_record_id_uses_minute_not_month():
    """Month (12) and minute (07) differ so %m-vs-%M defects are caught."""
    record = _make_record(
        year=2026,
        month=12,
        day=8,
        hour=14,
        minute=7,
        second=35,
        symbol="XAUUSD",
        timeframe="15m",
    )

    assert derive_record_id(record) == "2026-12-08_14-07-35_XAUUSD_15m"


def test_analysis_record_property_matches_derive_record_id_and_is_read_only():
    record = _make_record()

    assert record.record_id == derive_record_id(record)
    assert record.record_id == "2026-12-08_14-07-35_XAUUSD_15m"
    with pytest.raises((AttributeError, ValidationError)):
        record.record_id = "2026-12-08_00-00-00_XAUUSD_15m"  # type: ignore[misc]


def test_model_dump_excludes_record_id_and_round_trips_under_extra_forbid():
    record = _make_record()

    dumped = record.model_dump()

    assert "record_id" not in dumped
    restored = AnalysisRecord.model_validate(dumped)
    assert restored == record
    assert restored.record_id == record.record_id

    with pytest.raises(ValidationError):
        AnalysisRecord.model_validate({**dumped, "record_id": record.record_id})


class _FakeLLMClient:
    def stream_chat(self, messages, **kwargs) -> AIReply:
        return AIReply(
            content="可以继续观察前高阻力位。",
            reasoning_content="简要推理",
            raw={},
            usage=AIUsage(
                prompt_tokens=12,
                cached_prompt_tokens=0,
                completion_tokens=6,
                total_tokens=18,
            ),
            request_id="req-1",
            latency_ms=10.0,
        )


class _StubLedger:
    def add(self, usage: AIUsage) -> None:
        pass


def test_pending_writer_and_free_chat_share_canonical_record_id_stem(tmp_path: Path):
    record = _make_record(
        year=2026,
        month=12,
        day=8,
        hour=14,
        minute=7,
        second=35,
        symbol="XAUUSD",
        timeframe="15m",
    )
    expected_id = "2026-12-08_14-07-35_XAUUSD_15m"

    full_dir = tmp_path / "full"
    partial_dir = tmp_path / "partial"
    full_writer = PendingWriter(pending_dir=full_dir)
    partial_writer = PendingWriter(pending_dir=partial_dir)

    full_path = full_writer.save_full(record)
    partial_path = partial_writer.save_partial(record, reason="cancelled")

    session = FreeChatSession(
        base_record=record,
        client=_FakeLLMClient(),  # type: ignore[arg-type]
        assembler=object(),  # type: ignore[arg-type]
        pending_writer=full_writer,
        ledger=_StubLedger(),  # type: ignore[arg-type]
    )
    session.send("当前止损放哪里更合理？", CancelToken())

    sidecar_files = list(full_dir.glob("*.followups.jsonl"))
    assert len(sidecar_files) == 1
    sidecar_path = sidecar_files[0]
    sidecar_stem = sidecar_path.name.removesuffix(".followups.jsonl")

    assert full_path.stem == expected_id
    assert partial_path.stem == expected_id
    assert session.record_id == expected_id
    assert sidecar_stem == expected_id
    assert full_path.stem == partial_path.stem == session.record_id == sidecar_stem
