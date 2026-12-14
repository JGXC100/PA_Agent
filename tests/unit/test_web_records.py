"""Tests for PA Agent Web Historical Records Index, Replay, and Streaming Follow-Up API."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from pa_agent.ai.provider import AIReply, AIUsage, CancelledError
from pa_agent.config.settings import AIProviderSettings, Settings
from pa_agent.records.schema import FollowupTurn
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.errors import WebAPIError
from pa_agent.web.jobs import JobManager
from pa_agent.web.records_service import RecordsService, validate_record_id
from pa_agent.web.store import WebStore

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _build_ashare_klines_newest_first(count: int = 35, *, limit_up_k1: bool = True) -> list[dict[str, Any]]:
    start = datetime(2026, 2, 1, 0, 0, tzinfo=_CN_TZ)
    asc: list[dict[str, Any]] = []
    price = 20.0
    for idx in range(count):
        ts_ms = int((start + timedelta(days=idx)).timestamp() * 1000)
        if limit_up_k1 and idx == count - 1:
            # 10% main-board limit up for 600519
            prev_close = price
            close = round(prev_close * 1.10, 2)
            o = round(prev_close * 1.02, 2)
            h = close
            lo = round(prev_close * 1.01, 2)
            pct = round((close - prev_close) / prev_close * 100.0, 2)
        else:
            o = round(price, 2)
            close = round(price + (0.15 if idx % 3 != 0 else -0.05), 2)
            h = round(max(o, close) + 0.12, 2)
            lo = round(min(o, close) - 0.10, 2)
            pct = round((close - price) / price * 100.0, 2) if idx > 0 else 0.0
        price = close
        asc.append(
            {
                "seq": count - idx,
                "ts_open": ts_ms,
                "open": o,
                "high": h,
                "low": lo,
                "close": close,
                "volume": 120_000.0 + idx * 1000.0,
                "amount": close * (120_000.0 + idx * 1000.0),
                "pct_chg": pct,
                "closed": True,
            }
        )
    return list(reversed(asc))


def _make_full_record_dict(
    *,
    symbol: str = "600519",
    timeframe: str = "1d",
    timestamp_ms: int = 1_797_100_000_000,
    order_type: str = "限价单",
    order_direction: str | None = "做多",
    trade_confidence: int | None = 84,
    legacy_seconds_ts: bool = False,
    partial_reason: str | None = None,
) -> dict[str, Any]:
    if legacy_seconds_ts:
        # Legacy PyQt6 desktop fixture storing ts_open in Unix seconds (not ms)
        base_sec = 1_760_200_000
        klines = [
            {
                "seq": 30 - i,
                "ts_open": base_sec + i * 900,
                "open": 2640.0 + i * 0.5,
                "high": 2642.0 + i * 0.5,
                "low": 2639.0 + i * 0.5,
                "close": 2641.0 + i * 0.5,
                "volume": 500.0 + i * 10.0,
                "closed": True,
            }
            for i in range(30)
        ]
        klines.reverse()  # newest-first
    else:
        klines = _build_ashare_klines_newest_first(35, limit_up_k1=(symbol == "600519"))

    stage2_decision: dict[str, Any] | None = None
    if partial_reason is None:
        stage2_decision = {
            "diagnosis_summary": {
                "cycle_position": "broad_channel",
                "direction": "bullish" if order_direction != "做空" else "bearish",
                "market_phase": "stable",
                "key_signals": ["均线多头排列", "回踩 EMA20 支撑"],
            },
            "decision": {
                "order_type": order_type,
                "order_direction": order_direction,
                "entry_price": 23.10 if not legacy_seconds_ts else 2652.0,
                "stop_loss_price": 22.20 if not legacy_seconds_ts else 2644.0,
                "take_profit_price": 25.00 if not legacy_seconds_ts else 2668.0,
                "take_profit_price_2": 26.20 if not legacy_seconds_ts else 2678.0,
                "trade_confidence": trade_confidence,
                "diagnosis_confidence": 82,
                "estimated_win_rate": 58,
                "reasoning": "宽幅上涨通道回踩支撑企稳, 满足交易者方程。",
                "watch_points": ["关注前高阻力反应"],
                "invalidation_condition": "跌破前低结构支撑",
            },
            "decision_trace": [
                {
                    "node_id": "3.1",
                    "section": "3. 市场周期",
                    "question": "是否处于宽幅上涨通道?",
                    "answer": "是",
                    "reason": "高低点抬升且回调有买盘承接",
                    "bar_range": "K20-K1",
                },
                {
                    "node_id": "14.1",
                    "section": "14. 终局判定",
                    "question": "交易者方程是否满足正期望?",
                    "answer": "是",
                    "reason": "盈亏比 > 2 且胜率合理",
                    "bar_range": "K1",
                },
            ],
            "terminal": {
                "node_id": "14.1",
                "outcome": "trade" if order_type != "不下单" else "wait",
                "label": "执行限价多单计划" if order_type != "不下单" else "继续观望",
            },
        }

    payload: dict[str, Any] = {
        "meta": {
            "timestamp_local_iso": "2026-12-13T15:05:00+08:00",
            "timestamp_local_ms": timestamp_ms,
            "symbol": symbol,
            "timeframe": timeframe,
            "bar_count": len(klines),
            "ai_provider": (
                {"backup_glm_api_key": "****1234", "fallbacks": [{"model": "glm-4-flash"}]}
                if legacy_seconds_ts
                else {}
            ),
            "decision_stance": "balanced",
        },
        "kline_data": klines,
        "htf_text": "周线: 上涨趋势",
        "stage1_messages": [{"role": "user", "content": "stage1"}],
        "stage1_response": {
            "content": '{"cycle_position":"broad_channel","direction":"bullish","gate_result":"proceed"}',
            "reasoning_content": "阶段一推理: 识别宽幅上涨通道。",
        },
        "stage1_diagnosis": {
            "cycle_position": "broad_channel",
            "direction": "bullish" if order_direction != "做空" else "bearish",
            "market_phase": "stable",
            "gate_result": "proceed",
            "diagnosis_confidence": 82,
            "support_levels": ["21.8-22.3"],
            "resistance_levels": ["25.4-25.8"],
            "gate_trace": [
                {
                    "node_id": "1.1",
                    "section": "1. 数据与闸门",
                    "question": "结构是否清晰可交易?",
                    "answer": "是",
                    "reason": "趋势通道边界清晰",
                    "bar_range": "K30-K1",
                }
            ],
        },
        "stage2_messages": [{"role": "user", "content": "stage2"}],
        "stage2_response": (
            {"content": "{}", "reasoning_content": "阶段二推理: 制定三价风控。"}
            if partial_reason is None
            else None
        ),
        "stage2_decision": stage2_decision,
        "strategy_files_used": ["上涨通道交易策略.txt"],
        "experience_loaded": [],
        "exception": (
            {"type": "timeout", "stage": "stage2", "message": "Stage 2 timed out"}
            if partial_reason
            else None
        ),
        "usage_total": {
            "prompt_tokens": 1200,
            "cached_prompt_tokens": 800,
            "completion_tokens": 300,
            "total_tokens": 1500,
        },
    }
    if partial_reason is not None:
        payload["_partial_reason"] = partial_reason
    return payload


def _make_test_app(
    tmp_path: Path,
    *,
    llm_client_factory: Any = None,
    settings: Settings | None = None,
) -> tuple[Any, Path, WebStore]:
    records_dir = tmp_path / "records_pending"
    records_dir.mkdir(parents=True, exist_ok=True)
    store = WebStore(tmp_path / "web_index.db")
    job_manager = JobManager(max_workers=4, keepalive_interval_s=0.1)
    resolved_settings = settings or Settings(
        provider=AIProviderSettings(
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key="sk-secret-test-key-9876",
        )
    )
    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_manager,
        web_store=store,
        records_dir=records_dir,
        static_dir=None,
    )
    app.state.records_service = RecordsService(
        store=store,
        job_manager=job_manager,
        records_dir=records_dir,
        settings_loader=lambda: resolved_settings,
        llm_client_factory=llm_client_factory,
    )
    return app, records_dir, store


def test_list_filter_paginate_and_startup_sync_records(tmp_path: Path) -> None:
    app, records_dir, store = _make_test_app(tmp_path)

    # Pre-seed two records before startup lifespan runs
    rid_ashare = "2026-12-13_15-05-00_600519_1d"
    rid_legacy = "2026-10-12_10-30-00_XAUUSDm_15m"
    (records_dir / f"{rid_ashare}.json").write_text(
        json.dumps(
            _make_full_record_dict(
                symbol="600519",
                timeframe="1d",
                timestamp_ms=1_797_145_500_000,
                order_type="限价单",
                order_direction="做多",
                trade_confidence=84,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (records_dir / f"{rid_ashare}.followups.jsonl").write_text(
        json.dumps(
            FollowupTurn(
                turn=1,
                ts_ms=1_797_145_600_000,
                user="支撑有效吗?",
                ai_content="支撑有效。",
                ai_reasoning="观察 K1 阳线实体。",
                usage={"prompt_tokens": 50, "cached_prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 60},
                cancelled=False,
            ).model_dump(),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (records_dir / f"{rid_legacy}.json").write_text(
        json.dumps(
            _make_full_record_dict(
                symbol="XAUUSDm",
                timeframe="15m",
                timestamp_ms=1_760_236_200_000,
                order_type="不下单",
                order_direction=None,
                trade_confidence=52,
                legacy_seconds_ts=True,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # Startup lifespan automatically indexed pre-existing files
        assert store.get_record_meta(rid_ashare) is not None
        assert store.get_record_meta(rid_legacy) is not None

        # Externally dropped file (e.g. from PyQt6 desktop app) appears immediately on GET
        rid_partial = "2026-12-12_09-30-00_300725_1h"
        (records_dir / f"{rid_partial}.json").write_text(
            json.dumps(
                _make_full_record_dict(
                    symbol="300725",
                    timeframe="1h",
                    timestamp_ms=1_797_039_000_000,
                    partial_reason="stage2_timeout",
                ),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        resp = client.get("/api/records?limit=2&offset=0")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 3
        assert len(body["items"]) == 2
        assert body["items"][0]["record_id"] == rid_ashare
        assert body["items"][0]["followup_count"] == 1
        assert body["items"][0]["is_actionable"] is True
        assert body["items"][0]["order_direction"] == "做多"
        assert body["items"][1]["record_id"] == rid_partial
        assert body["items"][1]["is_partial"] is True
        assert set(body["available_timeframes"]) == {"1d", "1h", "15m"}

        # Filter by actionable orders only
        resp_orders = client.get("/api/records?order_only=true")
        assert resp_orders.status_code == 200
        orders_body = resp_orders.json()
        assert orders_body["total"] == 1
        assert orders_body["items"][0]["record_id"] == rid_ashare

        # Filter by symbol substring + timeframe
        resp_sym = client.get("/api/records?symbol=xau&tf=15m")
        assert resp_sym.status_code == 200
        sym_body = resp_sym.json()
        assert sym_body["total"] == 1
        assert sym_body["items"][0]["record_id"] == rid_legacy


def test_get_record_detail_replays_ashare_legacy_seconds_and_partial_safely(
    tmp_path: Path,
) -> None:
    app, records_dir, _ = _make_test_app(tmp_path)

    rid_ashare = "2026-12-13_15-05-00_600519_1d"
    (records_dir / f"{rid_ashare}.json").write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )
    # Include one valid turn and one corrupted line to ensure tolerance
    (records_dir / f"{rid_ashare}.followups.jsonl").write_text(
        json.dumps(
            FollowupTurn(
                turn=1,
                ts_ms=1_797_100_100_000,
                user="止损放哪里更安全?",
                ai_content="放在 22.20 前低下方。",
                ai_reasoning="分析支撑带宽度。",
                usage={"prompt_tokens": 100, "cached_prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 125},
                cancelled=False,
            ).model_dump(),
            ensure_ascii=False,
        )
        + "\n{broken-jsonl-line\n",
        encoding="utf-8",
    )

    rid_legacy = "2026-10-12_10-30-00_XAUUSDm_15m"
    (records_dir / f"{rid_legacy}.json").write_text(
        json.dumps(
            _make_full_record_dict(
                symbol="XAUUSDm",
                timeframe="15m",
                timestamp_ms=1_760_236_200_000,
                legacy_seconds_ts=True,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rid_partial = "2026-12-12_09-30-00_300725_1h"
    (records_dir / f"{rid_partial}.json").write_text(
        json.dumps(
            _make_full_record_dict(
                symbol="300725",
                timeframe="1h",
                partial_reason="stage2_timeout",
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # 1. A-share full record replay
        r1 = client.get(f"/api/records/{rid_ashare}")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["record_id"] == rid_ashare
        assert d1["symbol"] == "600519"
        assert d1["suggested_source"] == "ashare"
        assert d1["is_partial"] is False
        assert len(d1["bars"]) == 35
        # Strictly ascending Unix seconds for Lightweight Charts
        times = [b["time"] for b in d1["bars"]]
        assert times == sorted(times)
        assert times[-1] > 1_700_000_000
        # Warmed up EMA20 and ATR14 on newest bar
        assert d1["bars"][-1]["ema20"] is not None
        assert d1["bars"][-1]["atr14"] is not None
        # A-share limit-up tag detected on K1
        assert d1["bars"][-1]["limit_label"] == "涨停"
        # Projected analysis overlays & trace ready for DecisionCard / KlineChart / DecisionTraceTimeline
        assert d1["analysis"]["record_id"] == rid_ashare
        assert d1["analysis"]["decision"]["actionable"] is True
        assert len(d1["analysis"]["chart_overlays"]["price_lines"]) == 4
        assert len(d1["analysis"]["chart_overlays"]["zones"]) >= 2
        assert d1["analysis"]["trace"]["total_nodes"] >= 2
        # Persisted followup loaded, malformed line tolerated
        assert len(d1["followups"]) == 1
        assert d1["followups"][0]["user"] == "止损放哪里更安全?"

        # 2. Legacy desktop record with seconds ts_open (must NOT be divided by 1000!)
        r2 = client.get(f"/api/records/{rid_legacy}")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["suggested_source"] == "tradingview"
        assert len(d2["bars"]) == 30
        assert d2["bars"][0]["time"] == 1_760_200_000
        assert d2["bars"][0]["ts_open_ms"] == 1_760_200_000_000
        # Non-A-share symbol must not receive false A-share limit labels
        assert all(b["limit_label"] == "" for b in d2["bars"])

        # 3. Partial record with _partial_reason loads safely
        r3 = client.get(f"/api/records/{rid_partial}")
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["is_partial"] is True
        assert d3["partial_reason"] == "stage2_timeout"

        # 4. Unknown record -> 404; path traversal -> 400
        assert client.get("/api/records/does_not_exist").status_code == 404
        assert client.get("/api/records/..%5Csecret").status_code == 400
        assert client.get("/api/records/bad..id").status_code == 400
        for bad_id in ("../secret", "a/b", "a\\b", ".hidden", "   "):
            with pytest.raises(WebAPIError) as exc_info:
                validate_record_id(bad_id)
            assert exc_info.value.status_code == 400


def test_delete_record_removes_json_followups_and_index_entry(tmp_path: Path) -> None:
    app, records_dir, store = _make_test_app(tmp_path)

    rid = "2026-12-13_15-05-00_600519_1d"
    json_path = records_dir / f"{rid}.json"
    followup_path = records_dir / f"{rid}.followups.jsonl"
    json_path.write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )
    followup_path.write_text('{"turn":1,"ts_ms":1,"user":"hi","ai_content":"ok","ai_reasoning":null,"usage":{},"cancelled":false}\n', encoding="utf-8")

    with TestClient(app) as client:
        assert client.get("/api/records").json()["total"] == 1

        del_resp = client.delete(f"/api/records/{rid}")
        assert del_resp.status_code == 200
        del_body = del_resp.json()
        assert del_body["record_id"] == rid
        assert del_body["deleted"] is True
        assert del_body["removed_followup_file"] is True

        assert not json_path.exists()
        assert not followup_path.exists()
        assert store.get_record_meta(rid) is None
        assert client.get("/api/records").json()["total"] == 0
        assert client.get(f"/api/records/{rid}").status_code == 404
        assert client.delete(f"/api/records/{rid}").status_code == 404
        assert client.delete("/api/records/..%5Cevil").status_code == 400


def _parse_sse_frames(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    frames: list[tuple[int, str, dict[str, Any]]] = []
    for raw_block in body.split("\n\n"):
        block = raw_block.strip()
        if not block or block.startswith(":"):
            continue
        eid = 0
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                eid = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((eid, event_name, json.loads("\n".join(data_lines))))
    return frames


class _FakeFollowupLLMClient:
    """Fake streaming LLMClient recording messages and emitting reasoning/content chunks."""

    def __init__(
        self,
        *,
        reasoning_chunks: list[str] | None = None,
        content_chunks: list[str] | None = None,
        wait_for_cancel: bool = False,
        started_event: threading.Event | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self._reasoning_chunks = reasoning_chunks or ["先核对支撑位", ", 再确认止损距离。"]
        self._content_chunks = content_chunks or ["限价单挂在回踩位", ", 风险回报更优。"]
        self._wait_for_cancel = wait_for_cancel
        self._started_event = started_event
        self._raise_error = raise_error

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Any = None,
        on_content_token: Any = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: Any = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        _ = (thinking, reasoning_effort, timeout_s)
        self.calls.append(list(messages))
        if self._started_event is not None:
            self._started_event.set()
        if self._raise_error is not None:
            raise self._raise_error
        if self._wait_for_cancel:
            if on_reasoning_token:
                on_reasoning_token("开始思考...")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if cancel_token is not None and cancel_token.is_set():
                    raise CancelledError("cancelled by user")
                time.sleep(0.02)
            raise RuntimeError("cancel test timed out")

        for tok in self._reasoning_chunks:
            if on_reasoning_token:
                on_reasoning_token(tok)
        for tok in self._content_chunks:
            if on_content_token:
                on_content_token(tok)

        return AIReply(
            content="".join(self._content_chunks),
            reasoning_content="".join(self._reasoning_chunks),
            raw={},
            usage=AIUsage(
                prompt_tokens=200,
                cached_prompt_tokens=150,
                completion_tokens=40,
                total_tokens=240,
            ),
            request_id="req-followup-1",
            latency_ms=120,
        )


def test_followup_streaming_persists_desktop_jsonl_hydrates_on_reload_and_replays_sse(
    tmp_path: Path,
) -> None:
    fake_client = _FakeFollowupLLMClient()
    app, records_dir, store = _make_test_app(
        tmp_path,
        llm_client_factory=lambda _provider: fake_client,
    )
    rid = "2026-12-13_15-05-00_600519_1d"
    (records_dir / f"{rid}.json").write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # Turn 1
        post1 = client.post(f"/api/records/{rid}/followup", json={"message": "为什么选择限价单?"})
        assert post1.status_code == 200
        job1_id = post1.json()["job_id"]
        assert post1.json()["record_id"] == rid

        stream1 = client.get(f"/api/records/{rid}/followup/{job1_id}/stream")
        assert stream1.status_code == 200
        frames1 = _parse_sse_frames(stream1.text)
        events1 = [ev for _, ev, _ in frames1]
        assert "reasoning_delta" in events1
        assert "content_delta" in events1
        assert events1[-1] == "done"

        reasoning_text = "".join(d["delta"] for _, ev, d in frames1 if ev == "reasoning_delta")
        content_text = "".join(d["delta"] for _, ev, d in frames1 if ev == "content_delta")
        assert reasoning_text == "先核对支撑位, 再确认止损距离。"
        assert content_text == "限价单挂在回踩位, 风险回报更优。"

        done_payload = frames1[-1][2]
        assert done_payload["turn"]["turn"] == 1
        assert done_payload["turn"]["user"] == "为什么选择限价单?"
        assert done_payload["turn"]["ai_content"] == content_text
        assert done_payload["turn"]["ai_reasoning"] == reasoning_text
        assert done_payload["usage"]["total_tokens"] == 240
        assert done_payload["usage"]["cache_hit_rate_pct"] == 75.0

        # Replay via Last-Event-ID returns strictly newer frames
        first_id = frames1[0][0]
        replay = client.get(
            f"/api/records/{rid}/followup/{job1_id}/stream",
            headers={"Last-Event-ID": str(first_id)},
        )
        replay_frames = _parse_sse_frames(replay.text)
        assert all(eid > first_id for eid, _, _ in replay_frames)
        assert replay_frames[-1][1] == "done"

        # Verify desktop-compatible JSONL on disk
        sidecar = records_dir / f"{rid}.followups.jsonl"
        assert sidecar.is_file()
        raw_lines = [ln for ln in sidecar.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) == 1
        parsed_turn1 = FollowupTurn.model_validate(json.loads(raw_lines[0]))
        assert parsed_turn1.turn == 1
        assert parsed_turn1.cancelled is False

        # Simulate server restart / page reload by swapping in a brand-new RecordsService
        fake_client_turn2 = _FakeFollowupLLMClient(
            reasoning_chunks=["结合上一轮限价单说明。"],
            content_chunks=["若跌破 22.20 则立即止损失效。"],
        )
        app.state.records_service = RecordsService(
            store=store,
            job_manager=app.state.job_manager,
            records_dir=records_dir,
            settings_loader=lambda: Settings(
                provider=AIProviderSettings(model="deepseek-chat", api_key="sk-test")
            ),
            llm_client_factory=lambda _provider: fake_client_turn2,
        )

        # Turn 2 hydrates turn 1 from .followups.jsonl and sends full conversation context
        post2 = client.post(f"/api/records/{rid}/followup", json={"message": "那失效条件是什么?"})
        assert post2.status_code == 200
        job2_id = post2.json()["job_id"]
        stream2 = client.get(f"/api/records/{rid}/followup/{job2_id}/stream")
        assert stream2.status_code == 200
        frames2 = _parse_sse_frames(stream2.text)
        assert frames2[-1][1] == "done"
        assert frames2[-1][2]["turn"]["turn"] == 2

        sent_msgs_turn2 = fake_client_turn2.calls[0]
        assert any(m["role"] == "user" and m["content"] == "为什么选择限价单?" for m in sent_msgs_turn2)
        assert any(
            m["role"] == "assistant" and m["content"] == "限价单挂在回踩位, 风险回报更优。"
            for m in sent_msgs_turn2
        )
        assert sent_msgs_turn2[-1] == {"role": "user", "content": "那失效条件是什么?"}

        # Detail endpoint now exposes both persisted turns
        detail = client.get(f"/api/records/{rid}").json()
        assert [t["turn"] for t in detail["followups"]] == [1, 2]

        # Mismatched record_id on stream returns 404
        assert client.get(f"/api/records/other_id/followup/{job2_id}/stream").status_code == 404


def test_followup_cancel_persists_cancelled_turn_and_stops_stream(tmp_path: Path) -> None:
    started = threading.Event()
    fake_client = _FakeFollowupLLMClient(wait_for_cancel=True, started_event=started)
    app, records_dir, _ = _make_test_app(
        tmp_path,
        llm_client_factory=lambda _provider: fake_client,
    )
    rid = "2026-12-13_15-05-00_600519_1d"
    (records_dir / f"{rid}.json").write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        post = client.post(f"/api/records/{rid}/followup", json={"message": "请详细拆解每个周期"})
        assert post.status_code == 200
        job_id = post.json()["job_id"]

        assert started.wait(timeout=3.0), "Follow-up worker did not start"
        cancel_resp = client.post(f"/api/records/{rid}/followup/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True

        stream = client.get(f"/api/records/{rid}/followup/{job_id}/stream")
        assert stream.status_code == 200
        frames = _parse_sse_frames(stream.text)
        err_frames = [d for _, ev, d in frames if ev == "error"]
        assert err_frames
        assert err_frames[-1]["code"] == "cancelled"
        assert err_frames[-1]["cancelled"] is True

        sidecar = records_dir / f"{rid}.followups.jsonl"
        lines = [ln for ln in sidecar.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        turn = FollowupTurn.model_validate(json.loads(lines[0]))
        assert turn.cancelled is True
        assert turn.turn == 1


def test_followup_error_masks_api_key_and_validates_inputs(tmp_path: Path) -> None:
    secret_key = "sk-secret-test-key-9876"
    fake_client = _FakeFollowupLLMClient(
        raise_error=RuntimeError(f"Upstream rejected key {secret_key} with 502"),
    )
    app, records_dir, _ = _make_test_app(
        tmp_path,
        llm_client_factory=lambda _provider: fake_client,
        settings=Settings(
            provider=AIProviderSettings(model="deepseek-chat", api_key=secret_key)
        ),
    )
    rid = "2026-12-13_15-05-00_600519_1d"
    (records_dir / f"{rid}.json").write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # Blank message rejected
        assert client.post(f"/api/records/{rid}/followup", json={"message": "   "}).status_code == 400
        # Missing record -> 404
        assert client.post("/api/records/missing_id/followup", json={"message": "hi"}).status_code == 404

        post = client.post(f"/api/records/{rid}/followup", json={"message": "请分析"})
        assert post.status_code == 200
        job_id = post.json()["job_id"]

        stream = client.get(f"/api/records/{rid}/followup/{job_id}/stream")
        assert stream.status_code == 200
        assert secret_key not in stream.text
        frames = _parse_sse_frames(stream.text)
        err_frames = [d for _, ev, d in frames if ev == "error"]
        assert err_frames
        assert secret_key not in err_frames[-1]["message"]


def test_followup_requires_api_key_when_using_default_llm_client(tmp_path: Path) -> None:
    app, records_dir, _ = _make_test_app(
        tmp_path,
        llm_client_factory=None,
        settings=Settings(provider=AIProviderSettings(model="deepseek-chat", api_key="")),
    )
    rid = "2026-12-13_15-05-00_600519_1d"
    (records_dir / f"{rid}.json").write_text(
        json.dumps(_make_full_record_dict(symbol="600519", timeframe="1d"), ensure_ascii=False),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        resp = client.post(f"/api/records/{rid}/followup", json={"message": "请分析"})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "api_key_missing"


def test_analysis_service_two_stage_save_refreshes_web_store_index(tmp_path: Path) -> None:
    from pa_agent.data.base import DataSource, KlineBar, KlineFrame
    from pa_agent.records.pending_writer import PendingWriter
    from pa_agent.records.schema import AnalysisRecord, RecordMeta
    from pa_agent.util.threading import CancelToken, OrchestratorEvent
    from pa_agent.web.analysis_service import AnalysisRunRequest, AnalysisService
    from pa_agent.web.market import MarketService

    class _MinimalSource(DataSource):
        def __init__(self, bars: list[KlineBar]) -> None:
            self._bars = bars

        def connect(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def list_symbols(self) -> list[str]:
            return ["600519"]

        def supported_timeframes(self) -> list[str]:
            return ["1d"]

        def subscribe(self, symbol: str, timeframe: str) -> None:
            _ = (symbol, timeframe)

        def unsubscribe(self) -> None:
            return None

        def latest_snapshot(self, n: int) -> list[KlineBar]:
            return list(self._bars[:n])

    raw_rows = _build_ashare_klines_newest_first(80, limit_up_k1=False)
    bars = [
        KlineBar(
            seq=int(r["seq"]),
            ts_open=float(r["ts_open"]),
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            volume=float(r["volume"]),
            amount=float(r["amount"]),
            pct_chg=float(r["pct_chg"]),
            closed=True,
        )
        for r in raw_rows
    ]

    class _SavingFakeOrch:
        def __init__(self, pending_writer: PendingWriter) -> None:
            self._pending_writer = pending_writer

        def submit(
            self,
            frame: KlineFrame,
            cancel_token: CancelToken,
            on_event: Any,
            **_kwargs: Any,
        ) -> AnalysisRecord:
            _ = cancel_token
            on_event(OrchestratorEvent.Stage1Started)
            on_event(OrchestratorEvent.Stage1Done)
            on_event(OrchestratorEvent.Stage2Started)
            on_event(OrchestratorEvent.Stage2Done)
            rec = AnalysisRecord(
                meta=RecordMeta(
                    timestamp_local_iso="2026-12-14T11:00:00+08:00",
                    timestamp_local_ms=1_797_217_200_000,
                    symbol=frame.symbol,
                    timeframe=frame.timeframe,
                    bar_count=len(frame.bars),
                    ai_provider={},
                    decision_stance="balanced",
                ),
                kline_data=raw_rows[:20],
                htf_text="",
                stage1_messages=[],
                stage1_response={"content": "{}", "reasoning_content": ""},
                stage1_diagnosis={"cycle_position": "broad_channel", "direction": "bullish", "gate_result": "proceed"},
                stage2_messages=[],
                stage2_response={"content": "{}", "reasoning_content": ""},
                stage2_decision={
                    "decision": {"order_type": "限价单", "order_direction": "做多", "trade_confidence": 85},
                    "diagnosis_summary": {"cycle_position": "broad_channel", "direction": "bullish"},
                },
                strategy_files_used=[],
                experience_loaded=[],
                exception=None,
                usage_total={"prompt_tokens": 100, "completion_tokens": 50},
            )
            self._pending_writer.save_full(rec)
            on_event(OrchestratorEvent.RecordSaved)
            return rec

    records_dir = tmp_path / "pending"
    store = WebStore(tmp_path / "web_index.db")
    jm = JobManager(max_workers=2)
    market_svc = MarketService(
        source_factory=lambda _k: _MinimalSource(bars),
        universe_loader=lambda: (["600519"], {"600519": "贵州茅台"}),
    )
    analysis_svc = AnalysisService(
        job_manager=jm,
        market_service=market_svc,
        store=store,
        pending_dir=records_dir,
        settings_loader=lambda: Settings(provider=AIProviderSettings(api_key="sk-test")),
        orchestrator_factory=lambda *, pending_writer, **_kw: _SavingFakeOrch(pending_writer),
    )
    try:
        created = analysis_svc.submit_run(
            AnalysisRunRequest(source="ashare", symbol="600519", timeframe="1d", bars=20, mode="two_stage")
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = analysis_svc.get_run(created.job_id)
            if snap.status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.02)
        assert snap.status == "completed"
        assert snap.record_id is not None
        # Immediately indexed into SQLite without calling sync_records_dir manually!
        indexed = store.get_record_meta(snap.record_id)
        assert indexed is not None
        assert indexed.symbol == "600519"
        assert indexed.is_actionable is True
        assert indexed.trade_confidence == 85
    finally:
        jm.shutdown(wait=True)


