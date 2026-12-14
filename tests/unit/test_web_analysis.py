"""Tests for PA Agent Web Single-Symbol Streaming Analysis API (REST + SSE + Notify)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from pa_agent.ai.provider import AIReply, AIUsage, CancelledError
from pa_agent.config.settings import Settings
from pa_agent.data.base import DataSource, KlineBar, KlineFrame
from pa_agent.records.analysis_history import load_record
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.web.analysis_service import AnalysisService
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService

_CN_TZ = ZoneInfo("Asia/Shanghai")


def _make_bars_newest_first(count: int = 80) -> list[KlineBar]:
    start = datetime(2026, 1, 2, 0, 0, tzinfo=_CN_TZ)
    asc: list[KlineBar] = []
    price = 20.0
    for idx in range(count):
        ts_ms = float(int((start + timedelta(days=idx)).timestamp() * 1000))
        o = round(price, 2)
        c = round(price + (0.18 if idx % 4 != 0 else -0.07), 2)
        h = round(max(o, c) + 0.14, 2)
        lo = round(min(o, c) - 0.10, 2)
        price = c
        asc.append(
            KlineBar(
                seq=count - idx,
                ts_open=ts_ms,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=150_000.0 + idx * 1000.0,
                amount=c * (150_000.0 + idx * 1000.0),
                pct_chg=0.9,
                closed=True,
            )
        )
    return list(reversed(asc))


class _FakeDataSource(DataSource):
    def __init__(self, bars: list[KlineBar]) -> None:
        self._bars = bars

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def list_symbols(self) -> list[str]:
        return ["300725"]

    def supported_timeframes(self) -> list[str]:
        return ["15m", "1h", "4h", "1d", "1w"]

    def subscribe(self, symbol: str, timeframe: str) -> None:
        _ = (symbol, timeframe)

    def unsubscribe(self) -> None:
        return None

    def latest_snapshot(self, n: int) -> list[KlineBar]:
        return list(self._bars[:n])


def _parse_sse_stream_text(body: str) -> list[tuple[int, str, dict[str, Any]]]:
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


class _FakeTwoStageOrchestrator:
    """Fake TwoStageOrchestrator using real PendingWriter for desktop-compatible persistence."""

    def __init__(
        self,
        *,
        pending_writer: PendingWriter,
        settings: Settings,
        order_type: str = "限价单",
        order_direction: str | None = "做多",
    ) -> None:
        self._pending_writer = pending_writer
        self._settings = settings
        self._order_type = order_type
        self._order_direction = order_direction

    def submit(
        self,
        frame: KlineFrame,
        cancel_token: CancelToken,
        on_event: Any,
        *,
        on_stage1_reasoning: Any = None,
        on_stage1_content: Any = None,
        on_stage2_reasoning: Any = None,
        on_stage2_content: Any = None,
        on_stage_prompt: Any = None,
        on_stage2_files: Any = None,
        previous_record: Any = None,
        incremental_new_bar_count: int | None = None,
    ) -> AnalysisRecord:
        _ = (cancel_token, on_stage_prompt, previous_record, incremental_new_bar_count)
        on_event(OrchestratorEvent.Stage1Started)
        if on_stage1_reasoning:
            on_stage1_reasoning("Stage1 思考: 识别上涨宽通道")
        if on_stage1_content:
            on_stage1_content('{"cycle_position":"broad_channel"}')
        on_event(OrchestratorEvent.Stage1Done)

        on_event(OrchestratorEvent.Stage2Started)
        if on_stage2_files:
            on_stage2_files(["strategy_broad_channel.txt"])
        if on_stage2_reasoning:
            on_stage2_reasoning("Stage2 思考: 评估限价单三价与交易者方程")
        if on_stage2_content:
            on_stage2_content('{"decision":{"order_type":"限价单"}}')
        on_event(OrchestratorEvent.Stage2Done)

        entry = round(frame.bars[0].close, 2)
        sl = round(entry - 1.0, 2)
        tp1 = round(entry + 1.5, 2)
        tp2 = round(entry + 2.5, 2)

        record = AnalysisRecord(
            meta=RecordMeta(
                timestamp_local_iso="2026-03-10T14:30:00+08:00",
                timestamp_local_ms=1773124200000,
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                bar_count=len(frame.bars),
                ai_provider={"model": self._settings.provider.model},
                decision_stance=self._settings.general.decision_stance,
            ),
            kline_data=[
                {
                    "seq": b.seq,
                    "ts_open": b.ts_open,
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                }
                for b in frame.bars
            ],
            htf_text="",
            stage1_messages=[{"role": "system", "content": "s1"}],
            stage1_response={
                "reasoning_content": "Stage1 思考: 识别上涨宽通道",
                "usage": {"cache_hit_rate_pct": 80.0},
            },
            stage1_diagnosis={
                "cycle_position": "broad_channel",
                "direction": "bullish",
                "diagnosis_confidence": 84,
                "support_levels": [f"{sl:.2f}-{entry - 0.5:.2f}"],
                "resistance_levels": [f"{tp1:.2f}"],
                "gate_result": "proceed",
                "gate_trace": [
                    {
                        "node_id": "1.1",
                        "answer": "是",
                        "bar_range": f"K{len(frame.bars)}-K1",
                        "reason": "数据充足",
                        "source": "local_rules",
                    }
                ],
            },
            stage2_messages=[{"role": "system", "content": "s2"}],
            stage2_response={
                "reasoning_content": "Stage2 思考: 评估限价单三价与交易者方程",
                "usage": {"cache_hit_rate_pct": 70.0},
            },
            stage2_decision={
                "diagnosis_summary": {"cycle_position": "broad_channel", "direction": "bullish"},
                "decision": {
                    "order_type": self._order_type,
                    "order_direction": self._order_direction,
                    "entry_price": entry if self._order_type != "不下单" else None,
                    "stop_loss_price": sl if self._order_type != "不下单" else None,
                    "take_profit_price": tp1 if self._order_type != "不下单" else None,
                    "take_profit_price_2": tp2 if self._order_type != "不下单" else None,
                    "diagnosis_confidence": 84,
                    "trade_confidence": 78,
                    "estimated_win_rate": 60,
                    "reasoning": "回踩通道下沿出现强阳信号棒。",
                    "watch_points": ["关注前高阻力反应"],
                    "invalidation_condition": f"收盘跌破 {sl:.2f}",
                },
                "decision_trace": [
                    {
                        "node_id": "10.3",
                        "answer": "是",
                        "bar_range": "K1",
                        "reason": "正期望满足",
                    },
                    {
                        "node_id": "11.2",
                        "answer": "是",
                        "bar_range": "K1",
                        "reason": "限价单挂入",
                    },
                ],
                "terminal": {
                    "node_id": "11.2",
                    "outcome": "trade" if self._order_type != "不下单" else "wait",
                    "label": self._order_type,
                },
                "gate_shortcircuited": False,
            },
            strategy_files_used=["strategy_broad_channel.txt"],
            experience_loaded=[],
            exception=None,
            usage_total={
                "prompt_tokens": 9000,
                "cached_prompt_tokens": 6750,
                "completion_tokens": 900,
                "total_tokens": 9900,
            },
        )
        self._pending_writer.save_full(record)
        on_event(OrchestratorEvent.RecordSaved)
        return record


def test_two_stage_analysis_streams_sse_persists_desktop_record_and_returns_snapshot(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(100)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-test-key-9999"

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        orchestrator_factory=lambda *, run_settings, pending_writer, **_kw: _FakeTwoStageOrchestrator(
            pending_writer=pending_writer,
            settings=run_settings,
        ),
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "decision_stance": "aggressive",
                "long_only": True,
                "use_incremental": False,
            },
        )
        assert create_resp.status_code == 200
        created = create_resp.json()
        job_id = created["job_id"]
        assert created["mode"] == "two_stage"
        assert created["decision_stance"] == "aggressive"

        stream_resp = client.get(f"/api/analysis/runs/{job_id}/stream")
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse_stream_text(stream_resp.text)
        event_names = [name for _, name, _ in events]
        assert "stage_status" in event_names
        assert "stage_files" in event_names
        assert "stage1_reasoning" in event_names
        assert "stage1_content" in event_names
        assert "stage2_reasoning" in event_names
        assert "stage2_content" in event_names
        assert "usage" in event_names
        assert "result" in event_names

        stages = [data["stage"] for _, name, data in events if name == "stage_status"]
        assert "preflight" in stages
        assert "stage1_started" in stages
        assert "stage1_done" in stages
        assert "stage2_started" in stages
        assert "stage2_done" in stages
        assert stages[-1] == "completed"

        snap_resp = client.get(f"/api/analysis/runs/{job_id}")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["status"] == "completed"
        assert snap["record_id"] is not None
        assert snap["result"]["decision"]["order_type"] == "限价单"
        assert snap["result"]["decision"]["decision_stance"] == "aggressive"
        assert len(snap["result"]["chart_overlays"]["price_lines"]) == 4
        assert snap["result"]["trace"]["terminal"]["node_id"] == "11.2"

        # Desktop-compatible Record ID JSON saved under pending_dir and loadable via load_record()
        saved_path = tmp_path / f"{snap['record_id']}.json"
        assert saved_path.is_file()
        reloaded = load_record(saved_path)
        assert reloaded is not None
        assert reloaded.meta.symbol == "300725"
        assert reloaded.meta.timeframe == "1d"
        assert reloaded.meta.decision_stance == "aggressive"
        assert reloaded.stage2_decision is not None
        assert reloaded.stage2_decision["decision"]["order_type"] == "限价单"
    job_mgr.shutdown(wait=True)


class _FakeStreamingLLMClient:
    """Fake LLMClient supporting stream_chat for fast-scan & cancellation tests."""

    def __init__(
        self,
        *,
        reasoning_chunks: list[str],
        content_chunks: list[str],
        usage: AIUsage | None = None,
        block_until_cancel: bool = False,
        started_event: threading.Event | None = None,
    ) -> None:
        self._reasoning = reasoning_chunks
        self._content = content_chunks
        self._usage = usage or AIUsage(
            prompt_tokens=1800,
            cached_prompt_tokens=1350,
            completion_tokens=220,
            total_tokens=2020,
        )
        self._block_until_cancel = block_until_cancel
        self._started_event = started_event

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_reasoning_token: Any = None,
        on_content_token: Any = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        _ = (messages, thinking, reasoning_effort, timeout_s)
        if self._started_event is not None:
            self._started_event.set()

        for chunk in self._reasoning:
            if cancel_token is not None and cancel_token.is_set():
                raise CancelledError("cancelled during reasoning")
            if on_reasoning_token:
                on_reasoning_token(chunk)

        if (
            self._block_until_cancel
            and cancel_token is not None
            and cancel_token.wait(timeout=5.0)
        ):
            raise CancelledError("cancelled mid-stream")

        for chunk in self._content:
            if cancel_token is not None and cancel_token.is_set():
                raise CancelledError("cancelled during content")
            if on_content_token:
                on_content_token(chunk)

        return AIReply(
            content="".join(self._content),
            reasoning_content="".join(self._reasoning),
            raw={},
            usage=self._usage,
            request_id="req-fake-1",
            latency_ms=42.0,
        )


def test_fast_scan_streams_tokens_enforces_long_only_and_skips_pending_record(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-fast-key-1234"

    fast_json = json.dumps(
        {
            "cycle_position": "broad_channel",
            "direction": "bullish",
            "action": "deep_dive",
            "score": 82,
            "setup_type": "H2",
            "order_direction": "做多",
            "entry_hint": 26.50,
            "stop_hint": 25.50,
            "tp1_hint": 28.00,
            "key_signals": ["多头H2回踩EMA20", "强势收盘阳线"],
            "summary": "上涨宽通道回踩支撑位形成H2多头结构, 建议深度精析。",
        },
        ensure_ascii=False,
    )
    fake_llm = _FakeStreamingLLMClient(
        reasoning_chunks=["快扫思考: ", "识别多头通道回踩"],
        content_chunks=[fast_json[:30], fast_json[30:]],
    )

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        llm_client_factory=lambda _prov: fake_llm,
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        resp = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "fast",
                "decision_stance": "balanced",
                "long_only": True,
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        sse = client.get(f"/api/analysis/runs/{job_id}/stream")
        assert sse.status_code == 200
        frames = _parse_sse_stream_text(sse.text)
        names = [name for _, name, _ in frames]
        assert "stage1_reasoning" in names
        assert "stage1_content" in names
        assert "usage" in names
        assert "result" in names

        snap = client.get(f"/api/analysis/runs/{job_id}").json()
        assert snap["status"] == "completed"
        assert snap["mode"] == "fast"
        assert snap["record_id"] is None
        assert snap["result"]["decision"]["fast_action"] == "deep_dive"
        assert snap["result"]["decision"]["fast_score"] == 82
        assert snap["result"]["decision"]["actionable"] is True
        assert {ln["kind"] for ln in snap["result"]["chart_overlays"]["price_lines"]} == {
            "entry",
            "stop_loss",
            "tp1",
        }
        # Fast scan does not persist desktop pending records
        assert list(tmp_path.glob("*.json")) == []
    job_mgr.shutdown(wait=True)


def test_mid_stream_cancellation_stops_analysis_and_sets_cancelled_status(
    tmp_path: Path,
) -> None:
    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-cancel-test"

    started = threading.Event()
    blocking_llm = _FakeStreamingLLMClient(
        reasoning_chunks=["开始思考..."],
        content_chunks=["{}"],
        block_until_cancel=True,
        started_event=started,
    )
    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        llm_client_factory=lambda _prov: blocking_llm,
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        job_id = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "fast",
            },
        ).json()["job_id"]

        assert started.wait(timeout=3.0)

        cancel_resp = client.post(f"/api/analysis/runs/{job_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True

        # Wait briefly for worker thread to exit cleanly
        deadline = time.monotonic() + 3.0
        final_status = ""
        while time.monotonic() < deadline:
            snap = client.get(f"/api/analysis/runs/{job_id}").json()
            final_status = snap["status"]
            if final_status == "cancelled":
                break
            time.sleep(0.02)
        assert final_status == "cancelled"

        replay = _parse_sse_stream_text(client.get(f"/api/analysis/runs/{job_id}/stream").text)
        assert any(
            name == "stage_status" and data.get("stage") == "cancelled"
            for _, name, data in replay
        )
    job_mgr.shutdown(wait=True)


def test_sse_reconnect_replays_after_id_and_last_event_id_headers(tmp_path: Path) -> None:
    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-replay-key"

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        orchestrator_factory=lambda *, run_settings, pending_writer, **_kw: _FakeTwoStageOrchestrator(
            pending_writer=pending_writer,
            settings=run_settings,
        ),
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        job_id = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
            },
        ).json()["job_id"]

        all_frames = _parse_sse_stream_text(client.get(f"/api/analysis/runs/{job_id}/stream").text)
        assert len(all_frames) >= 6
        mid_id = all_frames[len(all_frames) // 2][0]

        # Replay via query param after_id
        tail_query = _parse_sse_stream_text(
            client.get(f"/api/analysis/runs/{job_id}/stream", params={"after_id": mid_id}).text
        )
        assert all(eid > mid_id for eid, _, _ in tail_query)
        assert [eid for eid, _, _ in tail_query] == [
            eid for eid, _, _ in all_frames if eid > mid_id
        ]

        # Replay via standard Last-Event-ID header
        tail_header = _parse_sse_stream_text(
            client.get(
                f"/api/analysis/runs/{job_id}/stream",
                headers={"Last-Event-ID": str(mid_id)},
            ).text
        )
        assert [eid for eid, _, _ in tail_header] == [eid for eid, _, _ in tail_query]

        # Unknown job returns 404 uniform error envelope
        missing = client.get("/api/analysis/runs/nonexistent")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "job_not_found"
    job_mgr.shutdown(wait=True)


def test_notify_endpoint_pushes_actionable_plan_and_rejects_no_order(tmp_path: Path) -> None:
    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-notify-key"
    settings.feishu.enabled = True
    settings.feishu.webhook_url = "https://open.feishu.cn/open-apis/bot/v2/hook/test-hook"
    settings.pushplus.enabled = True
    settings.pushplus.token = "pp-token-1234"

    pushed_feishu: list[dict[str, Any]] = []
    pushed_pushplus: list[dict[str, Any]] = []
    next_order_type = {"value": "限价单"}

    def _fake_feishu(**kwargs: Any) -> bool:
        pushed_feishu.append(kwargs)
        return True

    def _fake_pushplus(**kwargs: Any) -> bool:
        pushed_pushplus.append(kwargs)
        return True

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        orchestrator_factory=lambda *, run_settings, pending_writer, **_kw: _FakeTwoStageOrchestrator(
            pending_writer=pending_writer,
            settings=run_settings,
            order_type=next_order_type["value"],
            order_direction="做多" if next_order_type["value"] != "不下单" else None,
        ),
        feishu_sender=_fake_feishu,
        pushplus_sender=_fake_pushplus,
        pushplus_active_check=lambda _s: True,
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        # 1. Actionable order -> pushes to both Feishu and PushPlus
        job_id = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "bars": 40},
        ).json()["job_id"]
        _ = client.get(f"/api/analysis/runs/{job_id}/stream").text

        notify_resp = client.post(f"/api/analysis/runs/{job_id}/notify")
        assert notify_resp.status_code == 200
        body = notify_resp.json()
        assert body["pushed"] is True
        assert body["channels"]["feishu"]["sent"] is True
        assert body["channels"]["pushplus"]["sent"] is True
        assert len(pushed_feishu) == 1
        assert len(pushed_pushplus) == 1
        assert pushed_feishu[0]["symbol"] == "300725"

        # 2. Non-actionable plan ("不下单") -> 400 not_actionable
        next_order_type["value"] = "不下单"
        no_order_job = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "bars": 40},
        ).json()["job_id"]
        _ = client.get(f"/api/analysis/runs/{no_order_job}/stream").text

        rejected = client.post(f"/api/analysis/runs/{no_order_job}/notify")
        assert rejected.status_code == 400
        assert rejected.json()["error"]["code"] == "not_actionable"
    job_mgr.shutdown(wait=True)


def test_submit_fails_fast_when_api_key_missing_on_default_client() -> None:
    bars = _make_bars_newest_first(60)
    market_svc = MarketService(source_factory=lambda _k: _FakeDataSource(bars))
    job_mgr = JobManager(max_workers=1)
    empty_settings = Settings()
    empty_settings.provider.api_key = ""

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        settings_loader=lambda: empty_settings.model_copy(deep=True),
    )
    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        resp = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "bars": 40},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "api_key_missing"
    job_mgr.shutdown(wait=True)


def test_real_two_stage_orchestrator_end_to_end_with_adjudicator_and_live_usage(
    tmp_path: Path,
) -> None:
    """Exercises real TwoStageOrchestrator + PromptAssembler + StageAdjudicator + PendingWriter."""
    from tests.fixtures.gate_trace import (
        make_bar_by_bar_summary,
        make_mandatory_gate_trace_proceed,
    )

    bars = _make_bars_newest_first(80)
    k1_close = bars[0].close
    k2_high = bars[1].high
    entry = round(k2_high + 0.05, 2)
    sl = round(entry - 1.0, 2)
    tp1 = round(entry + 1.0, 2)
    tp2 = round(entry + 2.0, 2)

    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-real-orch-key"
    settings.validation.retry_enabled = False

    s1_payload = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "market_phase": "stable",
        "diagnosis_confidence": 78,
        "detected_patterns": [],
        "htf_context": "日线多头趋势延续",
        "entry_setup": "回调至EMA20附近寻找H2做多",
        "strategy_files_needed": ["上涨通道分析识别.txt"],
        "bar_by_bar_summary": make_bar_by_bar_summary(5),
        "key_signals": ["HH+HL结构延续"],
        "support_levels": [f"{sl:.2f}"],
        "resistance_levels": [f"{tp1:.2f}"],
        "gate_result": "proceed",
        "gate_trace": make_mandatory_gate_trace_proceed(max_seq=40),
    }
    s2_payload = {
        "diagnosis_summary": {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "key_signals": ["HH+HL结构延续"],
        },
        "bar_analysis": {
            "always_in": "long",
            "last_closed_bar": "K1",
            "bar_type": "trend_bull",
            "signal_bar": {"bar": "K2", "quality": "strong", "pattern": "H1", "reason": "强阳"},
            "entry_bar": {
                "bar": "K1",
                "strength": "strong",
                "follow_through": True,
                "still_valid": True,
                "freshness": "fresh",
            },
            "second_entry": {"is_second_entry": False, "type": "none"},
        },
        "decision": {
            "order_direction": "做多",
            "order_type": "突破单",
            "entry_price": entry,
            "stop_loss_price": sl,
            "take_profit_price": tp1,
            "take_profit_price_2": tp2,
            "entry_basis_bar": "K2",
            "entry_basis_extreme": "high",
            "entry_rule": "突破K2高点上方挂多",
            "reasoning": f"当前收盘 {k1_close:.2f}, 顺势突破做多, 盈亏比 1:1 满足交易者方程。",
            "diagnosis_confidence": 78,
            "diagnosis_confidence_reasoning": "多头通道一致",
            "trade_confidence": 74,
            "trade_confidence_reasoning": "信号棒与跟进棒强劲",
            "estimated_win_rate": 60,
            "estimated_win_rate_reasoning": "顺势信号胜率约60%",
            "key_factors": ["HH+HL结构延续"],
            "watch_points": ["关注前高阻力反应"],
            "risk_assessment": "止损置于结构低点下方",
            "invalidation_condition": f"有效跌破 {sl:.2f}",
        },
        "decision_trace": [
            {"node_id": "9.0", "answer": "是", "bar_range": "K2-K1", "reason": "信号棒明确"},
            {"node_id": "10.1", "answer": "是", "bar_range": "K5-K1", "reason": "结构止损明确"},
            {"node_id": "10.2", "answer": "是", "bar_range": "K10-K1", "reason": "TP1目标明确"},
            {"node_id": "10.3", "answer": "是", "bar_range": "K1", "reason": "胜率60%*1R正期望通过"},
            {"node_id": "11.2", "answer": "是", "bar_range": "K1", "reason": "突破单入场"},
        ],
        "terminal": {"node_id": "11.2", "outcome": "trade", "label": "突破单做多"},
    }

    calls = {"idx": 0}
    replies = [
        (
            ["Stage1思考: 确认多头通道"],
            [json.dumps(s1_payload, ensure_ascii=False)],
            AIUsage(prompt_tokens=6000, cached_prompt_tokens=4800, completion_tokens=400, total_tokens=6400),
        ),
        (
            ["Stage2思考: 验证交易者方程"],
            [json.dumps(s2_payload, ensure_ascii=False)],
            AIUsage(prompt_tokens=7000, cached_prompt_tokens=5600, completion_tokens=500, total_tokens=7500),
        ),
    ]

    class _SequenceLLM:
        def stream_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            on_reasoning_token: Any = None,
            on_content_token: Any = None,
            thinking: bool | None = None,
            reasoning_effort: str | None = None,
            cancel_token: CancelToken | None = None,
            timeout_s: float = 600.0,
        ) -> AIReply:
            _ = (messages, thinking, reasoning_effort, cancel_token, timeout_s)
            idx = min(calls["idx"], len(replies) - 1)
            calls["idx"] += 1
            r_chunks, c_chunks, usage = replies[idx]
            for r in r_chunks:
                if on_reasoning_token:
                    on_reasoning_token(r)
            for c in c_chunks:
                if on_content_token:
                    on_content_token(c)
            return AIReply(
                content="".join(c_chunks),
                reasoning_content="".join(r_chunks),
                raw={"usage": {"cache_hit_rate_pct": usage.cache_hit_rate * 100.0}},
                usage=usage,
                request_id=f"req-{idx}",
                latency_ms=30.0,
            )

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        llm_client_factory=lambda _prov: _SequenceLLM(),
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        job_id = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "use_incremental": False,
            },
        ).json()["job_id"]

        frames = _parse_sse_stream_text(client.get(f"/api/analysis/runs/{job_id}/stream").text)
        usage_frames = [data for _, name, data in frames if name == "usage"]
        assert len(usage_frames) >= 2
        assert usage_frames[-1]["prompt_tokens"] == 13000
        assert usage_frames[-1]["cache_hit_rate_pct"] == 80.0

        snap = client.get(f"/api/analysis/runs/{job_id}").json()
        assert snap["status"] == "completed"
        assert snap["record_id"] is not None
        assert snap["result"]["decision"]["actionable"] is True
        assert snap["result"]["decision"]["order_type"] == "突破单"
        assert snap["result"]["trace"]["total_nodes"] >= 5
        assert len(snap["result"]["chart_overlays"]["price_lines"]) == 4

        saved_path = tmp_path / f"{snap['record_id']}.json"
        assert saved_path.is_file()
        assert load_record(saved_path) is not None
    job_mgr.shutdown(wait=True)


def test_long_only_two_stage_short_order_is_normalized_before_persistence_and_history_replay(
    tmp_path: Path,
) -> None:
    """A long_only=True two-stage short plan is suppressed before disk save, SQLite index, and /history replay."""
    from pa_agent.web.records_service import RecordsService
    from pa_agent.web.store import WebStore

    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    store = WebStore(tmp_path / "web_index.db")
    pending_dir = tmp_path / "pending"
    settings = Settings()
    settings.provider.api_key = "sk-long-only-test-key"

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        store=store,
        pending_dir=pending_dir,
        settings_loader=lambda: settings.model_copy(deep=True),
        orchestrator_factory=lambda **kw: _FakeTwoStageOrchestrator(
            pending_writer=kw["pending_writer"],
            settings=kw["run_settings"],
            order_type="突破单",
            order_direction="做空",
        ),
    )
    records_svc = RecordsService(
        store=store,
        job_manager=job_mgr,
        records_dir=pending_dir,
        settings_loader=lambda: settings.model_copy(deep=True),
    )

    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
        web_store=store,
        records_dir=pending_dir,
    )
    app.state.analysis_service = analysis_svc
    app.state.records_service = records_svc

    with TestClient(app) as client:
        created = client.post(
            "/api/analysis/runs",
            json={
                "source": "ashare",
                "symbol": "300725",
                "timeframe": "1d",
                "bars": 40,
                "mode": "two_stage",
                "long_only": True,
                "use_incremental": False,
            },
        )
        assert created.status_code == 200
        job_id = created.json()["job_id"]

        # Drain SSE stream until completion
        stream_resp = client.get(f"/api/analysis/runs/{job_id}/stream")
        assert stream_resp.status_code == 200

        # 1. Workbench snapshot reports non-actionable 不下单 with long_only_suppressed
        snap = client.get(f"/api/analysis/runs/{job_id}").json()
        assert snap["status"] == "completed"
        record_id = snap["record_id"]
        assert record_id
        assert snap["result"]["decision"]["actionable"] is False
        assert snap["result"]["decision"]["order_type"] == "不下单"
        assert snap["result"]["decision"]["long_only_suppressed"] is True
        assert snap["result"]["chart_overlays"]["price_lines"] == []

        # 2. Disk JSON persisted as normalized 不下单 with no_order_reason
        saved_path = pending_dir / f"{record_id}.json"
        assert saved_path.is_file()
        persisted = json.loads(saved_path.read_text(encoding="utf-8"))
        dec_disk = persisted["stage2_decision"]["decision"]
        assert dec_disk["order_type"] == "不下单"
        assert "long_only" in dec_disk.get("no_order_reason", "")

        # 3. SQLite index & GET /api/records show is_actionable=False, order_type=不下单
        listed = client.get("/api/records").json()
        assert listed["total"] == 1
        item = listed["items"][0]
        assert item["record_id"] == record_id
        assert item["is_actionable"] is False
        assert item["order_type"] == "不下单"

        order_only = client.get("/api/records", params={"order_only": "true"}).json()
        assert order_only["total"] == 0

        # 4. GET /api/records/{record_id} replays consistently as 不下单 (not actionable short)
        detail = client.get(f"/api/records/{record_id}").json()
        assert detail["analysis"]["decision"]["actionable"] is False
        assert detail["analysis"]["decision"]["order_type"] == "不下单"
        assert detail["analysis"]["decision"]["long_only_suppressed"] is True
        assert detail["analysis"]["chart_overlays"]["price_lines"] == []

    job_mgr.shutdown(wait=True)


def test_notify_masks_feishu_webhook_url_on_exception(tmp_path: Path) -> None:
    """Feishu notification errors redact webhook_url in addition to signing secret."""
    bars = _make_bars_newest_first(80)
    market_svc = MarketService(
        source_factory=lambda _k: _FakeDataSource(bars),
        universe_loader=lambda: (["300725"], {"300725": "药石科技"}),
    )
    job_mgr = JobManager(max_workers=2)
    settings = Settings()
    settings.provider.api_key = "sk-notify-key"
    settings.feishu.enabled = True
    webhook = "https://open.feishu.cn/open-apis/bot/v2/hook/notify-secret-hook-9012"
    settings.feishu.webhook_url = webhook

    def _boom_feishu(**_kwargs: Any) -> bool:
        raise RuntimeError(f"POST {webhook} timed out")

    analysis_svc = AnalysisService(
        job_manager=job_mgr,
        market_service=market_svc,
        pending_dir=tmp_path,
        settings_loader=lambda: settings.model_copy(deep=True),
        orchestrator_factory=lambda **kw: _FakeTwoStageOrchestrator(
            pending_writer=kw["pending_writer"],
            settings=kw["run_settings"],
        ),
        feishu_sender=_boom_feishu,
    )
    app = create_app(
        auth_config=resolve_auth_config(host="127.0.0.1", password=""),
        job_manager=job_mgr,
        market_service=market_svc,
    )
    app.state.analysis_service = analysis_svc

    with TestClient(app) as client:
        job_id = client.post(
            "/api/analysis/runs",
            json={"source": "ashare", "symbol": "300725", "timeframe": "1d", "bars": 40, "mode": "two_stage"},
        ).json()["job_id"]
        client.get(f"/api/analysis/runs/{job_id}/stream")
        notify_resp = client.post(f"/api/analysis/runs/{job_id}/notify", json={"channels": ["feishu"]})
        assert notify_resp.status_code == 200
        assert webhook not in notify_resp.text
        assert "notify-secret-hook" not in notify_resp.text
    job_mgr.shutdown(wait=True)


def test_t3_web_analysis_modules_import_without_pyqt6_or_pyqtgraph() -> None:
    """Subprocess import blocker proves T3 modules introduce zero transitive Qt imports."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = """
import sys

class _BlockQt:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in {"PyQt6", "pyqtgraph"}:
            raise ModuleNotFoundError(f"Blocked Qt import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockQt())

import pa_agent.web.presenters
import pa_agent.web.analysis_service
import pa_agent.web.routes.analysis
import pa_agent.web.app

leaked = [
    m for m in sys.modules
    if m == "PyQt6" or m.startswith("PyQt6.") or m == "pyqtgraph" or m.startswith("pyqtgraph.")
]
assert not leaked, f"Qt leaked: {leaked}"
print("T3_QT_FREE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "T3_QT_FREE_OK" in proc.stdout

