"""API integration tests for PA Agent Web scanner endpoints (/api/scanner/*)."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.config.settings import Settings
from pa_agent.data.base import KlineBar, KlineFrame
from pa_agent.data.factory import DataSourceKind
from pa_agent.data.snapshot import compute_indicators
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.scanner import FastScanConfig, SingleStageScanner
from pa_agent.util.threading import CancelToken
from pa_agent.web.app import create_app
from pa_agent.web.auth import resolve_auth_config
from pa_agent.web.jobs import JobManager
from pa_agent.web.scanner_service import ScannerService
from pa_agent.web.store import WebStore

_DAY_MS = 86_400_000
_BASE_TS = 1_700_000_000_000


def _make_trend_frame(
    symbol: str,
    *,
    direction: str = "bull",
    timeframe: str = "1d",
    n_bars: int = 80,
    base_price: float = 50.0,
    step: float = 0.6,
    amount: float = 50_000_000.0,
    ts_offset_ms: int = 0,
) -> KlineFrame:
    """Create a deterministic newest-first KlineFrame with warmed-up EMA20/ATR14."""
    bars_asc: list[KlineBar] = []
    price = base_price
    for i in range(n_bars):
        ts = _BASE_TS + ts_offset_ms + i * _DAY_MS
        if direction == "bull":
            o = price
            c = price + step
            h = c + step * 0.25
            low = o - step * 0.2
            price = c
        elif direction == "bear":
            o = price
            c = max(1.0, price - step)
            h = o + step * 0.2
            low = max(0.5, c - step * 0.25)
            price = c
        else:
            delta = step * 0.6 if (i % 2 == 0) else -step * 0.6
            o = price
            c = price + delta
            h = max(o, c) + step * 0.4
            low = min(o, c) - step * 0.4
            price = c
        bars_asc.append(
            KlineBar(
                seq=n_bars - i,
                ts_open=float(ts),
                open=round(o, 3),
                high=round(h, 3),
                low=round(low, 3),
                close=round(c, 3),
                volume=100_000.0 + i * 100.0,
                amount=amount,
                closed=True,
            )
        )
    bars_newest = list(reversed(bars_asc))
    indicators = compute_indicators(bars_newest)
    return KlineFrame(
        symbol=symbol,
        timeframe=timeframe,
        bars=tuple(bars_newest),
        indicators=indicators,
        snapshot_ts_local_ms=int(bars_newest[0].ts_open) + _DAY_MS,
    )


def _make_reply(content: str, usage: AIUsage) -> AIReply:
    return AIReply(
        content=content,
        reasoning_content="",
        usage=usage,
        raw={},
        request_id="req-web-scanner-test",
        latency_ms=10.0,
    )


class _FakeChatClient:
    """Thread-safe fake LLM client tracking per-symbol calls."""

    def __init__(self, responder: Callable[[list[dict[str, Any]]], AIReply]) -> None:
        self._responder = responder
        self._lock = threading.Lock()
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply:
        with self._lock:
            self.calls.append(messages)
        return self._responder(messages)


class _FakeFrameLoader:
    """Thread-safe fake frame loader verifying source_kind and close()."""

    def __init__(
        self,
        source_kind: DataSourceKind,
        frames: dict[str, KlineFrame | None | Exception],
    ) -> None:
        self.source_kind = source_kind
        self._frames = frames
        self.closed = False
        self.requested: list[tuple[str, str, int]] = []
        self._lock = threading.Lock()

    def load(self, symbol: str, timeframe: str, bars_limit: int) -> KlineFrame | None:
        with self._lock:
            self.requested.append((symbol, timeframe, bars_limit))
        entry = self._frames.get(symbol)
        if isinstance(entry, Exception):
            raise entry
        return entry

    def close(self) -> None:
        self.closed = True


def _make_fake_record(
    frame: KlineFrame,
    *,
    order_type: str = "限价单",
    order_direction: str | None = "做多",
    entry: float | None = 95.0,
    stop: float | None = 90.0,
    tp1: float | None = 100.0,
    tp2: float | None = 105.0,
    win_rate: int | None = 60,
    confidence: int | None = 78,
    prompt_tokens: int = 20_000,
    cached_tokens: int = 10_000,
    completion_tokens: int = 2_000,
) -> AnalysisRecord:
    return AnalysisRecord(
        meta=RecordMeta(
            timestamp_local_iso="2026-12-10T10:00:00+08:00",
            timestamp_local_ms=frame.snapshot_ts_local_ms,
            symbol=frame.symbol,
            timeframe=frame.timeframe,
            bar_count=len(frame.bars),
            ai_provider={"model": "deepseek-flash"},
            decision_stance="balanced",
        ),
        kline_data=[],
        htf_text="",
        stage1_messages=[],
        stage1_response={},
        stage1_diagnosis={"cycle_position": "normal_channel", "direction": "bullish"},
        stage2_messages=[],
        stage2_response={},
        stage2_decision={
            "decision": {
                "order_type": order_type,
                "order_direction": order_direction,
                "entry_price": entry,
                "stop_loss_price": stop,
                "take_profit_price": tp1,
                "take_profit_price_2": tp2,
                "estimated_win_rate": win_rate,
                "trade_confidence": confidence,
                "reasoning": "顺多通道回踩EMA20企稳",
            }
        },
        strategy_files_used=[],
        experience_loaded=[],
        exception=None,
        usage_total={
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
        },
    )


def _wait_terminal(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/scanner/jobs/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["status"] in ("completed", "cancelled", "failed"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"Scanner job {job_id} did not reach terminal state: {last}")


def _make_scanner_client(
    tmp_path: Path,
    *,
    frames: dict[str, KlineFrame | None | Exception],
    fast_responder: Callable[[list[dict[str, Any]]], AIReply] | None = None,
    deep_fn: Callable[[KlineFrame, CancelToken, Path], AnalysisRecord] | None = None,
    universe: tuple[list[str], dict[str, str]] | None = None,
    store: WebStore | None = None,
    loaders_out: list[_FakeFrameLoader] | None = None,
    fast_clients_out: list[_FakeChatClient] | None = None,
) -> tuple[TestClient, WebStore, JobManager]:
    cfg = resolve_auth_config(host="127.0.0.1", password="")
    job_manager = JobManager(max_workers=4)
    web_store = store or WebStore(tmp_path / "web_index.db")
    logs_dir = tmp_path / "logs" / "scanner"
    pending_dir = tmp_path / "records" / "pending"

    def _loader_factory(kind: DataSourceKind) -> _FakeFrameLoader:
        loader = _FakeFrameLoader(kind, frames)
        if loaders_out is not None:
            loaders_out.append(loader)
        return loader

    def _fast_factory(_settings: Settings, fast_cfg: FastScanConfig) -> SingleStageScanner:
        responder = fast_responder or (
            lambda _msgs: _make_reply(
                json.dumps(
                    {
                        "cycle_position": "normal_channel",
                        "direction": "bullish",
                        "action": "deep_dive",
                        "score": 82,
                        "order_direction": "做多",
                        "entry_hint": 95.0,
                        "stop_hint": 90.0,
                        "tp1_hint": 102.0,
                        "summary": "顺多通道回踩",
                    },
                    ensure_ascii=False,
                ),
                AIUsage(prompt_tokens=4000, cached_prompt_tokens=1000, completion_tokens=300),
            )
        )
        fc = _FakeChatClient(responder)
        if fast_clients_out is not None:
            fast_clients_out.append(fc)
        return SingleStageScanner(fc, fast_cfg)

    def _deep_factory(
        _settings: Settings, target_pending_dir: Path
    ) -> Callable[[KlineFrame, CancelToken], AnalysisRecord]:
        def _run(frame: KlineFrame, ct: CancelToken) -> AnalysisRecord:
            if deep_fn is not None:
                return deep_fn(frame, ct, target_pending_dir)
            return _make_fake_record(frame)

        return _run

    service = ScannerService(
        job_manager=job_manager,
        store=web_store,
        logs_dir=logs_dir,
        records_pending_dir=pending_dir,
        settings_loader=Settings,
        universe_loader=(lambda: universe) if universe is not None else None,
        frame_loader_factory=_loader_factory,
        fast_scanner_factory=_fast_factory,
        deep_analyzer_factory=_deep_factory,
    )
    app = create_app(auth_config=cfg, job_manager=job_manager)
    app.state.web_store = web_store
    app.state.scanner_service = service
    return TestClient(app), web_store, job_manager


def test_scanner_submit_defaults_to_ashare_runs_funnel_and_persists_sqlite_summary(
    tmp_path: Path,
) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000858": _make_trend_frame("000858", direction="bull", base_price=40.0),
        "301047": _make_trend_frame("301047", direction="bear", base_price=120.0),
    }
    loaders: list[_FakeFrameLoader] = []

    def _fast_reply(messages: list[dict[str, Any]]) -> AIReply:
        user_txt = messages[1]["content"]
        if "标的\uff1a600519" in user_txt:
            body = {
                "cycle_position": "normal_channel",
                "direction": "bullish",
                "action": "deep_dive",
                "score": 88,
                "order_direction": "做多",
                "entry_hint": 95.0,
                "stop_hint": 90.0,
                "tp1_hint": 102.0,
                "summary": "600519强势多头回踩",
            }
        else:
            body = {
                "cycle_position": "trading_range",
                "direction": "neutral",
                "action": "watch",
                "score": 55,
                "summary": "000858区间中轴观望",
            }
        return _make_reply(
            json.dumps(body, ensure_ascii=False),
            AIUsage(prompt_tokens=4200, cached_prompt_tokens=1000, completion_tokens=320),
        )

    client, store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        fast_responder=_fast_reply,
        loaders_out=loaders,
    )
    try:
        with client:
            # Validation: empty symbols rejected with 400
            bad_empty = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbols", "symbols": [], "mode": "prefilter"},
            )
            assert bad_empty.status_code == 400
            assert bad_empty.json()["error"]["code"] == "invalid_symbols"

            # Validation: mt5 rejected
            bad_src = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbol", "symbols": ["600519"], "source": "mt5"},
            )
            assert bad_src.status_code in (400, 422)

            # Submit funnel job without specifying source -> defaults to "ashare"
            resp = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbols",
                    "symbols": ["600519", "000858", "301047"],
                    "timeframe": "1d",
                    "mode": "funnel",
                    "long_only": True,
                    "top_deep": 10,
                    "min_deep_score": 65,
                    "concurrency": 2,
                },
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            assert job_id

            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "completed"
            assert detail["params"]["source"] == "ashare"
            assert detail["summary"]["source"] == "ashare"
            assert detail["summary"]["total_symbols"] == 3
            assert detail["summary"]["fetched_count"] == 3
            assert detail["summary"]["prefilter_passed"] == 2
            assert detail["summary"]["fast_scanned"] == 2
            assert detail["summary"]["deep_analyzed"] == 1
            assert detail["summary"]["deep_actionable_orders"] == 1
            assert detail["summary"]["total_cost_cny"] > 0
            assert detail["summary"]["total_tokens"] > 0
            assert detail["items"][0]["symbol"] == "600519"
            assert detail["items"][0]["deep"]["order_type"] == "限价单"

            # Default source passed to DataSourceFrameLoader was "ashare" and close() was invoked
            assert len(loaders) == 1
            assert loaders[0].source_kind == "ashare"
            assert loaders[0].closed is True

            # Listed in GET /api/scanner/jobs from SQLite
            listing = client.get("/api/scanner/jobs")
            assert listing.status_code == 200
            list_body = listing.json()
            assert list_body["total"] == 1
            assert list_body["jobs"][0]["job_id"] == job_id
            assert list_body["jobs"][0]["status"] == "completed"
            assert list_body["jobs"][0]["summary"]["deep_actionable_orders"] == 1

            # Persisted in SQLite WebStore with artifact path
            stored = store.get_job(job_id)
            assert stored is not None
            assert stored.status == "completed"
            assert stored.artifact_path is not None
            assert Path(stored.artifact_path).is_file()
    finally:
        jm.shutdown(wait=True)


def _parse_sse_stream_text(body: str) -> list[tuple[int, str, dict[str, Any]]]:
    events: list[tuple[int, str, dict[str, Any]]] = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        eid = 0
        ename = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                eid = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                ename = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((eid, ename, json.loads("\n".join(data_lines))))
    return events


def test_scanner_sse_streams_live_cost_tokens_actionable_and_replays_after_restart(
    tmp_path: Path,
) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000858": _make_trend_frame("000858", direction="bull", base_price=40.0),
    }

    def _fast_reply(messages: list[dict[str, Any]]) -> AIReply:
        sym = "600519" if "标的\uff1a600519" in messages[1]["content"] else "000858"
        body = (
            {
                "cycle_position": "normal_channel",
                "direction": "bullish",
                "action": "deep_dive",
                "score": 86,
                "order_direction": "做多",
                "entry_hint": 95.0,
                "stop_hint": 90.0,
                "tp1_hint": 102.0,
                "summary": "强势多头",
            }
            if sym == "600519"
            else {
                "cycle_position": "trading_range",
                "direction": "neutral",
                "action": "watch",
                "score": 52,
                "summary": "区间观望",
            }
        )
        return _make_reply(
            json.dumps(body, ensure_ascii=False),
            AIUsage(prompt_tokens=4000, cached_prompt_tokens=1000, completion_tokens=300),
        )

    client, store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        fast_responder=_fast_reply,
    )
    try:
        with client:
            resp = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbols",
                    "symbols": ["600519", "000858"],
                    "mode": "funnel",
                    "concurrency": 1,
                },
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]

            stream_resp = client.get(f"/api/scanner/jobs/{job_id}/stream")
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]

            events = _parse_sse_stream_text(stream_resp.text)
            names = [name for _, name, _ in events]
            assert "progress" in names
            assert "item_completed" in names
            assert names[-1] == "completed"

            progress_events = [data for _, name, data in events if name == "progress"]
            fast_progress = [p for p in progress_events if p.get("stage") == "fast"]
            deep_progress = [p for p in progress_events if p.get("stage") == "deep"]
            assert fast_progress, f"Missing fast progress events: {progress_events}"
            assert deep_progress, f"Missing deep progress events: {progress_events}"
            assert any(p["cost_cny"] > 0 and p["total_tokens"] > 0 for p in fast_progress)
            assert deep_progress[-1]["actionable_count"] == 1
            assert deep_progress[-1]["cost_cny"] > fast_progress[-1]["cost_cny"]

            # Reconnect using after_id replays strictly newer events
            mid_id = events[len(events) // 2][0]
            tail_resp = client.get(
                f"/api/scanner/jobs/{job_id}/stream",
                params={"after_id": mid_id},
            )
            tail_events = _parse_sse_stream_text(tail_resp.text)
            assert tail_events
            assert all(eid > mid_id for eid, _, _ in tail_events)
            assert tail_events[-1][1] == "completed"
    finally:
        jm.shutdown(wait=True)

    # Simulate server restart: fresh JobManager + ScannerService pointing at same SQLite store
    client2, _store2, jm2 = _make_scanner_client(tmp_path, frames=frames, store=store)
    try:
        with client2:
            restarted_stream = client2.get(f"/api/scanner/jobs/{job_id}/stream")
            assert restarted_stream.status_code == 200
            restarted_events = _parse_sse_stream_text(restarted_stream.text)
            assert len(restarted_events) == 1
            assert restarted_events[0][1] == "completed"
            assert restarted_events[0][2]["summary"]["deep_actionable_orders"] == 1
    finally:
        jm2.shutdown(wait=True)


def test_scanner_isolates_fetch_errors_handles_save_records_tempdir_and_ashare_universe(
    tmp_path: Path,
) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000002": RuntimeError("eastmoney timeout"),
        "000003": None,
    }
    observed_pending_dirs: list[Path] = []

    def _deep_recorder(frame: KlineFrame, _ct: CancelToken, pending_dir: Path) -> AnalysisRecord:
        observed_pending_dirs.append(pending_dir)
        # Simulate PendingWriter creating a file inside the provided directory
        pending_dir.mkdir(parents=True, exist_ok=True)
        (pending_dir / f"{frame.symbol}.json").write_text("{}", encoding="utf-8")
        return _make_fake_record(frame)

    client, _store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        deep_fn=_deep_recorder,
        universe=(
            ["600519", "000002", "000003"],
            {"600519": "贵州茅台", "000002": "万科A", "000003": "空数据股"},
        ),
    )
    real_pending_dir = tmp_path / "records" / "pending"
    try:
        with client:
            # 1. save_records=False + ashare_universe + fetch errors isolated
            resp = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "ashare_universe",
                    "mode": "funnel",
                    "save_records": False,
                    "concurrency": 1,
                },
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "completed"
            assert detail["summary"]["total_symbols"] == 3
            assert detail["summary"]["fetched_count"] == 1
            assert detail["summary"]["fetch_error_count"] == 2
            assert detail["summary"]["deep_actionable_orders"] == 1

            by_sym = {row["symbol"]: row for row in detail["items"]}
            assert by_sym["600519"]["name"] == "贵州茅台"
            assert by_sym["600519"]["fetch_error"] == ""
            assert by_sym["600519"]["deep"]["order_type"] == "限价单"
            assert "eastmoney timeout" in by_sym["000002"]["fetch_error"]
            assert by_sym["000002"]["stage"] == "fetch_error"
            assert by_sym["000003"]["fetch_error"] == "no_data"

            # save_records=False wrote into a temporary directory that was cleaned up!
            assert len(observed_pending_dirs) == 1
            assert observed_pending_dirs[0] != real_pending_dir
            assert not observed_pending_dirs[0].exists()
            assert not real_pending_dir.exists()

            # 2. save_records=True writes directly into records_pending_dir
            resp2 = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbol",
                    "symbols": ["600519"],
                    "mode": "deep",
                    "save_records": True,
                },
            )
            assert resp2.status_code == 202
            detail2 = _wait_terminal(client, resp2.json()["job_id"])
            assert detail2["status"] == "completed"
            assert len(observed_pending_dirs) == 2
            assert observed_pending_dirs[1] == real_pending_dir
            assert (real_pending_dir / "600519.json").is_file()
    finally:
        jm.shutdown(wait=True)


def test_scanner_cancel_preserves_checkpoint_and_resume_skips_completed_symbols(
    tmp_path: Path,
) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000858": _make_trend_frame("000858", direction="bull", base_price=40.0),
        "300750": _make_trend_frame("300750", direction="bull", base_price=60.0),
    }
    first_done = threading.Event()
    allow_second = threading.Event()
    called_symbols: list[str] = []
    call_lock = threading.Lock()

    def _controlled_fast(messages: list[dict[str, Any]]) -> AIReply:
        user_txt = messages[1]["content"]
        sym = "unknown"
        for candidate in ("600519", "000858", "300750"):
            if f"标的\uff1a{candidate}" in user_txt:
                sym = candidate
                break
        with call_lock:
            called_symbols.append(sym)
            call_num = len(called_symbols)
        if call_num == 1:
            # Complete 1st symbol quickly so it flushes to checkpoint JSONL
            first_done.set()
        elif call_num == 2:
            # Wait briefly so cancellation hits before finishing the rest
            allow_second.wait(timeout=3.0)
        return _make_reply(
            json.dumps(
                {
                    "cycle_position": "normal_channel",
                    "direction": "bullish",
                    "action": "watch",
                    "score": 60,
                    "summary": f"{sym}快扫完成",
                },
                ensure_ascii=False,
            ),
            AIUsage(prompt_tokens=4000, cached_prompt_tokens=1000, completion_tokens=300),
        )

    client, _store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        fast_responder=_controlled_fast,
    )
    try:
        with client:
            resp1 = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbols",
                    "symbols": ["600519", "000858", "300750"],
                    "mode": "fast",
                    "concurrency": 1,
                },
            )
            assert resp1.status_code == 202
            job1_id = resp1.json()["job_id"]
            ckpt_path = Path(resp1.json()["checkpoint_path"])

            # Wait until symbol #1 has completed and checkpointed, then cancel
            assert first_done.wait(timeout=5.0)
            # Small yield so checkpoint flush completes before cancel is seen by worker #2
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not ckpt_path.is_file():
                time.sleep(0.01)

            cancel_resp = client.post(f"/api/scanner/jobs/{job1_id}/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["cancel_requested"] is True
            allow_second.set()

            detail1 = _wait_terminal(client, job1_id)
            assert detail1["status"] == "cancelled"
            assert ckpt_path.is_file()
            assert ckpt_path.name == f"{job1_id}.checkpoint.jsonl"
            assert detail1["summary"]["can_resume"] is True

            completed_before_resume = list(called_symbols)
            assert 1 <= len(completed_before_resume) < 3

            # Resume from job1_id (minimal resume payload inherits symbols & mode from job1!)
            resp2 = client.post(
                "/api/scanner/jobs",
                json={"resume_job_id": job1_id},
            )
            assert resp2.status_code == 202
            job2_id = resp2.json()["job_id"]
            assert job2_id != job1_id

            detail2 = _wait_terminal(client, job2_id)
            assert detail2["status"] == "completed"
            assert detail2["summary"]["fast_scanned"] == 3
            assert detail2["summary"]["fast_from_cache"] == len(completed_before_resume)

            # Previously checkpointed symbols were NEVER called a second time!
            assert len(called_symbols) == 3
            assert len(set(called_symbols)) == 3

            # Verify cancelled job's SSE stream ended with "cancelled" event
            cancel_stream = client.get(f"/api/scanner/jobs/{job1_id}/stream")
            assert cancel_stream.status_code == 200
            cancel_events = _parse_sse_stream_text(cancel_stream.text)
            assert cancel_events[-1][1] == "cancelled"

            # Invalid / nonexistent resume_job_id rejected cleanly
            bad_resume_404 = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbol", "symbols": ["600519"], "resume_job_id": "scan_missing"},
            )
            assert bad_resume_404.status_code == 404
            assert bad_resume_404.json()["error"]["code"] == "resume_job_not_found"

            bad_resume_400 = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbol", "symbols": ["600519"], "resume_job_id": "../secret"},
            )
            assert bad_resume_400.status_code == 400
            assert bad_resume_400.json()["error"]["code"] == "invalid_job_id"
    finally:
        jm.shutdown(wait=True)


def test_scanner_budget_cap_circuit_breaker_halts_remaining_symbols(tmp_path: Path) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        f"60000{i}": _make_trend_frame(f"60000{i}", direction="bull")
        for i in range(5)
    }
    fast_clients: list[_FakeChatClient] = []

    def _expensive_reply(_messages: list[dict[str, Any]]) -> AIReply:
        # ~¥0.014 per call at deepseek_flash_offpeak -> 2 calls exceed ¥0.02 budget
        return _make_reply(
            json.dumps(
                {
                    "cycle_position": "normal_channel",
                    "direction": "bullish",
                    "action": "watch",
                    "score": 55,
                    "summary": "测试预算熔断",
                },
                ensure_ascii=False,
            ),
            AIUsage(prompt_tokens=10_000, cached_prompt_tokens=0, completion_tokens=1_000),
        )

    client, _store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        fast_responder=_expensive_reply,
        fast_clients_out=fast_clients,
    )
    try:
        with client:
            resp = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbols",
                    "symbols": list(frames.keys()),
                    "mode": "fast",
                    "concurrency": 1,
                    "max_budget_cny": 0.02,
                    "pricing_preset": "deepseek_flash_offpeak",
                },
            )
            assert resp.status_code == 202
            detail = _wait_terminal(client, resp.json()["job_id"])
            assert detail["status"] == "completed"
            assert detail["summary"]["budget_stopped"] is True
            assert detail["summary"]["fast_scanned"] < 5
            assert len(fast_clients) == 1
            assert len(fast_clients[0].calls) == detail["summary"]["fast_scanned"]
    finally:
        jm.shutdown(wait=True)


def test_scanner_filtering_sorting_pagination_and_csv_md_json_exports(tmp_path: Path) -> None:
    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000858": _make_trend_frame("000858", direction="bull", base_price=40.0),
        "300750": _make_trend_frame("300750", direction="bull", base_price=60.0),
        "301047": _make_trend_frame("301047", direction="bear", base_price=120.0),
    }

    def _fast_reply(messages: list[dict[str, Any]]) -> AIReply:
        txt = messages[1]["content"]
        if "标的\uff1a600519" in txt:
            body = {
                "cycle_position": "normal_channel",
                "direction": "bullish",
                "action": "deep_dive",
                "score": 90,
                "order_direction": "做多",
                "entry_hint": 95.0,
                "stop_hint": 90.0,
                "tp1_hint": 102.0,
                "summary": "茅台突破回踩",
            }
        elif "标的\uff1a300750" in txt:
            body = {
                "cycle_position": "broad_channel",
                "direction": "bullish",
                "action": "deep_dive",
                "score": 76,
                "order_direction": "做多",
                "entry_hint": 105.0,
                "stop_hint": 100.0,
                "tp1_hint": 112.0,
                "summary": "宁德多头趋势",
            }
        elif "标的\uff1a000858" in txt:
            body = {
                "cycle_position": "trading_range",
                "direction": "neutral",
                "action": "watch",
                "score": 55,
                "summary": "五粮液震荡观望",
            }
        else:
            body = {
                "cycle_position": "broad_channel",
                "direction": "bearish",
                "action": "deep_dive",
                "score": 82,
                "order_direction": "做空",
                "entry_hint": 75.0,
                "stop_hint": 80.0,
                "tp1_hint": 68.0,
                "summary": "空头顺势",
            }
        return _make_reply(
            json.dumps(body, ensure_ascii=False),
            AIUsage(prompt_tokens=3000, cached_prompt_tokens=500, completion_tokens=200),
        )

    def _deep_fn(frame: KlineFrame, _ct: CancelToken, _pending_dir: Path) -> AnalysisRecord:
        if frame.symbol == "600519":
            return _make_fake_record(
                frame, order_type="限价单", order_direction="做多", confidence=88
            )
        if frame.symbol == "300750":
            return _make_fake_record(
                frame, order_type="突破单", order_direction="做多", confidence=71
            )
        return _make_fake_record(
            frame, order_type="不下单", order_direction=None, confidence=42
        )

    client, _store, jm = _make_scanner_client(
        tmp_path,
        frames=frames,
        fast_responder=_fast_reply,
        deep_fn=_deep_fn,
    )
    try:
        with client:
            resp = client.post(
                "/api/scanner/jobs",
                json={
                    "target_type": "symbols",
                    "symbols": ["600519", "000858", "300750", "301047"],
                    "mode": "funnel",
                    "long_only": False,
                    "concurrency": 2,
                },
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            _wait_terminal(client, job_id)

            # Filter by action=watch -> only 000858
            r_watch = client.get(f"/api/scanner/jobs/{job_id}", params={"action": "watch"})
            assert r_watch.status_code == 200
            assert [i["symbol"] for i in r_watch.json()["items"]] == ["000858"]

            # Filter by order_type=突破单 -> only 300750
            r_breakout = client.get(
                f"/api/scanner/jobs/{job_id}", params={"order_type": "突破单"}
            )
            assert [i["symbol"] for i in r_breakout.json()["items"]] == ["300750"]

            # Filter by order_type=actionable -> 600519 and 300750
            r_act = client.get(
                f"/api/scanner/jobs/{job_id}", params={"order_type": "actionable"}
            )
            assert [i["symbol"] for i in r_act.json()["items"]] == ["600519", "300750"]

            # Filter by direction=做多 & min_score=80 -> only 600519 (conf=88)
            r_dir_score = client.get(
                f"/api/scanner/jobs/{job_id}",
                params={"direction": "做多", "min_score": 80},
            )
            assert [i["symbol"] for i in r_dir_score.json()["items"]] == ["600519"]

            # Sort by symbol asc + pagination
            r_page1 = client.get(
                f"/api/scanner/jobs/{job_id}",
                params={"sort_by": "symbol", "sort_dir": "asc", "limit": 2, "offset": 0},
            )
            assert r_page1.json()["total_items"] == 4
            assert r_page1.json()["filtered_items"] == 4
            assert [i["symbol"] for i in r_page1.json()["items"]] == ["000858", "300750"]

            r_page2 = client.get(
                f"/api/scanner/jobs/{job_id}",
                params={"sort_by": "symbol", "sort_dir": "asc", "limit": 2, "offset": 2},
            )
            assert [i["symbol"] for i in r_page2.json()["items"]] == ["301047", "600519"]

            # Sort by score desc
            r_score = client.get(
                f"/api/scanner/jobs/{job_id}",
                params={"sort_by": "score", "sort_dir": "desc"},
            )
            scores = [i["effective_score"] for i in r_score.json()["items"]]
            assert scores == sorted(scores, reverse=True)

            # Exports: CSV (UTF-8-BOM), Markdown, JSON
            csv_resp = client.get(
                f"/api/scanner/jobs/{job_id}/export", params={"format": "csv"}
            )
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            assert f'scanner_{job_id}.csv' in csv_resp.headers["content-disposition"]
            assert csv_resp.content.startswith(b"\xef\xbb\xbf")
            csv_text = csv_resp.content.decode("utf-8-sig")
            assert "symbol,name,timeframe" in csv_text
            assert "600519" in csv_text
            assert "突破单" in csv_text

            md_resp = client.get(
                f"/api/scanner/jobs/{job_id}/export", params={"format": "md"}
            )
            assert md_resp.status_code == 200
            assert "text/markdown" in md_resp.headers["content-type"]
            assert f'scanner_{job_id}.md' in md_resp.headers["content-disposition"]
            assert "# PA Agent 市场扫描报告" in md_resp.text
            assert "600519" in md_resp.text

            json_resp = client.get(
                f"/api/scanner/jobs/{job_id}/export", params={"format": "json"}
            )
            assert json_resp.status_code == 200
            assert "application/json" in json_resp.headers["content-type"]
            exported_json = json_resp.json()
            assert exported_json["deep_actionable_orders"] == 2
            assert len(exported_json["items"]) == 4
    finally:
        jm.shutdown(wait=True)


def test_scanner_reconciles_interrupted_jobs_on_restart_and_runs_prefilter_without_api_key(
    tmp_path: Path,
) -> None:
    store = WebStore(tmp_path / "web_index.db")
    logs_dir = tmp_path / "logs" / "scanner"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt = logs_dir / "scan_crashed01.checkpoint.jsonl"
    ckpt.write_text("", encoding="utf-8")

    # Seed a job left in "running" state from a simulated previous process crash
    store.upsert_job(
        job_id="scan_crashed01",
        kind="scanner",
        status="running",
        params={"target_type": "symbols", "symbols": ["600519"], "mode": "fast", "source": "ashare"},
        summary={"mode": "fast", "total_symbols": 1, "checkpoint_path": str(ckpt)},
    )

    frames: dict[str, KlineFrame | None | Exception] = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
    }
    cfg = resolve_auth_config(host="127.0.0.1", password="")
    jm = JobManager(max_workers=2)
    # Default fast/deep factories (None) + empty api_key -> prefilter mode must still work!
    svc = ScannerService(
        job_manager=jm,
        store=store,
        logs_dir=logs_dir,
        records_pending_dir=tmp_path / "records" / "pending",
        settings_loader=Settings,
        frame_loader_factory=lambda kind: _FakeFrameLoader(kind, frames),
    )
    app = create_app(auth_config=cfg, job_manager=jm)
    app.state.web_store = store
    app.state.scanner_service = svc

    try:
        with TestClient(app) as client:
            # Orphaned running job was reconciled to cancelled and marked resumable
            reconciled = client.get("/api/scanner/jobs/scan_crashed01")
            assert reconciled.status_code == 200
            assert reconciled.json()["status"] == "cancelled"
            assert reconciled.json()["summary"]["interrupted"] is True
            assert reconciled.json()["summary"]["can_resume"] is True

            # AI mode without API key fails fast with 400 api_key_not_configured
            no_key = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbol", "symbols": ["600519"], "mode": "fast"},
            )
            assert no_key.status_code == 400
            assert no_key.json()["error"]["code"] == "api_key_not_configured"

            # Zero-token prefilter mode succeeds with zero API key configured
            pre_resp = client.post(
                "/api/scanner/jobs",
                json={"target_type": "symbol", "symbols": ["600519"], "mode": "prefilter"},
            )
            assert pre_resp.status_code == 202
            pre_detail = _wait_terminal(client, pre_resp.json()["job_id"])
            assert pre_detail["status"] == "completed"
            assert pre_detail["summary"]["prefilter_passed"] == 1
            assert pre_detail["summary"]["total_cost_cny"] == 0.0
    finally:
        jm.shutdown(wait=True)
