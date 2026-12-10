"""Unit & integration tests for pa_agent.scanner (prefilter, single-stage, funnel, checkpoint)."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
import tiktoken

from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.data.base import KlineBar, KlineFrame
from pa_agent.data.snapshot import compute_indicators
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.scanner import (
    FAST_SCAN_SYSTEM_PROMPT,
    FastScanConfig,
    FunnelConfig,
    MarketFunnelRunner,
    PrefilterConfig,
    ScanCheckpointStore,
    SingleStageScanner,
    build_fast_scan_messages,
    evaluate_prefilter,
    export_csv_report,
    export_json_report,
    export_markdown_report,
    is_st_or_delisting,
    load_symbols_from_file,
    normalize_fast_scan_payload,
    resolve_pricing_rate,
)
from pa_agent.scanner.__main__ import build_arg_parser
from pa_agent.util.threading import CancelToken

_DAY_MS = 86_400_000
_BASE_TS = 1_700_000_000_000


def _make_trend_frame(
    symbol: str,
    *,
    direction: str = "bull",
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
            # Sideways range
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
        timeframe="1d",
        bars=tuple(bars_newest),
        indicators=indicators,
        snapshot_ts_local_ms=int(bars_newest[0].ts_open) + _DAY_MS,
    )


class _FakeChatClient:
    """Thread-safe fake LLMClient recording call count and returning canned JSON."""

    def __init__(self, responder: Any) -> None:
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


def _make_reply(content: str, usage: AIUsage) -> AIReply:
    return AIReply(
        content=content,
        reasoning_content="",
        usage=usage,
        raw={},
        request_id="req-test",
        latency_ms=12.0,
    )


def _make_fake_record(
    frame: KlineFrame,
    *,
    order_type: str = "限价单",
    order_direction: str | None = "做多",
    entry: float | None = 95.0,
    stop: float | None = 90.0,
    tp1: float | None = 100.0,
    tp2: float | None = 105.0,
    win_rate: int | None = 58,
    confidence: int | None = 72,
    prompt_tokens: int = 35_000,
    cached_tokens: int = 18_000,
    completion_tokens: int = 3_800,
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


# ── Prefilter tests ───────────────────────────────────────────────────────────


def test_st_name_detection() -> None:
    assert is_st_or_delisting("*ST华微")
    assert is_st_or_delisting("ST康美")
    assert is_st_or_delisting("退市园城")
    assert not is_st_or_delisting("贵州茅台")
    assert not is_st_or_delisting("ETHUSDT")


def test_prefilter_rejects_st_and_low_liquidity() -> None:
    frame = _make_trend_frame("600001", direction="bull", amount=2_000_000.0)
    res_st = evaluate_prefilter(frame, PrefilterConfig(exclude_st=True), name="*ST示例")
    assert not res_st.passed
    assert res_st.reject_reason == "st_or_delisting"

    res_liq = evaluate_prefilter(
        frame, PrefilterConfig(min_avg_amount_5d=10_000_000.0), name="示例股"
    )
    assert not res_liq.passed
    assert res_liq.reject_reason.startswith("low_liquidity")


def test_prefilter_long_only_rejects_strong_bear_and_allows_bull() -> None:
    bull = _make_trend_frame("600519", direction="bull", base_price=50.0, step=0.7)
    bear = _make_trend_frame("301047", direction="bear", base_price=120.0, step=0.7)

    bull_res = evaluate_prefilter(bull, PrefilterConfig(long_only=True))
    assert bull_res.passed
    assert bull_res.direction == "bullish"
    assert bull_res.score >= 70

    bear_long_only = evaluate_prefilter(bear, PrefilterConfig(long_only=True))
    assert not bear_long_only.passed
    assert bear_long_only.reject_reason == "long_only_bearish_ais"

    bear_both = evaluate_prefilter(bear, PrefilterConfig(long_only=False))
    assert bear_both.passed
    assert bear_both.direction == "bearish"


# ── Single-stage fast scanner tests ───────────────────────────────────────────


def test_fast_scan_prompt_compactness() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    sys_tok = len(enc.encode(FAST_SCAN_SYSTEM_PROMPT))
    assert sys_tok < 1500

    frame = _make_trend_frame("600519", direction="bull", n_bars=100)
    msgs = build_fast_scan_messages(frame, config=FastScanConfig(max_bars=60))
    assert len(msgs) == 2
    usr_tok = len(enc.encode(msgs[1]["content"]))
    assert usr_tok < 5500


def test_single_stage_scanner_parses_json_and_tracks_cost() -> None:
    frame = _make_trend_frame("600519", direction="bull")
    payload = {
        "cycle_position": "normal_channel",
        "direction": "bullish",
        "action": "deep_dive",
        "score": 82,
        "setup_type": "H2",
        "order_direction": "做多",
        "entry_hint": 95.5,
        "stop_hint": 91.0,
        "tp1_hint": 102.0,
        "key_signals": ["均线多头排列", "H2回踩企稳"],
        "summary": "顺多通道回踩EMA20，值得精析",
    }
    usage = AIUsage(
        prompt_tokens=4500,
        cached_prompt_tokens=1000,
        completion_tokens=350,
        total_tokens=4850,
    )
    client = _FakeChatClient(
        lambda _msgs: _make_reply(
            f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```", usage
        )
    )
    scanner = SingleStageScanner(
        client, FastScanConfig(long_only=True, pricing_preset="deepseek_flash_offpeak")
    )
    res = scanner.scan_one(frame)

    assert not res.error
    assert res.action == "deep_dive"
    assert res.score == 82
    assert res.order_direction == "做多"
    assert res.entry_hint == 95.5
    assert res.cost_cny == pytest.approx(resolve_pricing_rate("deepseek_flash_offpeak").cost_cny(usage))


def test_fast_scan_long_only_blocks_short_recommendation() -> None:
    frame = _make_trend_frame("301047", direction="bear", base_price=120.0)
    res = normalize_fast_scan_payload(
        {
            "cycle_position": "broad_channel",
            "direction": "bearish",
            "action": "deep_dive",
            "score": 85,
            "order_direction": "做空",
            "entry_hint": 96.0,
            "stop_hint": 104.0,
            "tp1_hint": 84.0,
            "summary": "反抽阻力做空",
        },
        frame=frame,
        config=FastScanConfig(long_only=True),
    )
    assert res.action == "skip"
    assert res.order_direction is None
    assert res.entry_hint is None


def test_fast_scan_clears_invalid_price_geometry_and_handles_errors() -> None:
    frame = _make_trend_frame("600519", direction="bull")
    bad_geom = normalize_fast_scan_payload(
        {
            "cycle_position": "normal_channel",
            "direction": "bullish",
            "action": "deep_dive",
            "score": 75,
            "order_direction": "做多",
            "entry_hint": 95.0,
            "stop_hint": 99.0,  # invalid: stop > entry for long
            "tp1_hint": 102.0,
        },
        frame=frame,
        config=FastScanConfig(long_only=True),
    )
    assert bad_geom.entry_hint is None
    assert bad_geom.stop_hint is None
    assert bad_geom.tp1_hint is None

    def _boom(_msgs: Any) -> AIReply:
        raise RuntimeError("network timeout")

    scanner = SingleStageScanner(_FakeChatClient(_boom))
    err_res = scanner.scan_one(frame)
    assert err_res.action == "skip"
    assert "RuntimeError" in err_res.error


# ── Checkpoint & Funnel end-to-end tests ──────────────────────────────────────


def test_funnel_single_symbol_fast_and_deep_modes() -> None:
    frame = _make_trend_frame("301047", direction="bear", base_price=120.0)
    fast_client = _FakeChatClient(
        lambda _msgs: _make_reply(
            json.dumps(
                {
                    "cycle_position": "broad_channel",
                    "direction": "bearish",
                    "action": "watch",
                    "score": 52,
                    "summary": "空头通道观望",
                }
            ),
            AIUsage(prompt_tokens=4000, cached_prompt_tokens=1000, completion_tokens=300),
        )
    )
    deep_calls: list[str] = []

    def _deep(f: KlineFrame, _ct: CancelToken) -> AnalysisRecord:
        deep_calls.append(f.symbol)
        return _make_fake_record(f)

    runner = MarketFunnelRunner(
        frame_loader=lambda sym, _tf, _n: frame if sym == "301047" else None,
        fast_scanner=SingleStageScanner(fast_client, FastScanConfig(long_only=False)),
        deep_analyzer=_deep,
    )

    # Single-symbol fast request (skips prefilter, never invokes deep)
    fast_summary = runner.run(
        ["301047"],
        FunnelConfig(
            mode="fast",
            skip_prefilter=True,
            fast=FastScanConfig(long_only=False),
        ),
    )
    assert fast_summary.fast_scanned == 1
    assert fast_summary.deep_analyzed == 0
    assert len(fast_client.calls) == 1
    assert deep_calls == []

    # Single-symbol deep request (skips fast, invokes deep directly)
    deep_summary = runner.run(
        ["301047"],
        FunnelConfig(mode="deep", skip_prefilter=True),
    )
    assert deep_summary.fast_scanned == 0
    assert deep_summary.deep_analyzed == 1
    assert deep_summary.deep_actionable_orders == 1
    assert deep_calls == ["301047"]


def test_funnel_full_pipeline_checkpoint_resume_and_exports(tmp_path: Path) -> None:
    frames = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0),
        "000858": _make_trend_frame("000858", direction="bull", base_price=40.0),
        "301047": _make_trend_frame("301047", direction="bear", base_price=120.0),
    }

    def _fast_reply(messages: list[dict[str, Any]]) -> AIReply:
        user_txt = messages[1]["content"]
        if "标的：600519" in user_txt:
            body = {
                "cycle_position": "normal_channel",
                "direction": "bullish",
                "action": "deep_dive",
                "score": 88,
                "order_direction": "做多",
                "entry_hint": 95.0,
                "stop_hint": 90.0,
                "tp1_hint": 101.0,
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

    fast_client = _FakeChatClient(_fast_reply)
    deep_calls: list[str] = []

    def _deep(f: KlineFrame, _ct: CancelToken) -> AnalysisRecord:
        deep_calls.append(f.symbol)
        return _make_fake_record(f)

    ckpt_path = tmp_path / "scan.jsonl"
    cfg = FunnelConfig(
        mode="funnel",
        prefilter=PrefilterConfig(long_only=True),
        fast=FastScanConfig(long_only=True, min_deep_score=65),
        top_deep=10,
        min_deep_score=65,
        concurrency=2,
    )

    runner1 = MarketFunnelRunner(
        frame_loader=lambda sym, _tf, _n: frames.get(sym),
        fast_scanner=SingleStageScanner(fast_client, cfg.fast),
        deep_analyzer=_deep,
        checkpoint=ScanCheckpointStore(ckpt_path),
    )
    summary1 = runner1.run(
        ["600519", "000858", "301047"],
        cfg,
        names={"600519": "贵州茅台", "000858": "五粮液", "301047": "义翘神州"},
    )
    # 301047 filtered out at layer 0 (bearish under long_only)
    assert summary1.prefilter_passed == 2
    assert summary1.fast_scanned == 2
    assert summary1.deep_analyzed == 1
    assert summary1.deep_actionable_orders == 1
    assert deep_calls == ["600519"]
    assert summary1.items[0].symbol == "600519"
    assert summary1.total_cost_cny > 0

    # Resume on exact same closed bar snapshot -> 0 new API calls!
    fast_calls_before = len(fast_client.calls)
    runner2 = MarketFunnelRunner(
        frame_loader=lambda sym, _tf, _n: frames.get(sym),
        fast_scanner=SingleStageScanner(fast_client, cfg.fast),
        deep_analyzer=_deep,
        checkpoint=ScanCheckpointStore(ckpt_path),
    )
    summary2 = runner2.run(["600519", "000858", "301047"], cfg)
    assert len(fast_client.calls) == fast_calls_before
    assert deep_calls == ["600519"]
    assert summary2.fast_from_cache == 2
    assert summary2.deep_from_cache == 1
    assert summary2.total_cost_cny == 0.0

    # New bar advances last_bar_ts_ms -> checkpoint does NOT serve stale result
    frames_next_day = {
        "600519": _make_trend_frame("600519", direction="bull", base_price=50.0, ts_offset_ms=_DAY_MS),
    }
    runner3 = MarketFunnelRunner(
        frame_loader=lambda sym, _tf, _n: frames_next_day.get(sym),
        fast_scanner=SingleStageScanner(fast_client, cfg.fast),
        deep_analyzer=_deep,
        checkpoint=ScanCheckpointStore(ckpt_path),
    )
    summary3 = runner3.run(["600519"], cfg)
    assert len(fast_client.calls) == fast_calls_before + 1
    assert summary3.fast_from_cache == 0
    assert summary3.deep_from_cache == 0

    # Reports export cleanly
    j_path = export_json_report(summary1, tmp_path / "out/summary.json")
    c_path = export_csv_report(summary1, tmp_path / "out/results.csv")
    m_path = export_markdown_report(summary1, tmp_path / "out/report.md")
    assert json.loads(j_path.read_text(encoding="utf-8"))["deep_actionable_orders"] == 1
    assert "600519" in c_path.read_text(encoding="utf-8-sig")
    assert "贵州茅台" in m_path.read_text(encoding="utf-8")


def test_budget_circuit_breaker_halts_remaining_symbols() -> None:
    frames = {
        f"60000{i}": _make_trend_frame(f"60000{i}", direction="bull")
        for i in range(5)
    }
    client = _FakeChatClient(
        lambda _msgs: _make_reply(
            json.dumps({"cycle_position": "normal_channel", "direction": "bullish", "action": "watch", "score": 50}),
            # ~¥0.014 per call at flash_offpeak -> 2 calls exceed ¥0.02 budget
            AIUsage(prompt_tokens=10_000, cached_prompt_tokens=0, completion_tokens=1_000),
        )
    )
    cfg = FunnelConfig(
        mode="fast",
        concurrency=1,
        max_budget_cny=0.02,
        pricing_preset="deepseek_flash_offpeak",
        fast=FastScanConfig(pricing_preset="deepseek_flash_offpeak"),
    )
    runner = MarketFunnelRunner(
        frame_loader=lambda sym, _tf, _n: frames[sym],
        fast_scanner=SingleStageScanner(client, cfg.fast),
    )
    summary = runner.run(list(frames.keys()), cfg)
    assert summary.budget_stopped is True
    assert summary.fast_scanned < 5
    assert len(client.calls) == summary.fast_scanned


def test_load_symbols_from_file_and_cli_parser(tmp_path: Path) -> None:
    csv_file = tmp_path / "syms.csv"
    csv_file.write_text("symbol,name\n600519,贵州茅台\n301047,义翘神州\n600519,贵州茅台\n", encoding="utf-8")
    syms, names = load_symbols_from_file(csv_file)
    assert syms == ["600519", "301047"]
    assert names["600519"] == "贵州茅台"

    parser = build_arg_parser()
    args_single = parser.parse_args(["--symbol", "301047", "--tf", "1d", "--mode", "fast"])
    assert args_single.symbol == "301047"
    assert args_single.mode == "fast"
    assert args_single.long_only is True

    args_batch = parser.parse_args(
        ["--universe", "ashare", "--mode", "funnel", "--allow-short", "--top-deep", "50", "--max-budget-cny", "30"]
    )
    assert args_batch.universe == "ashare"
    assert args_batch.long_only is False
    assert args_batch.top_deep == 50
    assert args_batch.max_budget_cny == 30.0
