"""Single-stage fast Al Brooks Price Action scanner engine.

Designed for both single-symbol fast lookups and high-throughput whole-market
funnel screening (4,000+ stocks) at ~1/6 the cost of full two-stage analysis:
- Static KV-cacheable system prompt (~900 tokens) shared across all symbols
- Compact per-symbol user prompt (recent closed K-lines + deterministic features)
- Minimal structured JSON output (~250–400 tokens) with strict post-validation
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Protocol

from pa_agent.ai.cycle_enums import CYCLE_POSITION_ZH
from pa_agent.ai.kline_features import bar_candle_direction_label, compute_kline_geometry_features
from pa_agent.ai.market_features import (
    compute_simple_market_features,
    render_simple_market_features,
)
from pa_agent.ai.provider import AIReply, AIUsage
from pa_agent.data.base import KlineFrame
from pa_agent.data.datetime_ts import format_epoch_for_display
from pa_agent.scanner.models import (
    FastAction,
    FastScanConfig,
    FastScanResult,
    PrefilterResult,
    resolve_pricing_rate,
)
from pa_agent.util.threading import CancelToken

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)

FAST_SCAN_SYSTEM_PROMPT = """\
你是 Al Brooks（阿尔·布鲁克斯）价格行为交易快速筛查引擎。任务：单次请求完成市场周期判断、交易机会打分与候选三价提示，筛选真正值得进入完整两阶段精析的标的。

## 核心价格行为原则
1. **周期与背景优先（Market Cycle）**：先识别 8 种市场周期之一：`spike`（尖峰）、`micro_channel`（微通道）、`tight_channel`（窄通道）、`normal_channel`（常规通道）、`broad_channel`（宽幅通道）、`trending_tr`（趋势型区间）、`trading_range`（震荡区间）、`extreme_tr`（极端铁丝网/混乱，禁入场）或 `unknown`。
2. **铁律（永不违背）**：
   - 严禁在震荡区间中轴追单；区间只在下 1/3 做多、上 1/3 做空（若启用 `long_only` 则严格只评做多机会，严禁推荐做空）。
   - 严禁在连续强空头趋势/窄下跌通道中盲目逆势抄底，除非已有明确双底/楔形底/破位失败且站稳信号。
   - 严禁在买/卖高潮刚刚触发（1–3 根内）追方向，高潮后通常进入约 10 根两腿调整（TBTL）。
   - 铁丝网（高重叠、多十字星、贴扁平 EMA20）一律 `action="skip"`。
   - 所有候选三价必须满足几何秩序与基本正期望：做多 `stop_hint < entry_hint < tp1_hint`，做空 `tp1_hint < entry_hint < stop_hint`，且 `|tp1 - entry| >= |entry - stop|`（TP1 盈亏比 ≥ 1.0）。
3. **三档行动分级（action）**：
   - `deep_dive`（`score` 65–100）：结构清晰、位置合理（顺势回踩 H1/H2/L1/L2、突破回踩、区间边界反转或明确计划型限价位），值得送入完整两阶段精析。
   - `watch`（`score` 40–64）：方向或结构有潜力，但当前位置偏中轴/缺确认棒/刚高潮待冷却，仅观察不急于精析。
   - `skip`（`score` 0–39）：逆 `long_only` 方向、极端铁丝网、数据混沌或无任何合理入场结构。

## 严格输出格式
仅在正文输出单个裸 JSON 对象（简体中文，首 `{` 尾 `}`，禁止 Markdown 代码围栏、禁止解释前缀、禁止调用工具）：
{
  "cycle_position": "spike|micro_channel|tight_channel|normal_channel|broad_channel|trending_tr|trading_range|extreme_tr|unknown",
  "direction": "bullish|bearish|neutral",
  "action": "deep_dive|watch|skip",
  "score": 72,
  "setup_type": "H1|H2|L1|L2|MTR|wedge|tr_boundary|breakout_pullback|none",
  "order_direction": "做多|做空|null",
  "entry_hint": null,
  "stop_hint": null,
  "tp1_hint": null,
  "key_signals": ["≤35字要点1", "≤35字要点2"],
  "summary": "≤80字精炼结论与关键价位依据"
}
规则：`action="skip"` 时 `order_direction/entry_hint/stop_hint/tp1_hint` 全为 `null`；`long_only=true` 时严禁输出 `order_direction="做空"`（空头标的直接 `action="skip"`）。""".strip()


class ChatClientProtocol(Protocol):
    """Minimal public seam matching :class:`pa_agent.ai.provider.LLMClient`."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        cancel_token: CancelToken | None = None,
        timeout_s: float = 600.0,
    ) -> AIReply: ...


def _fmt_num(val: float) -> str:
    if not math.isfinite(val):
        return "N/A"
    abs_v = abs(val)
    if abs_v >= 1000:
        s = f"{val:.2f}"
    elif abs_v >= 1:
        s = f"{val:.3f}"
    else:
        s = f"{val:.5f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _render_compact_bars(frame: KlineFrame, max_bars: int) -> str:
    bars = frame.bars[: max(1, max_bars)]
    ema20 = frame.indicators.ema20[: len(bars)]
    atr14 = frame.indicators.atr14[: len(bars)]
    geoms = {g.seq: g for g in compute_kline_geometry_features(frame)}

    header = "序号|时间|方向|开|高|低|收|量|EMA20|ATR14|类型"
    lines = [header]
    for idx in range(len(bars) - 1, -1, -1):
        bar = bars[idx]
        ts_str = format_epoch_for_display(bar.ts_open)
        if ts_str.endswith(" 00:00"):
            ts_str = ts_str[:-6]
        direction_lbl = bar_candle_direction_label(bar)
        e_str = _fmt_num(ema20[idx]) if idx < len(ema20) else "N/A"
        a_str = _fmt_num(atr14[idx]) if idx < len(atr14) else "N/A"
        geom = geoms.get(bar.seq)
        bar_type = geom.bar_type if geom is not None else ""
        lines.append(
            f"K{bar.seq}|{ts_str}|{direction_lbl}|{_fmt_num(bar.open)}|{_fmt_num(bar.high)}|"
            f"{_fmt_num(bar.low)}|{_fmt_num(bar.close)}|{_fmt_num(bar.volume)}|{e_str}|{a_str}|{bar_type}"
        )
    return "\n".join(lines)


def build_fast_scan_messages(
    frame: KlineFrame,
    *,
    config: FastScanConfig | None = None,
    prefilter: PrefilterResult | None = None,
    kronos_summary_text: str | None = None,
) -> list[dict[str, Any]]:
    """Build ``[system, user]`` messages for single-stage fast PA scanning."""
    cfg = config or FastScanConfig()
    feats = compute_simple_market_features(frame)
    features_md = render_simple_market_features(feats)
    bars_table = _render_compact_bars(frame, cfg.max_bars)

    mode_note = (
        "严格仅做多（long_only=true）：只筛选做多机会，空头趋势或无多头结构直接输出 action=skip。"
        if cfg.long_only
        else "双向模式（long_only=false）：可评估做多或做空顺势/边界机会。"
    )
    prefilter_line = ""
    if prefilter is not None:
        reasons_txt = ",".join(prefilter.reasons) if prefilter.reasons else "无"
        prefilter_line = (
            f"\n程序初筛：direction={prefilter.direction}, always_in={prefilter.always_in}, "
            f"zone={prefilter.zone}, swing={prefilter.swing_structure}, "
            f"score={prefilter.score}, tags=[{reasons_txt}]"
        )

    kronos_block = ""
    if kronos_summary_text and kronos_summary_text.strip():
        kronos_block = f"## Kronos 量化统计软参考\n{kronos_summary_text.strip()}\n\n"

    user_content = (
        f"标的：{frame.symbol} | 周期：{frame.timeframe} | 档位：{cfg.decision_stance} | "
        f"已收盘K线数：{len(frame.bars)}（下表展示最近 {min(len(frame.bars), cfg.max_bars)} 根，K1最新）\n"
        f"方向约束：{mode_note}{prefilter_line}\n\n"
        f"{features_md}\n\n"
        f"## 紧凑K线表（旧→新，K1为最新收盘棒）\n"
        f"{bars_table}\n\n"
        f"{kronos_block}"
        f"请立即输出单个裸 JSON 对象。"
    )
    return [
        {"role": "system", "content": FAST_SCAN_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("empty_reply")
    m = _FENCE_JSON_RE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no_json_object_found")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("json_root_not_object")
    return parsed


def _parse_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def normalize_fast_scan_payload(
    payload: dict[str, Any],
    *,
    frame: KlineFrame,
    config: FastScanConfig,
    usage: AIUsage | None = None,
) -> FastScanResult:
    """Normalize and validate raw single-stage JSON output into a ``FastScanResult``."""
    last_ts = int(frame.bars[0].ts_open) if frame.bars else 0
    cycle = str(payload.get("cycle_position") or "unknown").strip().lower()
    if cycle not in CYCLE_POSITION_ZH:
        cycle = "unknown"

    direction = str(payload.get("direction") or "neutral").strip().lower()
    if direction not in ("bullish", "bearish", "neutral"):
        direction = "neutral"

    raw_action = str(payload.get("action") or "skip").strip().lower()
    action: FastAction = (
        raw_action if raw_action in ("deep_dive", "watch", "skip") else "skip"  # type: ignore[assignment]
    )

    try:
        score = max(0, min(100, round(float(payload.get("score", 0)))))
    except (TypeError, ValueError):
        score = 0

    setup_type = str(payload.get("setup_type") or "none").strip() or "none"
    raw_order_dir = payload.get("order_direction")
    order_direction: str | None = None
    if isinstance(raw_order_dir, str):
        od = raw_order_dir.strip()
        if od in ("做多", "long", "buy"):
            order_direction = "做多"
        elif od in ("做空", "short", "sell"):
            order_direction = "做空"

    entry_hint = _parse_opt_float(payload.get("entry_hint"))
    stop_hint = _parse_opt_float(payload.get("stop_hint"))
    tp1_hint = _parse_opt_float(payload.get("tp1_hint"))

    # Enforce hard safety invariants
    if cycle in ("extreme_tr", "unknown"):
        action = "skip"
        score = min(score, 35)

    if config.long_only and order_direction == "做空":
        action = "skip"
        score = min(score, 30)
        order_direction = None
        entry_hint = stop_hint = tp1_hint = None

    if (
        config.long_only
        and direction == "bearish"
        and order_direction != "做多"
        and action == "deep_dive"
    ):
        action = "watch" if score >= 45 else "skip"
        score = min(score, 55)

    # Validate hint price ordering when all three are present
    if entry_hint is not None and stop_hint is not None and tp1_hint is not None:
        bad_long = order_direction == "做多" and not (stop_hint < entry_hint < tp1_hint)
        bad_short = order_direction == "做空" and not (tp1_hint < entry_hint < stop_hint)
        if bad_long or bad_short:
            entry_hint = stop_hint = tp1_hint = None

    if action == "skip":
        order_direction = None
        entry_hint = stop_hint = tp1_hint = None

    if action == "deep_dive" and score < config.min_deep_score:
        action = "watch"

    raw_signals = payload.get("key_signals")
    key_signals: tuple[str, ...] = (
        tuple(str(s).strip() for s in raw_signals if str(s).strip())[:4]
        if isinstance(raw_signals, list)
        else ()
    )
    summary = str(payload.get("summary") or "").strip()

    rate = resolve_pricing_rate(config.pricing_preset)
    cost = rate.cost_cny(usage)
    return FastScanResult(
        symbol=frame.symbol,
        timeframe=frame.timeframe,
        last_bar_ts_ms=last_ts,
        cycle_position=cycle,
        direction=direction,
        action=action,
        score=score,
        setup_type=setup_type,
        order_direction=order_direction,
        entry_hint=entry_hint,
        stop_hint=stop_hint,
        tp1_hint=tp1_hint,
        summary=summary,
        key_signals=key_signals,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        cached_prompt_tokens=usage.cached_prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        cost_cny=cost,
        from_cache=False,
        error="",
    )


class SingleStageScanner:
    """Single-request fast PA scanner supporting both single-symbol and batch runs."""

    def __init__(
        self,
        client: ChatClientProtocol,
        config: FastScanConfig | None = None,
    ) -> None:
        self._client = client
        self._config = config or FastScanConfig()

    @property
    def config(self) -> FastScanConfig:
        return self._config

    def scan_one(
        self,
        frame: KlineFrame,
        *,
        prefilter: PrefilterResult | None = None,
        cancel_token: CancelToken | None = None,
        kronos_summary_text: str | None = None,
    ) -> FastScanResult:
        """Run one single-stage fast scan API call for *frame*."""
        last_ts = int(frame.bars[0].ts_open) if frame.bars else 0
        messages = build_fast_scan_messages(
            frame,
            config=self._config,
            prefilter=prefilter,
            kronos_summary_text=kronos_summary_text,
        )
        try:
            reply = self._client.chat(
                messages,
                thinking=self._config.thinking,
                reasoning_effort=self._config.reasoning_effort,
                cancel_token=cancel_token,
                timeout_s=self._config.timeout_s,
            )
            payload = _extract_json_dict(reply.content)
            return normalize_fast_scan_payload(
                payload,
                frame=frame,
                config=self._config,
                usage=reply.usage,
            )
        except Exception as exc:
            return FastScanResult(
                symbol=frame.symbol,
                timeframe=frame.timeframe,
                last_bar_ts_ms=last_ts,
                cycle_position="unknown",
                direction="neutral",
                action="skip",
                score=0,
                error=f"{type(exc).__name__}: {exc}",
            )
