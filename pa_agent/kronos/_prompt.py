"""Compact Chinese soft-reference prompt formatter and PA-vs-Kronos alignment helper."""
from __future__ import annotations

from pa_agent.kronos._types import (
    KronosAlignment,
    KronosBias,
    KronosForecastResult,
)

_BIAS_ZH: dict[KronosBias, str] = {
    "bullish": "偏多",
    "bearish": "偏空",
    "neutral": "中性",
}


def _fmt_price(value: float) -> str:
    abs_v = abs(value)
    if abs_v >= 1000:
        return f"{value:.2f}"
    if abs_v >= 1:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")


def format_kronos_prompt_summary(result: KronosForecastResult) -> str:
    """Format a compact (~100-token) Chinese Kronos quantitative soft-reference block."""
    s = result.summary
    term_q = result.quantiles[-1] if result.quantiles else None
    p10_price = _fmt_price(term_q.p10) if term_q is not None else "-"
    p90_price = _fmt_price(term_q.p90) if term_q is not None else "-"
    hi_p90 = _fmt_price(s.predicted_high_p90)
    lo_p10 = _fmt_price(s.predicted_low_p10)

    return (
        f"[Kronos 量化统计参考 ({result.model_size} · 未来{result.pred_len}根 · {result.sample_count}路径)]\n"
        f"- 统计倾向: {_BIAS_ZH[s.bias]} (期末看涨概率 {s.bullish_probability_pct:.1f}%, "
        f"预期中位收益 {s.expected_return_pct:+.2f}%, 均值 {s.mean_return_pct:+.2f}%)\n"
        f"- 期末 P10-P90: {p10_price}-{p90_price} ({s.p10_return_pct:+.2f}% 至 {s.p90_return_pct:+.2f}%), "
        f"路径高/低区间 {hi_p90}/{lo_p10}, 离散度 {s.dispersion_pct:.2f}%\n"
        f"- 下根 T+1 分布: 看涨 {s.next_bar_bullish_pct:.0f}% / 看跌 {s.next_bar_bearish_pct:.0f}% / 持平 {s.next_bar_neutral_pct:.0f}%\n"
        "软参考约束: 仅供校准胜率、止盈目标、风险评估与观察要点, 严禁推翻 Stage 1 (Market Diagnosis) 结论、"
        "跳过信号K/入场条件或违反 Stage Adjudicator / Retry Cheat 规则。"
    )


def compute_kronos_alignment(
    pa_order_direction: str | None,
    kronos_bias: KronosBias,
) -> KronosAlignment:
    """Deterministically compare actionable PA direction against Kronos statistical bias."""
    raw = (pa_order_direction or "").strip()
    if raw in ("做多", "long", "bullish"):
        pa_dir: KronosBias = "bullish"
    elif raw in ("做空", "short", "bearish"):
        pa_dir = "bearish"
    else:
        pa_dir = "neutral"

    if pa_dir in ("bullish", "bearish") and kronos_bias == pa_dir:
        return KronosAlignment(
            status="aligned",
            label="PA 与 Kronos 共振",
            pa_direction=pa_dir,
            kronos_bias=kronos_bias,
            detail=f"PA 方向 ({_BIAS_ZH[pa_dir]}) 与 Kronos 统计倾向 ({_BIAS_ZH[kronos_bias]}) 一致。",
        )
    if pa_dir in ("bullish", "bearish") and kronos_bias in ("bullish", "bearish"):
        return KronosAlignment(
            status="divergent",
            label="PA 与 Kronos 分歧",
            pa_direction=pa_dir,
            kronos_bias=kronos_bias,
            detail=f"PA 方向 ({_BIAS_ZH[pa_dir]}) 与 Kronos 统计倾向 ({_BIAS_ZH[kronos_bias]}) 相反, 请以 PA 结构纪律为主并控制风险。",
        )
    return KronosAlignment(
        status="neutral",
        label="中性 / 观望",
        pa_direction=pa_dir,
        kronos_bias=kronos_bias,
        detail=f"PA 方向 ({_BIAS_ZH[pa_dir]}) 或 Kronos 倾向 ({_BIAS_ZH[kronos_bias]}) 呈中性观望。",
    )
