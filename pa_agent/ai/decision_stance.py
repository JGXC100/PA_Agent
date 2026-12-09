"""Trading decision stance profiles for Stage 2 prompt injection."""
from __future__ import annotations

from typing import Literal

DecisionStance = Literal["conservative", "balanced", "aggressive", "extreme_aggressive"]

STANCE_LABELS_ZH: dict[str, str] = {
    "conservative": "保守",
    "balanced": "均衡",
    "aggressive": "激进",
    "extreme_aggressive": "极度激进",
}

_STANCE_ALIASES: dict[str, DecisionStance] = {
    "conservative": "conservative",
    "保守": "conservative",
    "balanced": "balanced",
    "均衡": "balanced",
    "aggressive": "aggressive",
    "激进": "aggressive",
    "extreme_aggressive": "extreme_aggressive",
    "extreme": "extreme_aggressive",
    "极度激进": "extreme_aggressive",
}


def normalize_stance(value: str | None) -> DecisionStance:
    """Coerce settings/UI value to a known stance id."""
    if not value:
        return "conservative"
    key = str(value).strip().lower()
    if key in _STANCE_ALIASES:
        return _STANCE_ALIASES[key]
    raw = str(value).strip()
    if raw in _STANCE_ALIASES:
        return _STANCE_ALIASES[raw]
    return "conservative"


def stance_label_zh(stance: str | None) -> str:
    """Return Chinese label for UI."""
    return STANCE_LABELS_ZH.get(normalize_stance(stance), "保守")


def build_decision_stance_guidance(stance: str | None) -> str:
    """Return Stage-2-only guidance block for the current trading stance."""
    normalized = normalize_stance(stance)
    label = stance_label_zh(normalized)

    common_rules = (
        "通用底线：严守 §9–§11/§14、TP1 算 §10.3（RR≥1.0 且正期望）、"
        "decision 与 trace/terminal 同步、触犯 §14 必 `不下单`、`neutral` 时 §9.0P 仅顺 §2.4 或 wait、"
        "前序未失效方案默认延续 wait（详见下方规则）。\n"
    )

    if normalized == "conservative":
        profile = (
            "【保守】= 当前系统默认裁定标准：典型清晰一类信号优先，模糊/中部/弱棒默认观望；"
            "通道/区间靠边界时仍先评 §9.0P；§10.3 边际倾向判「否」；§14 从严；"
            "`trade_confidence` 40–59 或有明显歧义时优先 `不下单`。\n"
        )
    elif normalized == "balanced":
        profile = (
            "【均衡】= **背景与周期 > 独立信号棒**，比保守更愿执行："
            "宽/常规通道、交易区间、趋势型区间默认走 §9.0P（无强信号棒亦须评边界限价三价，禁只写 watch_points）；"
            "允许「次优但可执行」二类 setup 或弱棒配合边界/L1/H1（须写瑕疵）；"
            "§10.3 正期望且结构清晰可判「是」；§14 仅明确触犯才不下单；"
            "`trade_confidence` 35–49 逻辑完整可下单。\n"
        )
    elif normalized == "aggressive":
        profile = (
            "【激进】= 比均衡更积极：结构方向一致可接更早/不完美触发（写瑕疵与失效位）；"
            "§10.3 略边际但方向周期一致可判「是」；§14 仅硬禁令触发；"
            "`trade_confidence` 30–44 逻辑完整即可下单。\n"
        )
    else:
        profile = (
            "【极度激进】= 强制产出交易；在 **§10.3 可通过且未触犯 §14** 时必须给出具体下单三价，"
            "禁止因犹豫而输出「不下单」；neutral 时结合近 3–5K 择更优向；突破不可行优先评限价；"
            "胜率合理估 45–55%，但 §10.3 不过或 §14=是 仍必改判 `不下单`（价格全 null）；"
            "`trade_confidence` 可低至 25–40。\n"
        )

    return (
        f"## 交易倾向（当前：{label} / {normalized}）\n\n"
        f"{common_rules}{profile}"
        "请在 reasoning 与 trade_confidence_reasoning 体现本档位影响。"
    )
