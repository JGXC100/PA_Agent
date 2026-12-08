"""Single canonical source of truth for enums, model-output aliases, and trace tokens.

Consolidates all Stage 1 and Stage 2 canonical enums, alias maps, and trace
semantic token sets for Stage Adjudicator.
"""
from __future__ import annotations

from collections.abc import Mapping

# ── Shared scalar constants ───────────────────────────────────────────────────

BAR_BY_BAR_TARGET_COUNT = 5
DECISION_REASONING_MAX_LEN = 280

STAGE1_MANDATORY_GATE_NODES: tuple[str, ...] = (
    "1.1",
    "1.2",
    "1.3",
    "2.1",
    "2.2",
    "2.3",
    "2.4",
    "2.5",
)

# ── Canonical enum sets ───────────────────────────────────────────────────────

CYCLE_POSITIONS: frozenset[str] = frozenset(
    {
        "spike",
        "micro_channel",
        "tight_channel",
        "normal_channel",
        "broad_channel",
        "trending_tr",
        "trading_range",
        "extreme_tr",
        "unknown",
    }
)

RANGE_CYCLES: frozenset[str] = frozenset(
    {"trading_range", "extreme_tr", "trending_tr", "broad_channel"}
)

DIRECTIONS: frozenset[str] = frozenset({"bullish", "bearish", "neutral"})

BAR_TYPES: frozenset[str] = frozenset(
    {
        "trend_bull",
        "trend_bear",
        "doji",
        "inside",
        "outside_bull",
        "outside_bear",
        "flat",
        "other",
    }
)

OPPOSITE_BAR_TYPES: dict[str, str] = {
    "trend_bull": "trend_bear",
    "trend_bear": "trend_bull",
    "outside_bull": "outside_bear",
    "outside_bear": "outside_bull",
}

BAR_ROLES: frozenset[str] = frozenset(
    {
        "structure",
        "signal",
        "entry",
        "confirmation",
        "noise",
        "trap",
        "climax",
        "test",
    }
)

CONTEXT_EFFECTS: frozenset[str] = frozenset(
    {
        "strengthens_bull",
        "weakens_bull",
        "strengthens_bear",
        "weakens_bear",
        "neutral",
        "transition",
        "weakened_bull",
        "weakened_bear",
    }
)

TRAPPED_SIDES: frozenset[str] = frozenset({"bulls", "bears", "both", "none", "unknown"})

SIGNAL_BAR_QUALITIES: frozenset[str] = frozenset({"strong", "medium", "weak", "invalid"})
ENTRY_BAR_FRESHNESSES: frozenset[str] = frozenset({"fresh", "pending", "stale", "invalid"})
ENTRY_BAR_STRENGTHS: frozenset[str] = frozenset({"strong", "weak", "not_triggered"})

TRADE_ORDER_TYPES: frozenset[str] = frozenset({"限价单", "突破单", "市价单"})
ALL_ORDER_TYPES: frozenset[str] = frozenset({"限价单", "突破单", "市价单", "不下单"})
ORDER_DIRECTIONS: frozenset[str] = frozenset({"做多", "做空"})
ALWAYS_IN_VALUES: frozenset[str] = frozenset({"long", "short", "neutral"})

TERMINAL_OUTCOMES: frozenset[str] = frozenset({"wait", "reject", "trade", "proceed"})
GATE_RESULTS: frozenset[str] = frozenset({"proceed", "wait", "unknown"})
TRACE_ANSWERS: frozenset[str] = frozenset({"是", "否", "中性", "等待", "不适用"})

VALID_FEATURES_USED: frozenset[str] = frozenset(
    {
        "stage1_diagnosis",
        "kline_features",
        "analysis_history",
        "experience_library",
        "stage2_decision",
        "previous_prediction_summary",
    }
)

# ── Reconciled model-output alias maps ────────────────────────────────────────

# Reconciled union of Stage 1 and Stage 2 signal_bar.quality aliases
SIGNAL_BAR_QUALITY_ALIASES: dict[str, str] = {
    "strong": "strong",
    "medium": "medium",
    "weak": "weak",
    "invalid": "invalid",
    "low": "weak",
    "high": "strong",
    "moderate": "medium",
    "poor": "weak",
    "good": "strong",
    "bad": "invalid",
    "valid": "medium",
    "弱": "weak",
    "中": "medium",
    "强": "strong",
    "无效": "invalid",
    "有效": "medium",
}

CYCLE_BRANCH_ALIASES: dict[str, str] = {
    "trading_range": "trading_range",
    "tr": "trading_range",
    "交易区间": "trading_range",
    "普通交易区间": "trading_range",
    "trending_tr": "trending_tr",
    "趋势型交易区间": "trending_tr",
    "extreme_tr": "extreme_tr",
    "极端交易区间": "extreme_tr",
    "spike": "spike",
    "尖峰": "spike",
    "micro_channel": "micro_channel",
    "微型通道": "micro_channel",
    "tight_channel": "tight_channel",
    "窄通道": "tight_channel",
    "normal_channel": "normal_channel",
    "正常通道": "normal_channel",
    "broad_channel": "broad_channel",
    "宽通道": "broad_channel",
    "unknown": "unknown",
}

DIRECTION_BRANCH_ALIASES: dict[str, str] = {
    "bull": "bullish",
    "bullish": "bullish",
    "bear": "bearish",
    "bearish": "bearish",
    "neutral": "neutral",
    "多头": "bullish",
    "空头": "bearish",
    "中性": "neutral",
    "上涨": "bullish",
    "下跌": "bearish",
    "震荡": "neutral",
}

BAR_DIRECTION_ALIASES: dict[str, str] = {
    "up": "bullish",
    "long": "bullish",
    "bull": "bullish",
    "down": "bearish",
    "short": "bearish",
    "bear": "bearish",
    "sideways": "neutral",
    "flat": "neutral",
    "mixed": "neutral",
    "neutral_to_bullish": "bullish",
    "neutral_to_bearish": "bearish",
    "阴线": "bearish",
    "阳线": "bullish",
    "中性": "neutral",
    "阴": "bearish",
    "阳": "bullish",
    "看跌": "bearish",
    "看涨": "bullish",
}

STRATEGY_FILE_ALIASES: dict[str, str] = {
    "交易区间分析识别.txt": "震荡区间分析识别.txt",
    "交易区间交易策略.txt": "震荡区间交易策略.txt",
    "宽通道分析识别.txt": "文件13-窄通道与宽通道策略.txt",
    "宽通道交易策略.txt": "文件13-窄通道与宽通道策略.txt",
    "下跌通道策略.txt": "下跌通道交易策略.txt",
    "下跌通道策略": "下跌通道交易策略.txt",
}

BAR_ROLE_ALIASES: dict[str, str] = {
    "reversal_attempt": "signal",
    "reversal": "signal",
    "continue": "confirmation",
    "continued": "confirmation",
    "continuation": "confirmation",
    "follow": "confirmation",
    "follow_through": "confirmation",
    "follow-through": "confirmation",
    "confirm": "confirmation",
    "confirmed": "confirmation",
    "breakout": "signal",
    "setup": "signal",
    "pullback": "test",
    "retest": "test",
    "breakout_test": "test",
    "breakout_pullback": "test",
    "breakout-test": "test",
    "breakout_pullback_test": "test",
    "support": "structure",
    "resistance": "structure",
    "failure": "trap",
    "failed": "trap",
    "exhaustion": "climax",
    "trend": "trend_bull",
    "趋势阳线": "trend_bull",
    "趋势阴线": "trend_bear",
    "延续": "confirmation",
    "跟随": "confirmation",
    "确认": "confirmation",
    "结构": "structure",
    "信号": "signal",
    "入场": "entry",
    "噪音": "noise",
    "噪声": "noise",
    "陷阱": "trap",
    "高潮": "climax",
    "测试": "test",
    "transition": "structure",
    "transitional": "structure",
    "过渡": "structure",
}

TRANSITION_RISK_ALIASES: dict[str, str] = {
    "moderate": "medium",
    "moderately_high": "high",
    "moderately_low": "low",
    "moderate_high": "high",
    "moderate_low": "low",
    "mid": "medium",
}

CONTEXT_EFFECT_ALIASES: dict[str, str] = {
    "strengthen_bull": "strengthens_bull",
    "strengthen_bear": "strengthens_bear",
    "strengthens_bull": "strengthens_bull",
    "strengthens_bear": "strengthens_bear",
    "strengthens_bulls": "strengthens_bull",
    "strengthens_bears": "strengthens_bear",
    "strengthens_bash": "strengthens_bear",
    "strengthen_bash": "strengthens_bear",
    "weakens_bull": "weakens_bull",
    "weakens_bear": "weakens_bear",
    "weaken_bull": "weakens_bull",
    "weaken_bear": "weakens_bear",
    "weakened_bull": "weakened_bull",
    "weakened_bear": "weakened_bear",
    "weakens_bulls": "weakens_bull",
    "weakens_bears": "weakens_bear",
    "neutral": "neutral",
    "transition": "transition",
}

BAR_TYPE_ALIASES: dict[str, str] = {
    "ine": "inside",
    "ins": "inside",
    "insid": "inside",
    "doj": "doji",
    "trendbull": "trend_bull",
    "trendbear": "trend_bear",
    "outsidebull": "outside_bull",
    "outsidebear": "outside_bear",
}

PATTERN_MISPLACED_AS_CYCLE: dict[str, tuple[str, str]] = {
    "ascending_triangle": ("ascending_triangle", "trading_range"),
    "descending_triangle": ("descending_triangle", "trading_range"),
    "symmetrical_triangle": ("symmetrical_triangle", "trading_range"),
    "expanding_triangle": ("expanding_triangle", "trading_range"),
    "wedge": ("wedge", "broad_channel"),
    "double_top": ("double_top_bottom", "trading_range"),
    "double_bottom": ("double_top_bottom", "trading_range"),
    "double_top_bottom": ("double_top_bottom", "trading_range"),
    "mtr": ("mtr", "broad_channel"),
    "final_flag": ("final_flag", "broad_channel"),
    "breakout_failure": ("breakout_failure", "trading_range"),
    "failed_breakout": ("breakout_failure", "trading_range"),
    "breakout_test": ("breakout_test", "trading_range"),
    "barbwire": ("barbwire", "trading_range"),
}

ORDER_DIRECTION_ALIASES: dict[str, str] = {
    "bearish": "做空",
    "bullish": "做多",
    "short": "做空",
    "long": "做多",
    "sell": "做空",
    "buy": "做多",
    "空头": "做空",
    "多头": "做多",
    "做空": "做空",
    "做多": "做多",
}

ORDER_TYPE_ALIASES: dict[str, str] = {
    "no_order": "不下单",
    "notrade": "不下单",
    "no_trade": "不下单",
    "hold": "不下单",
    "skip": "不下单",
    "none": "不下单",
    "wait": "不下单",
    "limit": "限价单",
    "limit_order": "限价单",
    "breakout": "突破单",
    "breakout_order": "突破单",
    "market": "市价单",
    "market_order": "市价单",
}

ENTRY_BAR_STRENGTH_ALIASES: dict[str, str] = {
    "pending": "not_triggered",
    "waiting": "not_triggered",
    "triggered": "strong",
    "not_triggered": "not_triggered",
    "strong": "strong",
    "weak": "weak",
}

ENTRY_BAR_FRESHNESS_ALIASES: dict[str, str] = {
    "expired": "stale",
    "old": "stale",
    "aged": "stale",
    "too_old": "stale",
    "active": "fresh",
    "ready": "fresh",
    "new": "fresh",
    "waiting": "pending",
    "trigger": "pending",
    "k0_trigger": "pending",
    "limit_order_pending": "pending",
    "limit_pending": "pending",
    "order_pending": "pending",
    "awaiting_fill": "pending",
    "awaiting_trigger": "pending",
}

TERMINAL_OUTCOME_ALIASES: dict[str, str] = {
    "action": "trade",
    "execute": "trade",
    "execution": "trade",
    "place_order": "trade",
    "breakout_entry": "trade",
    "breakout": "trade",
    "limit_entry": "trade",
    "market_entry": "trade",
    "entry": "trade",
    "trade_entry": "trade",
    "no_trade": "wait",
    "no_order": "wait",
    "wait": "wait",
    "reject": "reject",
    "trade": "trade",
    "proceed": "proceed",
}

# ── Trace answer & node-specific alias maps ───────────────────────────────────

GATE_END_NODE_IDS: frozenset[str] = frozenset({"gate_end", "gate_summary", "summary"})
GATE_12_GENERIC_BRANCHES: frozenset[str] = frozenset(
    {"yes", "no", "y", "n", "是", "否", "true", "false", ""}
)

GATE_RESULT_ANSWER_ALIASES: dict[str, str] = {
    "proceed": "是",
    "wait": "等待",
    "unknown": "中性",
}

NODE_ANSWER_BY_ID: dict[str, dict[str, tuple[str, str]]] = {
    "2.3": {
        "多头": ("是", "bullish"),
        "空头": ("是", "bearish"),
        "做多": ("是", "bullish"),
        "做空": ("是", "bearish"),
        "bullish": ("是", "bullish"),
        "bearish": ("是", "bearish"),
        "bull": ("是", "bullish"),
        "bear": ("是", "bearish"),
        "中性": ("中性", "neutral"),
        "neutral": ("中性", "neutral"),
    },
    "4.2": {
        "上涨": ("是", "bullish"),
        "下跌": ("是", "bearish"),
        "上涨通道": ("是", "bullish"),
        "下跌通道": ("是", "bearish"),
        "多头": ("是", "bullish"),
        "空头": ("是", "bearish"),
        "bullish": ("是", "bullish"),
        "bearish": ("是", "bearish"),
    },
    "6.2": {
        "普通交易区间": ("是", "trading_range"),
        "普通区间": ("是", "trading_range"),
        "普通": ("是", "trading_range"),
        "趋势型交易区间": ("是", "trending_tr"),
        "趋势型区间": ("是", "trending_tr"),
        "趋势型": ("是", "trending_tr"),
        "trading_range": ("是", "trading_range"),
        "trending_tr": ("是", "trending_tr"),
    },
    "6.3": {
        "下边界": ("是", "lower"),
        "上边界": ("是", "upper"),
        "在下边界": ("是", "lower"),
        "在上边界": ("是", "upper"),
        "区间下边界": ("是", "lower"),
        "区间上边界": ("是", "upper"),
        "下边界附近": ("是", "lower"),
        "上边界附近": ("是", "upper"),
        "中间": ("否", "middle"),
        "中间1/3": ("否", "middle"),
        "在中间": ("否", "middle"),
        "中间区域": ("否", "middle"),
        "不在边界": ("否", "middle"),
        "lower": ("是", "lower"),
        "upper": ("是", "upper"),
        "middle": ("否", "middle"),
    },
    "8.2": {
        "楔形回撤": ("是", "pullback"),
        "楔形反转": ("是", "reversal"),
        "回撤": ("是", "pullback"),
        "反转": ("是", "reversal"),
        "pullback": ("是", "pullback"),
        "reversal": ("是", "reversal"),
    },
    "3.5": {
        "路径A": ("是", "path_a"),
        "路径B": ("是", "path_b"),
        "路径C": ("是", "path_c"),
        "A": ("是", "path_a"),
        "B": ("是", "path_b"),
        "C": ("是", "path_c"),
    },
    "2.2": {
        "冲突": ("是", "conflict"),
        "背景冲突": ("是", "conflict"),
        "方向冲突": ("是", "conflict"),
        "新旧冲突": ("是", "conflict"),
        "conflict": ("是", "conflict"),
        "同向": ("是", "aligned"),
        "共振": ("是", "aligned"),
        "方向一致": ("是", "aligned"),
        "aligned": ("是", "aligned"),
        "中性背景": ("中性", "neutral_background"),
        "背景中性": ("中性", "neutral_background"),
        "neutral_background": ("中性", "neutral_background"),
        "mixed": ("中性", "mixed"),
    },
}

GENERIC_TRACE_ANSWER_ALIASES: dict[str, str] = {
    "通过": "是",
    "未通过": "否",
    "不通过": "否",
    "违反": "否",
    "触犯": "否",
    "无交易计划，不存在触犯": "否",
    "未触犯": "否",
    "不存在触犯": "否",
    "pass": "是",
    "fail": "否",
    "yes": "是",
    "no": "否",
    "not_applicable": "不适用",
    "n/a": "不适用",
    "na": "不适用",
    "部分": "中性",
    "部分一致": "中性",
    "部分通过": "中性",
    "部分符合": "中性",
    "部分是": "中性",
    "部分否": "否",
    "是部分": "中性",
    "待确认": "等待",
    "待定": "等待",
    "需确认": "等待",
    "尚未确认": "等待",
    "未确认": "等待",
    "不确定": "中性",
    "中立": "中性",
}

# ── Reconciled token sets ─────────────────────────────────────────────────────

# Canonical proceed-rationale tokens shared between Stage 1 normalization and trace rules
PROCEED_FINAL_TOKENS: tuple[str, ...] = (
    "进入阶段二",
    "可进入阶段二",
    "闸门通过",
    "继续阶段二",
    "进入策略",
    "可继续分析",
    "proceed",
)

SECTION_14_DENIAL_PHRASES: tuple[str, ...] = (
    "未触犯",
    "未违反",
    "无触犯",
    "无违规",
    "通过扫描",
    "扫描通过",
    "无禁止",
    "未触发",
)

EXPLICIT_S9_TRADABLE_TOKENS: tuple[str, ...] = (
    "弱",
    "瑕疵",
    "激进",
    "仍可",
    "例外",
    "次优",
    "等待信号",
    "无信号",
    "挂单",
    "计划型",
    "接受",
    "限价",
    "结构位",
    "边界",
    "宽通道",
    "回撤",
    "反弹",
    "tr_boundary",
)

BOILERPLATE_TRACE_REASONS: frozenset[str] = frozenset(
    {
        "结构清晰",
        "继续",
        "通过",
        "符合",
        "是",
        "否",
        "—",
        "-",
    }
)


# ── Pure canonical lookup helpers ─────────────────────────────────────────────


def strip_enum_suffix(raw: str) -> str:
    """Drop trailing annotations models append to closed enums (e.g. ``invalid（…）``)."""
    text = raw.strip()
    for sep in ("（", "(", "【", "[", "—", "–", " - ", "：", ":"):
        if sep in text:
            head = text.split(sep, 1)[0].strip()
            if head:
                return head
    return text


def normalize_closed_enum(
    raw: object,
    allowed: frozenset[str],
    *,
    aliases: Mapping[str, str] | None = None,
    allow_reverse_prefix: bool = False,
) -> str | None:
    """Map messy model enum text to a canonical schema token, or None if unrecognized."""
    if not isinstance(raw, str):
        return None
    text = strip_enum_suffix(raw)
    key = text.strip().lower().replace(" ", "_")
    if not key:
        return None
    if aliases:
        key = aliases.get(key, key)
    if key in allowed:
        return key
    for token in sorted(allowed, key=len, reverse=True):
        if key.startswith(token) or (allow_reverse_prefix and token.startswith(key)):
            return token
    return None


def normalize_cycle_branch(raw: object) -> str | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if not key:
        return None
    return CYCLE_BRANCH_ALIASES.get(key, key.replace(" ", "_"))


def normalize_direction_branch(raw: object) -> str | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if not key:
        return None
    return DIRECTION_BRANCH_ALIASES.get(key, key)


def normalize_signal_bar_quality(raw: object) -> str | None:
    return normalize_closed_enum(
        raw,
        SIGNAL_BAR_QUALITIES,
        aliases=SIGNAL_BAR_QUALITY_ALIASES,
    )


def normalize_bar_type(raw: object) -> str | None:
    return normalize_closed_enum(
        raw,
        BAR_TYPES,
        aliases=BAR_TYPE_ALIASES,
        allow_reverse_prefix=True,
    )


def normalize_bar_role(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    mapped = BAR_ROLE_ALIASES.get(key)
    if mapped:
        return mapped
    if key in BAR_ROLES:
        return key
    if "breakout" in key and ("test" in key or "pullback" in key):
        return "test"
    if key.startswith("trend_"):
        return "structure"
    return None


def normalize_context_effect(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    mapped = CONTEXT_EFFECT_ALIASES.get(key)
    if mapped:
        return mapped
    if key in CONTEXT_EFFECTS:
        return key
    if key.startswith("strengthen"):
        if "bear" in key or "bash" in key:
            return "strengthens_bear"
        if "bull" in key:
            return "strengthens_bull"
    if key.startswith("weaken"):
        if "bear" in key:
            return "weakens_bear"
        if "bull" in key:
            return "weakens_bull"
    return None


def normalize_order_direction(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in ORDER_DIRECTIONS:
        return text
    return ORDER_DIRECTION_ALIASES.get(text.lower())


def normalize_order_type(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in ALL_ORDER_TYPES:
        return text
    key = text.lower().replace(" ", "_").replace("-", "_")
    return ORDER_TYPE_ALIASES.get(key) or ORDER_TYPE_ALIASES.get(text.lower())
