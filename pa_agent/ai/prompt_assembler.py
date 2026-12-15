"""Prompt assembler for Stage 1 (diagnosis) and Stage 2 (decision)."""
from __future__ import annotations

import functools
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from pa_agent.ai.decision_stance import build_decision_stance_guidance, normalize_stance
from pa_agent.ai.incremental_shift import shift_kline_refs
from pa_agent.ai.pattern_routing import (
    STAGE1_DETECTED_PATTERNS_GUIDE,
    STAGE1_PATTERN_BRIEFS_BLOCK,
)
from pa_agent.ai.kline_features import bar_candle_direction_label, compute_kline_geometry_features
from pa_agent.ai.market_features import (
    compute_simple_market_features,
    inject_market_features_section,
    render_simple_market_features,
)
from pa_agent.data.base import KlineFrame
from pa_agent.data.datetime_ts import format_epoch_for_display
from pa_agent.records.schema import AnalysisRecord

logger = logging.getLogger(__name__)

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _format_legacy_model_json_for_context(raw_text: str) -> str | None:
    """Extract and pretty-print a legacy JSON object from raw model text for prompts."""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if not text:
        return None
    match = _FENCE_JSON_RE.search(text)
    if match:
        text = match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    candidate = text[start : end + 1].strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return candidate
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False, indent=2)
    return candidate

_KLINE_INDICATOR_NOTE = (
    "说明：指标按当前窗口预热重算（指标非全历史延续），勿逐点对比外盘图表；"
    "成交量仅用于同表内横向相对比较。"
)

# ── Language (both stages, thinking + final output) ───────────────────────────

_LANGUAGE_ZH_RULE = """
## 语言要求（两阶段均须遵守）
- 思考过程与面向用户的 JSON 文本**全程使用简体中文**，通俗易懂，禁止堆砌英文缩写（首次用英文缩写须附中文解释）；仅 JSON 键名、规定枚举与 `K1`/`K40-K1` 序号用英文。
""".strip()

_PA_TERMINOLOGY_ZH = """
## PA 常用中文术语
信号棒(SB)/入场棒(EB)/确认棒(FT)/外包棒(OB)/内包棒(IB)/十字星/趋势棒(TB)/铁丝网/磁力位/被套；H1·H2(首次·二次顺多回调)/L1·L2(首次·二次顺空反弹)/MTR(主要趋势反转)/AIL·AIS(持续看多·看空)/20GB(≥20K未触均线)/MM(等距测量目标)/SPS(尖峰回撤信号)/SCS(已废止)。
""".strip()

_STAGE2_API_TASK_RULE = """
## 阶段二 API 任务模式（硬约束）
本次为阶段二独立 API 调用，仅在 assistant 正文 `content` 输出完整阶段二裸 JSON；禁输出对话总结、追问或 markdown 围栏。
""".strip()

_NO_TOOLS_RULE = """
## PA Agent 任务模式（硬约束）
**禁止调用任何工具**（含 exec/Python/读写文件/联网搜索）。所有 K 线、特征与阶段一结果均已在消息中给出，算术直接心算；唯一交付物为 `content` 裸 JSON。
""".strip()

_THINKING_CONTENT_OUTPUT_RULE = """
## 思考与正式输出分离（硬约束）
程序**只读取 assistant `content` 正文**做 JSON 校验，不读取思考区。思考结束后必须在 `content` 输出完整可解析裸 JSON（首字符 `{`、尾字符 `}`、无 ``` 围栏、无前后文字），严禁 `content` 为空或只写思考。
""".strip()

_STAGE1_TAIL_REMINDER = (
    "【最后一步·必做】立刻在 `content` 输出完整阶段一裸 JSON（首 `{` 尾 `}`，无 ``` 围栏、无前言、禁调工具），"
    "`bar_by_bar_summary` 恰好 5 条，末尾必填 `gate_trace` 与 `gate_result`。"
).strip()

_INCREMENTAL_OUTPUT_HARD_RULES = """
## 增量输出格式（硬约束，违反则程序自动重试）

本次是**程序自动分析**，不是人机聊天。assistant 正文 `content` **只能**是完整阶段一裸 JSON（以 `{` 开头、以 `}` 结尾）。

**禁止**在 `content` 里输出：
- Markdown 标题（`##`）、表格、项目符号摘要、emoji
- 「诊断已更新完毕」「如需进入阶段二」「随时告诉我」等对话用语
- 「诊断更新摘要」「主要更新字段」类 executive summary（变化说明应写在 JSON 的 `incremental_delta.summary`、`risk_warning`、`gate_trace` 等字段内）
- ` ```json ` 代码围栏或任何 markdown 围栏

**必须**：输出与全量阶段一相同 schema 的**完整** JSON（含 `incremental_delta`），不是差异补丁或文字版变更说明。
""".strip()

_MARKET_FEATURES_AUTHORITY_NOTE = (
    "⚠️ **程序结构辅助特征以本消息为准**：下方重算块覆盖上方旧摘要。\n\n"
)

_STAGE2_TAIL_REMINDER = (
    "【最后一步·必做】立刻在 `content` 输出完整阶段二裸 JSON（含 `decision`、`decision_trace`、`terminal` 顶层同级、`next_cycle_prediction`；无 ``` 围栏、禁调工具、思考尽量简洁）。\n"
    "自检：① §9.0=否 必先评 §9.0P；§9.0P=否 且无三价 → `terminal={node_id:\"9.0P\",outcome:\"wait\"}`（禁写 reject）；"
    "② 有三价但 §10.3 不通过 → `terminal={node_id:\"10.3\",outcome:\"reject\"}`；"
    "③ 有下单 → `outcome:\"trade\"`（仅 `wait|reject|trade|proceed`）；"
    "④ 挂单未触发 `freshness:\"pending\"`；⑤ `next_cycle_prediction` 含 8 周期 `probabilities`（和≈100）。"
).strip()

# ── Hardcoded output format reminders ─────────────────────────────────────────

_STAGE1_OUTPUT_REMINDER = """
在 `content` 正文输出完整阶段一裸 JSON（简体中文，首 `{` 尾 `}`，无 ``` 围栏；字符串内用「」勿用英文双引号）：
{
  "cycle_position": "spike|micro_channel|tight_channel|normal_channel|broad_channel|trending_tr|trading_range|extreme_tr|unknown",
  "alternative_cycle_position": null,
  "direction": "bullish|bearish|neutral",
  "diagnosis_confidence": 75,
  "spike_stage": null,
  "climax_risk": "none|warning|triggered",
  "market_phase": "stable|transitioning",
  "transition_risk": null,
  "detected_patterns": [],
  "key_signals": ["精炼要点(≤45字, 2-3条)"],
  "htf_context": "≤80字",
  "entry_setup": "≤60字",
  "support_levels": ["纯价格数字如80.57(下方近→远,≤3个,禁附说明)"],
  "resistance_levels": ["纯价格数字如97.47(上方近→远,≤3个,禁附说明)"],
  "strategy_files_needed": ["下跌通道分析识别.txt", "下跌通道交易策略.txt"],
  "risk_warning": "≤80字",
  "bar_analysis": {
    "always_in": "long|short|neutral",
    "last_closed_bar": "K1",
    "bar_type": "照抄程序K1类型",
    "signal_bar": {"bar": "K2或null", "quality": "strong|medium|weak|invalid", "reason": "≤40字"},
    "entry_setup_type": "H1|H2|L1|L2|MTR|wedge|tr_boundary|breakout_pullback|none",
    "follow_through": "yes|no|pending|failed"
  },
  "bar_by_bar_summary": [
    {"bar": "K5", "role": "structure|signal|entry|confirmation|noise|trap|climax|test", "bar_type": "照抄程序值", "context_effect": "strengthens_bull|weakens_bull|strengthens_bear|weakens_bear|neutral|transition", "follow_through": "yes|no|pending|failed", "trapped_side": "bulls|bears|both|none|unknown", "reason": "≤35字"}
  ],
  "gate_trace": [
    {"node_id": "1.2", "answer": "是", "branch": "normal_channel", "bar_range": "K40-K1", "reason": ""},
    {"node_id": "2.5", "answer": "否", "branch": "wait_pullback", "bar_range": "K8-K1", "reason": "简述原因；闸门通过，进入阶段二"}
  ],
  "gate_result": "proceed"
}

## 阶段一闸门与字段硬规则
- **gate_trace（5 条）**：`gate_result=proceed` 时依次输出 **1.2、1.3、2.1、2.2、2.5**（**§1.1/§2.3/§2.4 由程序判定，AI 不输出**）；禁输出 `0.3`、`14.1`、`gate_end` 或 §9–§11。
- **精简输出（省输出 token）**：`gate_trace` **无需输出 `question` 与 `section`**（程序按 `node_id` 自动补齐标准题干）；**中间节点 reason 可省略**（留 `""`），仅末条（通常 2.5）写简短结论（`proceed` 时含「闸门通过」或「进入阶段二」）。
- **answer 仅五选一**：`是 | 否 | 中性 | 等待 | 不适用`；方向/周期写进 `branch`（1.2 填周期名，2.1/2.2 填方向/关系）。
- **唯二可 wait 节点**：仅 `1.2` 无法识别（`unknown`）或 `1.3` 极端混乱（`extreme_tr`）可设 `gate_result=wait`；**§2.5=否/中性 仍必 `gate_result=proceed`**。
- **bar_range 规则**：格式 `K{较老}-K{较新}`（如 `K12-K1`，禁 `K1-K12`，**严禁 `K0`**）；reason 提及的 K 线须落在该条 `bar_range` 内。
- **逐K摘要硬规则**：`bar_by_bar_summary` 覆盖 **K5–K1** 恰好 5 条（不足全覆盖）；`bar_type` 严格照抄程序几何特征表「类型」列；`reversal_attempt`/`mtr`/`h2`/`l2` 仅写 `detected_patterns`，禁作 `role`；`context_effect` 带 s（`strengthens_bull`/`strengthens_bear`）。
- **node_overrides（默认不输出）**：仅当程序未捕捉到明确结构突变时提交 `[{"node_id":"2.3","answer":"是","branch":"bearish","override_reason":"具体K线与结构依据"}]`（§1.1 锁定不可覆；§2.3/§2.4 须具体 K 线证据）。
- **diagnosis_confidence**：0–100 整数（多尺度冲突硬封顶 `≤55`；`unknown` `≤30`）；`support_levels`/`resistance_levels` 仅填当前收盘下方/上方有效位（已打穿旧位必须剔除）。""".strip()

_STAGE2_OUTPUT_CONTRACT = """
在 `content` 正文输出完整阶段二裸 JSON（简体中文，首 `{` 尾 `}`，无 ``` 围栏；`order_type="不下单"` 时三价、`order_direction`、`entry_basis_*`、`estimated_win_rate` 及 `estimated_win_rate_reasoning` 全为 `null`）：
{
  "decision": {
    "order_direction": "做多|做空|null",
    "order_type": "限价单|突破单|市价单|不下单",
    "entry_price": null, "entry_basis_bar": null, "entry_basis_extreme": null, "entry_rule": null,
    "take_profit_price": null, "take_profit_price_2": null, "stop_loss_price": null,
    "reasoning": "≤200字结论与核心依据",
    "diagnosis_confidence": 75, "diagnosis_confidence_reasoning": "≤60字",
    "trade_confidence": 70, "trade_confidence_reasoning": "≤60字",
    "estimated_win_rate": null, "estimated_win_rate_reasoning": null,
    "key_factors": ["≤45字, 2-3条"],
    "watch_points": ["≤55字, 2-3条, 不与stage1 risk_warning矛盾"],
    "risk_assessment": "≤80字",
    "invalidation_condition": "具体K线与失效价位(≤60字)"
  },
  "diagnosis_summary": {"cycle_position": "", "direction": "", "key_signals": ["≤40字, 2-3条"]},
  "bar_analysis": {
    "always_in": "long|short|neutral", "last_closed_bar": "K1", "bar_type": "照抄阶段一",
    "signal_bar": {"bar": "K2或null", "quality": "strong|medium|weak|invalid", "pattern": "H1|H2|L1|L2|MTR|wedge|tr_boundary|breakout_pullback|none", "reason": "≤40字"},
    "entry_bar": {"strength": "strong|weak|not_triggered", "follow_through": false, "still_valid": true, "freshness": "fresh|pending|stale|invalid"},
    "second_entry": {"is_second_entry": false, "type": "H2|L2|MTR|wedge|tr_boundary|trendline|none"}
  },
  "decision_trace": [
    {"node_id": "4.1", "answer": "是", "bar_range": "K40-K1", "reason": ""},
    {"node_id": "9.0P", "answer": "否", "bar_range": "K12-K1", "reason": "简述限价评估结论"},
    {"node_id": "14", "answer": "否", "bar_range": "K10-K1", "reason": ""}
  ],
  "terminal": {"node_id": "9.0P", "outcome": "wait", "label": "≤30字"}
}

## 阶段二硬规则（按序执行，精简输出）
- **trace 精简与程序补齐**：按序输出适用节点（§3–§8 → **§9.0 → §9.0P（§9.0=否 必填）→ §9.4/§9.6/§9.7** → **§10.1–§10.3** → **§14**；**§9.1/§9.2/§9.3/§9.5 与 §11 由程序填充，AI 不输出**；跳过 §12–§13）。**无需输出 `question` 与 `section`**（程序自动补齐标准题干）；中间常规/跳过节点（`skipped:true, answer:"不适用", bar_range:"不适用"`）的 `reason` 留空 `""`，仅在 `9.0P`、`10.3`（必填三价与方程算式）及 `14` 触犯时写精炼依据。`answer` 仅 `是|否|中性|等待|不适用`；`bar_range` 禁 `K0`、须 `K{较老}-K{较新}`。
- **bar_type 与 direction 一致**：`bar_analysis.bar_type` 必须照抄阶段一；`diagnosis_summary.direction` 沿用阶段一（若阶段一为多/空而阶段二反转，须补 `node_id:"2.3"` + `branch`）。`reasoning` 与 `watch_points` 须呼应 `detected_patterns` 且不与 `risk_warning` 矛盾。
- **§9 逐K信号链与新鲜度硬规则**：计划型限价（§9.0P=是）允许 `signal_bar.bar=null, quality="invalid", pattern="none"`、`entry_bar.strength="not_triggered", freshness="pending"`，只看 `entry` 在 `K1.close` 正确侧（影线触及不失效，`K1` 触 `stop` 失效）；`市价单` 必须 `entry_bar.bar="K1", freshness="fresh", follow_through=true`（禁 `pending`）。
- **突破单 entry_price 硬规则**：`order_type="突破单"` 必填 `entry_basis_bar / entry_basis_extreme / entry_rule`（做多 `high + 1 tick`、`extreme="high"`；做空 `low − 1 tick`、`extreme="low"`；严禁收盘/中点价；突破不可行时先评结构位限价单）。
- **§10.3 交易者方程**：顺序定 `entry → TP1（唯一算 §10.3）→ TP2（必填）→ 结构 stop`（多 `stop<entry<TP1<TP2`，空 `TP2<TP1<entry<stop`）。须 `RR ≥ 1.0` 且 `胜率%×回报 > (100−胜率)%×风险`；`RR>1.0` 保持 TP 不变由程序自动外扩 stop 至 `RR=1.0`（故外扩后须 `estimated_win_rate > 50` 方过方程）；`RR<1.0` 收紧 stop 或调 entry（禁缩 TP 凑 RR），仍不过则 `terminal={node_id:"10.3", outcome:"reject"}` 且 `不下单`。下单必填 `estimated_win_rate`（0–100 整数）。
- **§14 语义与 terminal 同步**：`14` 填 `answer="是"` 表示**触犯禁令**（强制 `不下单`）；未触犯写 `answer="否"`；下单终局 `terminal.node_id` 禁填 `14/14.1`。`§9.0=否` 且 `§9.0P=否`（无三价）→ `terminal={node_id:"9.0P", outcome:"wait"}`（禁写 `reject`）。
- **node_overrides（默认不输出）**：仅在程序未覆盖结构依据时提交，§9.1 不可覆。""".strip()

# ── Analysis-mode–aware Stage 1 output rule ───────────────────────────────────


def _stage1_output_reminder_for_mode(analysis_mode: str = "original") -> str:
    """Return Stage 1 output rules (same for original and optimized).

    Program prefill handles §1.1/§2.3/§2.4; AI outputs the five gate nodes only.
    """
    _ = analysis_mode  # reserved for future mode-specific tweaks
    return _STAGE1_OUTPUT_REMINDER


_NEXT_BAR_PREDICTION_INSTRUCTION = """\
## 下一根K线预测（阶段二顶层键 `next_bar_prediction`，不影响下单）
格式：`{"direction":"bullish|bearish|neutral","probabilities":{"bullish":45,"bearish":35,"neutral":20},"reasoning":"简体中文30-100字,不写三价","unpredictable":false,"features_used":["stage1_diagnosis","kline_features"]}`。
约束：三概率 0–100 整数且和 ∈[99,101]；`direction` 取最大项（并列按 bullish→bearish→neutral）；`features_used` 仅取 `stage1_diagnosis|kline_features|analysis_history|experience_library|stage2_decision|previous_prediction_summary`；数据<8根或 `extreme_tr`/`unknown` 设 `unpredictable:true` 其余 null。
""".strip()

_NEXT_BAR_DISABLED_NOTE = (
    "## 下根K线预测（用户已关闭，无需输出 `next_bar_prediction`，程序自动补位）"
)

def _build_next_cycle_prediction_instruction(*, enable_next_bar: bool) -> str:
    """Return next-cycle instruction; avoid referencing next_bar when that feature is off."""
    _ = enable_next_bar
    return _NEXT_CYCLE_PREDICTION_INSTRUCTION


_NEXT_CYCLE_PREDICTION_INSTRUCTION = """\
## 下一个市场周期预测（顶层键 `next_cycle_prediction`，诊断旁注不驱动下单）
格式：`{"cycle":"broad_channel","direction":"bullish|bearish|neutral","probabilities":{"spike":3,"micro_channel":5,"tight_channel":8,"normal_channel":20,"broad_channel":35,"trending_tr":15,"trading_range":10,"extreme_tr":4},"reasoning":"简体中文≤100字：延续/转换/反转三桶简述，不写三价","unpredictable":false,"features_used":["stage1_diagnosis","kline_features"]}`。
约束：8 周期概率 0–100 整数且和 ∈[99,101]；`cycle` 取最大项（并列按枚举序）；`direction` 独立预测；`features_used` 仅取 `stage1_diagnosis|kline_features|analysis_history|experience_library|stage2_decision|previous_prediction_summary`；数据<8根或 `extreme_tr`/`unknown` 设 `unpredictable:true` 其余 null。
""".strip()

# txt files merged into each stage prompt (order preserved)
COMMON_SYSTEM_STAGE1_TXT_FILES: tuple[str, ...] = (
    "提示词大纲_人设与思维方式.txt",
    "二元决策.txt",           # unified with Stage 2 for prefix caching; §0–§2 gate subset is included
)
COMMON_SYSTEM_STAGE2_TXT_FILES: tuple[str, ...] = (
    "提示词大纲_人设与思维方式.txt",
    "二元决策.txt",
)
# Back-compat alias for UI helpers that list “common” files (Stage 2 full tree).
COMMON_SYSTEM_PROMPT_TXT_FILES: tuple[str, ...] = COMMON_SYSTEM_STAGE2_TXT_FILES

# Process-wide system prompt cache: 上游 KV hits need byte-identical prefixes
# across PromptAssembler instances that share the same prompt directory.
_SYSTEM_PROMPT_CACHE: dict[str, str] = {}

STAGE1_TASK_PROMPT_TXT_FILES: tuple[str, ...] = (
    "市场诊断框架.txt",
    "文件16-K线信号识别.txt",
)

_CHANNEL_FILE_GROUPS: dict[str, tuple[str, ...]] = {
    "bullish": (
        "上涨通道分析识别.txt",
        "上涨通道交易策略.txt",
    ),
    "bearish": (
        "下跌通道分析识别.txt",
        "下跌通道交易策略.txt",
    ),
}
_SPIKE_FILE_GROUPS: dict[str, tuple[str, ...]] = {
    "bullish": (
        "极速上涨分析识别.txt",
        "极速上涨交易策略.txt",
    ),
    "bearish": (
        "极速下跌分析识别.txt",
        "极速下跌交易策略.txt",
    ),
}

STAGE2_BASE_PROMPT_TXT_FILES: tuple[str, ...] = (
    "逐棒分析检查单.txt",
    "文件16-K线信号识别.txt",
    "文件17-止损和止盈与仓位管理.txt",
    "文件23-MeasuredMove与结构目标.txt",
)

STAGE2_FULL_STRATEGY_PROMPT_TXT_FILES: tuple[str, ...] = (
    "上涨通道分析识别.txt",
    "上涨通道交易策略.txt",
    "下跌通道分析识别.txt",
    "下跌通道交易策略.txt",
    "极速上涨分析识别.txt",
    "极速上涨交易策略.txt",
    "极速下跌分析识别.txt",
    "极速下跌交易策略.txt",
    "震荡区间分析识别.txt",
    "震荡区间交易策略.txt",
    "文件13-窄通道与宽通道策略.txt",
    "文件14-楔形形态分析交易.txt",
    "文件15-二次入场机会.txt",
    "文件18-突破失败与突破测试.txt",
    "文件19-H1H2-L1L2计数.txt",
    "文件20-AlwaysIn与20GB.txt",
    "文件21-铁丝网与无交易环境.txt",
    "文件22-信号失败后的磁力位.txt",
    "文件24-最终旗形与趋势末端.txt",
    "文件25-主要趋势反转MTR.txt",
    "文件27-三角形与收敛形态.txt",
    "文件28-双重顶底与微型结构.txt",
)


def _fmt_feature(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _fmt_price(value: float) -> str:
    """Format price without trailing padding zeros while keeping exact tick precision."""
    if math.isnan(value):
        return "N/A"
    s = f"{value:.4f}".rstrip("0")
    if s.endswith("."):
        return s + "00"
    dec = len(s.split(".", 1)[1])
    if dec < 2:
        return s + "0" * (2 - dec)
    return s


def stage1_prompt_txt_files() -> list[str]:
    """Return ordered .txt filenames injected in the Stage 1 prompt."""
    return [*COMMON_SYSTEM_STAGE1_TXT_FILES, *STAGE1_TASK_PROMPT_TXT_FILES]


def _directional_channel_files(direction: str) -> list[str]:
    key = str(direction or "").strip().lower()
    if key in _CHANNEL_FILE_GROUPS:
        return list(_CHANNEL_FILE_GROUPS[key])
    return []


def stage2_user_task_txt_files(
    strategy_files: list[str] | None = None,
    *,
    direction: str = "",
    load_full_strategy_library: bool = False,
) -> list[str]:
    """Return .txt filenames loaded into the Stage 2 user turn only."""
    routed = [f for f in (strategy_files or []) if f]
    if load_full_strategy_library:
        core = [*STAGE2_FULL_STRATEGY_PROMPT_TXT_FILES, *STAGE2_BASE_PROMPT_TXT_FILES]
    else:
        dir_key = str(direction or "").strip().lower()
        opposite = (
            _CHANNEL_FILE_GROUPS.get("bearish", ())
            if dir_key == "bullish"
            else _CHANNEL_FILE_GROUPS.get("bullish", ())
            if dir_key == "bearish"
            else ()
        )
        opposite_spike = (
            _SPIKE_FILE_GROUPS.get("bearish", ())
            if dir_key == "bullish"
            else _SPIKE_FILE_GROUPS.get("bullish", ())
            if dir_key == "bearish"
            else ()
        )
        skip = frozenset((*opposite, *opposite_spike))
        core = [
            f
            for f in routed
            if f not in skip
        ]
        core.extend(STAGE2_BASE_PROMPT_TXT_FILES)
    return list(dict.fromkeys([*core]))


def stage2_prompt_txt_files(
    strategy_files: list[str] | None = None,
    *,
    direction: str = "",
    load_full_strategy_library: bool = False,
) -> list[str]:
    """Return all .txt files relevant to Stage 2 (system common + user task), for UI/debug."""
    return [
        *COMMON_SYSTEM_STAGE2_TXT_FILES,
        *stage2_user_task_txt_files(
            strategy_files,
            direction=direction,
            load_full_strategy_library=load_full_strategy_library,
        ),
    ]


# ── PromptAssembler ────────────────────────────────────────────────────────────

class PromptAssembler:
    """Builds message lists for Stage 1 and Stage 2 API calls."""

    def __init__(
        self,
        prompt_dir: Path,
        experience_reader: Any = None,
        *,
        prompt_settings: Any = None,
    ) -> None:
        self._prompt_dir = prompt_dir
        self._experience_reader = experience_reader
        self._prompt_settings = prompt_settings
        self._txt_cache: dict[str, str] = {}

    def set_prompt_settings(self, prompt_settings: Any) -> None:
        """Update prompt settings used by subsequent prompt assembly calls."""
        self._prompt_settings = prompt_settings

    def _load_full_strategy_library(self) -> bool:
        cfg = self._prompt_settings
        if cfg is None:
            return False
        return bool(getattr(cfg, "stage2_load_full_strategy_library", False))

    # ── Process-level system-prompt cache ────────────────────────────────────
    # 上游 KV Cache hits require the *prefix* of consecutive requests to
    # be byte-identical.  System prompts are fully static (persona + txt files)
    # and never change during a session, so we cache them at the process level.
    # Stage 1 and Stage 2 share one system blob so S1→S2 prefix matches.

    @functools.cached_property
    def _shared_system_prompt(self) -> str:
        """Shared Stage 1/2 system prompt (cached for this instance)."""
        return self._get_shared_system_prompt()

    def _get_shared_system_prompt(self) -> str:
        key = str(self._prompt_dir.resolve())
        cached = _SYSTEM_PROMPT_CACHE.get(key)
        if cached is not None:
            return cached
        built = self._build_shared_system_prompt_inner()
        _SYSTEM_PROMPT_CACHE[key] = built
        return built

    def _build_stage1_system_prompt(self) -> str:
        """Return cached shared system prompt."""
        return self._shared_system_prompt

    def _build_stage2_system_prompt(self) -> str:
        """Return cached shared system prompt (byte-identical to Stage 1)."""
        return self._shared_system_prompt

    def _build_shared_system_prompt_inner(self) -> str:
        """Persona + full binary decision tree (both stages)."""
        system_parts = [
            _LANGUAGE_ZH_RULE,
            _PA_TERMINOLOGY_ZH,
            _NO_TOOLS_RULE,
            _THINKING_CONTENT_OUTPUT_RULE,
        ]
        system_parts.extend(self._load(name) for name in COMMON_SYSTEM_PROMPT_TXT_FILES)
        return "\n\n---\n\n".join(p for p in system_parts if p)

    # ── File loading ──────────────────────────────────────────────────────────

    def _load(self, filename: str) -> str:
        """Load a prompt file by name. Returns empty string on error."""
        if filename in self._txt_cache:
            return self._txt_cache[filename]
        path = self._prompt_dir / filename
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.error("Failed to load prompt file %s: %s", filename, exc)
            content = f"[ERROR: could not load {filename}]"
        self._txt_cache[filename] = content
        return content

    # ── K-line table rendering ────────────────────────────────────────────────

    @staticmethod
    def _render_kline_table(frame: KlineFrame, limit: int | None = None) -> str:
        """Render the K-line data as a compact unpadded pipe table (newest bar first)."""
        lines = ["序号 | 时间 | 开 | 高 | 低 | 收 | 阳阴 | 量 | EMA20 | ATR14"]
        bars = frame.bars[:limit] if limit is not None else frame.bars
        for i, bar in enumerate(bars):
            ema = frame.indicators.ema20[i]
            atr = frame.indicators.atr14[i]
            ema_str = _fmt_price(ema) if not math.isnan(ema) else "N/A"
            atr_str = _fmt_price(atr) if not math.isnan(atr) else "N/A"
            yang_yin = bar_candle_direction_label(bar)
            dt = format_epoch_for_display(bar.ts_open, short=True)
            if dt.endswith(" 00:00"):
                dt = dt[:-6]
            lines.append(
                f"{bar.seq}|{dt}|{_fmt_price(bar.open)}|{_fmt_price(bar.high)}|"
                f"{_fmt_price(bar.low)}|{_fmt_price(bar.close)}|{yang_yin}|"
                f"{bar.volume:.0f}|{ema_str}|{atr_str}"
            )
        return "\n".join(lines)

    @staticmethod
    def _render_kline_feature_table(frame: KlineFrame, limit: int | None = None) -> str:
        """Render compact single-bar geometry features (full-window computed, near-term shown)."""
        eff_limit = limit if limit is not None else min(len(frame.bars), 20)
        shown = min(eff_limit, len(frame.bars))
        lines = [
            f"（几何特征：最近 {shown} 根已收盘 K 线；「类型」= 单字段 bar_type；多棒形态已用完整窗口计算）",
            "序号 | 类型|实体|上影|下影|收位|R/ATR|EMA|重叠|ii|ioi|微双|缺口|EMA缺口数|破5|后续|量比|量",
        ]
        for feat in compute_kline_geometry_features(frame, limit=eff_limit):
            lines.append(
                f"K{feat.seq}|{feat.bar_type}|"
                f"{_fmt_feature(feat.body_ratio)}|"
                f"{_fmt_feature(feat.upper_wick_ratio)}|"
                f"{_fmt_feature(feat.lower_wick_ratio)}|"
                f"{_fmt_feature(feat.close_position)}|"
                f"{_fmt_feature(feat.range_atr_ratio)}|"
                f"{feat.ema_relation}|"
                f"{_fmt_feature(feat.overlap_prev_ratio)}|"
                f"{feat.inside_sequence}|"
                f"{1 if feat.ioi_pattern else 0}|"
                f"{feat.micro_double}|"
                f"{feat.gap_bar}|"
                f"{feat.ema_gap_count}|"
                f"{feat.breakout_prev}|"
                f"{feat.follow_through_1_2}|"
                f"{_fmt_feature(feat.volume_ratio_20)}|"
                f"{feat.volume_state}"
            )
        lines.append(_KLINE_INDICATOR_NOTE)
        return "\n".join(lines)

    @staticmethod
    def _render_simple_market_features_block(frame: KlineFrame) -> str:
        """Render simple structure pre-computations (range, swings, HL count, MM)."""
        try:
            features = compute_simple_market_features(frame)
            return render_simple_market_features(features)
        except Exception as exc:  # noqa: BLE001
            logger.warning("_render_simple_market_features_block failed: %s", exc)
            return ""

    @staticmethod
    def _inject_market_features_block(prompt: str, frame: KlineFrame) -> str:
        """Refresh or insert program market-features into a Stage 1 user prompt."""
        block = PromptAssembler._render_simple_market_features_block(frame)
        if not block:
            return prompt
        return inject_market_features_section(prompt, block)

    # ── Stage 1 ───────────────────────────────────────────────────────────────

    def build_stage1(self, frame: KlineFrame, *, analysis_mode: str = "original") -> list[dict]:
        """Build the message list for Stage 1 (market diagnosis)."""
        system_content = self._build_stage1_system_prompt()
        user_content = self._build_stage1_user_prompt(frame, analysis_mode=analysis_mode)

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _normalize_prev_stage1_assistant_for_incremental(
        previous_record: AnalysisRecord,
        raw_content: str,
        *,
        shift_n: int = 0,
    ) -> str:
        """Use validated diagnosis JSON in incremental context, not prose/markdown replies.

        When *shift_n* > 0, all K-line references in the previous diagnosis are
        mechanically shifted by +shift_n so that the numbers match this run's
        re-indexed K-line table (new bars occupy K1…K{shift_n}).
        """
        diag = getattr(previous_record, "stage1_diagnosis", None) or {}
        if isinstance(diag, dict) and diag:
            shifted = shift_kline_refs(diag, shift_n) if shift_n > 0 else diag
            return json.dumps(shifted, ensure_ascii=False, indent=2)

        formatted = _format_legacy_model_json_for_context(raw_content)
        if formatted:
            return formatted

        logger.warning(
            "incremental stage1: could not normalize previous assistant to JSON; "
            "using raw stage1_response content (%d chars)",
            len(raw_content or ""),
        )
        return raw_content

    def build_incremental_stage1(
        self,
        frame: KlineFrame,
        previous_record: AnalysisRecord,
        new_bar_count: int,
        *,
        analysis_mode: str = "original",
        provider_settings: Any | None = None,
    ) -> list[dict]:
        """Build Stage 1 as a continuation-based incremental update.

        Structure:
          [0] system    - Stage 1 system prompt (same as full Stage 1)
          [1] user      - FULL Stage 1 user prompt rebuilt from the CURRENT frame
                          (complete re-indexed K-line table; K1 = newest closed bar)
          [2] assistant - Previous Stage 1 reply (K-refs shifted by +new_bar_count)
          [3] user      - Incremental task (new K-lines only, no full table)

        Why [1] is rebuilt every round instead of reusing the previous record's
        stored user message: the stored message freezes the K-line table at the
        FIRST full analysis, so from the second incremental round onward the
        model would see the initial snapshot plus only the newest bar, losing
        every bar closed in between. Rebuilding costs the prefix cache hit but
        guarantees the table the model reads always matches current reality and
        the re-indexed coordinate system the incremental prompt describes.
        """
        prev_s1_response = getattr(previous_record, "stage1_response", None) or {}

        # Extract previous Stage 1 assistant reply content
        prev_assistant_content = ""
        if isinstance(prev_s1_response, dict):
            prev_assistant_content = prev_s1_response.get("content", "") or ""

        prev_diag = getattr(previous_record, "stage1_diagnosis", None) or {}
        if not prev_assistant_content and not (
            isinstance(prev_diag, dict) and prev_diag
        ):
            raise ValueError(
                f"build_incremental_stage1: previous_record.stage1_response "
                f"has no 'content' field. "
                f"stage1_response type={type(prev_s1_response).__name__}, "
                f"keys={list(prev_s1_response.keys()) if isinstance(prev_s1_response, dict) else 'N/A'}. "
                f"record.meta: {getattr(previous_record, 'meta', '<missing>')!r}"
            )

        prev_assistant_content = self._normalize_prev_stage1_assistant_for_incremental(
            previous_record,
            prev_assistant_content,
            shift_n=int(new_bar_count or 0),
        )

        current_user_content = self._build_stage1_user_prompt(frame, analysis_mode=analysis_mode)

        prev_reasoning = ""
        if isinstance(prev_s1_response, dict):
            prev_reasoning = str(prev_s1_response.get("reasoning_content") or "")
        from pa_agent.ai.provider import format_assistant_turn

        assistant_turn = format_assistant_turn(
            provider_settings,
            prev_assistant_content,
            prev_reasoning,
        )

        system_content = self._build_stage1_system_prompt()
        incremental_user_content = self._build_incremental_stage1_continuation_user_prompt(
            frame,
            previous_record,
            new_bar_count,
            analysis_mode=analysis_mode,
        )

        return [
            {"role": "system",    "content": system_content},
            {"role": "user",      "content": current_user_content},
            assistant_turn,
            {"role": "user",      "content": incremental_user_content},
        ]

    def _stage1_pattern_supplement(self) -> str:
        """Pattern tag table + briefs for Stage 1 (optional via settings)."""
        if self._prompt_settings is not None and not getattr(
            self._prompt_settings, "stage1_inject_pattern_briefs", True
        ):
            return ""
        if STAGE1_PATTERN_BRIEFS_BLOCK:
            return f"{STAGE1_DETECTED_PATTERNS_GUIDE}\n\n---\n\n{STAGE1_PATTERN_BRIEFS_BLOCK}"
        return STAGE1_DETECTED_PATTERNS_GUIDE

    @staticmethod
    def _render_program_prefill_hint(frame: KlineFrame) -> str:
        """Render a compact block showing program pre-computed node verdicts.

        This is injected into the Stage 1 user prompt so the AI can see
        exactly what the deterministic engine computed for §1.1 / §2.3 / §2.4
        *before* making its own judgement.  The AI can still override via
        node_overrides when it sees structural evidence the program missed.

        Why this matters (from prompt_engineering 二元决策.txt §2.3/§2.4):
        - §2.3 direction is now a 5-signal vote; each signal value is exposed
          so the AI knows which signals contributed and why.
        - §2.4 Always In now has 3 gates (ratio, slope, swing+pullback); the
          AI can see whether Gate 3 confirmed or was weak.
        """
        try:
            from pa_agent.ai.decision_nodes import (
                judge_data_sufficiency,
                judge_direction,
                judge_always_in,
            )
            from pa_agent.ai.trend_context import (
                build_trend_context,
                render_three_window_summary,
            )

            hint_lines: list[str] = [
                "## 程序预填充节点判断依据（§1.1 / §2.3 / §2.4，供 AI 参考）",
                "",
                "程序已确定性计算以下节点，结果将写入 gate_trace。"
                "你可以在理解以下依据后，于 node_overrides 中提交有充分理由的覆盖。",
                "",
            ]

            # §1.1
            fill_11 = judge_data_sufficiency(frame)
            hint_lines.append(f"**§1.1 数据是否足够** → {fill_11.answer}")
            hint_lines.append(f"  依据：{fill_11.reason}")
            hint_lines.append("")

            # §2.3
            direction, fill_23 = judge_direction(frame)
            trend_ctx = build_trend_context(frame, direction)
            n_bars_hint = len(frame.bars)
            hint_lines.append(render_three_window_summary(frame, trend_ctx))
            hint_lines.append("")
            hint_lines.append(
                "**§2.2 长程背景 vs 近期方向（程序摘要，供 gate_trace 2.2 引用）**"
            )
            hint_lines.append(
                f"  背景方向（K{n_bars_hint}-K41）≈ {trend_ctx['background_direction']}；"
                f"交易主方向（近期）≈ {trend_ctx['trading_direction']}；"
                f"关系={trend_ctx['relationship']}"
                + ("；**冲突时不否决近期、不自动减半仓位**" if trend_ctx.get("conflict") else "")
            )
            hint_lines.append("")

            hint_lines.append(
                f"**§2.3 当前方向（多/空/中性）** → {fill_23.answer}"
                + (f"（branch={fill_23.branch}）" if fill_23.branch else "")
            )
            hint_lines.append(f"  依据：{fill_23.reason}")
            hint_lines.append("")

            # §2.4
            fill_24 = judge_always_in(frame)
            hint_lines.append(
                f"**§2.4 是否 Always In** → {fill_24.answer}"
                + (f"（branch={fill_24.branch}）" if fill_24.branch else "")
            )
            hint_lines.append(f"  依据：{fill_24.reason}")
            hint_lines.append("")

            hint_lines.append(
                "⚠️ §1.1 为锁定节点不可覆盖。§2.3/§2.4 可通过 node_overrides 覆盖，"
                "但门槛较高：\n"
                "  • §2.3 覆盖须指明具体 K 线序号+结构特征，且该特征超出五信号投票的计算范围；\n"
                "  • §2.4 近端K8-K1为主判、背景K20-K1仅参考；覆盖须基于近端结构突变证据；\n"
                "  • override_reason 必须具体，不接受「整体看跌」「感觉已变」等模糊描述。"
            )
            return "\n".join(hint_lines)
        except Exception as exc:  # noqa: BLE001
            logger.warning("_render_program_prefill_hint failed: %s", exc)
            return ""

    def _build_stage1_user_prompt(self, frame: KlineFrame, *, analysis_mode: str = "original") -> str:
        """Build the Stage 1 task turn; stage-specific rules stay out of system."""
        pattern_block = self._stage1_pattern_supplement()
        prefill_hint = self._render_program_prefill_hint(frame)
        stage1_parts = [
            *(self._load(name) for name in STAGE1_TASK_PROMPT_TXT_FILES),
            *([pattern_block] if pattern_block else []),
            _stage1_output_reminder_for_mode(analysis_mode),
        ]
        stage1_context = "\n\n---\n\n".join(p for p in stage1_parts if p)
        kline_table = self._render_kline_table(frame)
        feature_table = self._render_kline_feature_table(frame)
        simple_features_block = self._render_simple_market_features_block(frame)
        n_bars = len(frame.bars)
        if n_bars > 40:
            bg_window = f"**长程背景 K{n_bars}–K41**（较老部分）：\n"
        else:
            bg_window = (
                f"**长程背景**（当前仅 {n_bars} 根，不足 41 根，与近期窗口重叠；"
                f"以程序预填 §2.2 为准）：\n"
            )
        return (
            "## 阶段一任务\n\n"
            "你现在只执行阶段一：市场诊断与闸门判断。不要评估具体下单、止损、止盈或仓位。\n\n"
            f"{stage1_context}\n\n"
            "---\n\n"
            f"## 当前分析目标\n\n"
            f"品种:{frame.symbol} 周期:{frame.timeframe} K线数量:{n_bars}\n"
            f"（K线序号：1=最新已收盘，最大 K{n_bars}；"
            f"每个决策节点的 bar_range 由你自行选择子区间，勿超出 K{n_bars}-K1）\n\n"
            f"## ⚠️ 分析窗口分层规则（与程序 §2.2/§2.3/§2.4 预填一致，必须遵守）\n\n"
            f"你收到全部 {n_bars} 根 K 线数据；下列分层与 `市场诊断框架.txt`、程序三窗口摘要**同一标准**：\n\n"
            f"{bg_window}"
            f"- swing 高低点、磁力位参考 → 写入 `htf_context`；§2.2 背景方向\n"
            f"- **禁止**用背景方向否决近期 `direction`；冲突时近期为主、背景作风险参考\n\n"
            f"**近期结构 K{min(40, n_bars)}–K1：**\n"
            f"- `cycle_position`、`direction`、通道/区间/波段主结构\n"
            f"- 程序 §2.3 方向投票与多数闸门 bar_range 优先此窗口\n\n"
            f"**即时惯性 K{min(8, n_bars)}–K1：**\n"
            f"- §2.4 Always In、§2.5 惯性强度、近端 spike_stage / 尖峰识别\n\n"
            f"**即时信号 K{min(10, n_bars)}–K1：**\n"
            f"- 信号棒/入场棒/二次入场/突破失败（阶段二 §9 裁定窗口）\n\n"
            f"**逐棒摘要 K5–K1：**\n"
            f"- `bar_by_bar_summary` **必须**恰好 5 条（窗口≥5 根时），每条 1 句 reason\n\n"
            f"## K线数据(序号1=最新已收盘K线,序号越大越早;不含当前未收盘K线;"
            f"阳阴列由程序按收盘价与开盘价计算:收盘>开盘=阳线,收盘<开盘=阴线,相等=平)\n\n"
            f"{kline_table}\n\n"
            "## K线几何特征(程序预计算；「类型」列为单字段 bar_type，判定优先级：inside/outside > doji/trend/flat/other；"
            "不替代周期判断；基于当前 N 根已收盘 K 线，指标非全历史延续)\n\n"
            f"{feature_table}\n\n"
            + (f"{simple_features_block}\n\n" if simple_features_block else "")
            + (f"{prefill_hint}\n\n" if prefill_hint else "")
            + f"请根据以上数据，严格输出阶段一 JSON 诊断结果。\n\n"
            f"{_STAGE1_TAIL_REMINDER}"
        )

    def _build_incremental_stage1_user_prompt(
        self,
        frame: KlineFrame,
        previous_record: AnalysisRecord,
        new_bar_count: int,
        *,
        analysis_mode: str = "original",
    ) -> str:
        """Build a Stage 1 update turn using the last completed analysis."""
        pattern_block = self._stage1_pattern_supplement()
        prefill_hint = self._render_program_prefill_hint(frame)
        stage1_parts = [
            *(self._load(name) for name in STAGE1_TASK_PROMPT_TXT_FILES),
            *([pattern_block] if pattern_block else []),
            _stage1_output_reminder_for_mode(analysis_mode),
        ]
        stage1_context = "\n\n---\n\n".join(p for p in stage1_parts if p)
        n_bars = len(frame.bars)
        new_count = max(0, min(new_bar_count, n_bars))
        new_kline_table = self._render_kline_table(frame, limit=new_count)
        new_feature_table = self._render_kline_feature_table(frame, limit=new_count)
        full_kline_table = self._render_kline_table(frame)
        full_feature_table = self._render_kline_feature_table(frame)
        simple_features_block = self._render_simple_market_features_block(frame)
        prev_stage1_shifted = shift_kline_refs(
            previous_record.stage1_diagnosis or {}, new_count
        )
        prev_stage2_shifted = shift_kline_refs(
            previous_record.stage2_decision or {}, new_count
        )
        previous_summary = {
            "meta": {k: v for k, v in previous_record.meta.model_dump().items() if k != "ai_provider"},
            "stage1_diagnosis": prev_stage1_shifted,
            "stage2_decision": prev_stage2_shifted,
            "strategy_files_used": previous_record.strategy_files_used or [],
        }
        return (
            "## 阶段一增量任务\n\n"
            "你现在只执行阶段一：基于上一轮已完成分析和新增 K 线，更新市场诊断与闸门判断。\n"
            "不要评估具体下单、止损、止盈或仓位；这些留到阶段二。\n\n"
            "增量分析规则：\n"
            "- 先检查上一轮诊断在新增 K 线后是否仍成立。\n"
            "- 如果市场结构未被破坏，可以延续上一轮 cycle_position/direction，但必须用新增 K 线重新说明依据。\n"
            "- 如果新增 K 线出现突破、反转、极端波动或让原结论失效，必须更新诊断。\n"
            "- 必须输出顶层字段 **incremental_delta**（不可省略），结构示例：\n"
            '  "incremental_delta": {"new_closed_bars":["K1"],'
            '"changed_fields":["direction","cycle_position"],'
            '"summary":"相对上一轮：新增K1突破区间上沿，方向由中性转偏多"}\n'
            "- new_closed_bars 长度必须等于「新增已收盘K线」数量（1根则只写 [\"K1\"]）。\n"
            "- 并在 summary / risk_warning / gate_trace 中说明相对上一轮变化。\n"
            "- gate_result=proceed 时 gate_trace 仍须覆盖 §1.2、§1.3、§2.1、§2.2、§2.5（§1.1/§2.3/§2.4 由程序填充）。\n"
            "- 输出仍必须是完整阶段一 JSON，而不是差异补丁。\n\n"
            f"{_INCREMENTAL_OUTPUT_HARD_RULES}\n\n"
            f"{stage1_context}\n\n"
            "---\n\n"
            f"## 当前分析目标\n\n"
            f"品种:{frame.symbol} 周期:{frame.timeframe} K线数量:{n_bars} 新增已收盘K线:{new_count}\n"
            f"（K线序号：1=最新已收盘，最大 K{n_bars}；"
            f"每个决策节点的 bar_range 由你自行选择子区间，勿超出 K{n_bars}-K1）\n\n"
            f"⚠ 序号平移说明：本轮新增 {new_count} 根已收盘K线，上一轮所有 K 线序号整体 +{new_count}"
            f"（上一轮 K1 在本轮为 K{new_count + 1}）。下方「上一轮已完成分析」中所有 K 引用"
            f"（bar_range、reason、key_signals 等）均已由程序平移成本轮坐标，可直接引用，无需再换算。\n\n"
            "## 上一轮已完成分析（仅作为延续上下文）\n\n"
            f"```json\n{json.dumps(previous_summary, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## 新增 K线数据(共{new_count}根，序号1=最新已收盘；含阳阴列)\n\n"
            f"{new_kline_table}\n\n"
            f"## 新增 K线几何特征(共{new_count}根；多棒形态按完整{n_bars}根窗口计算，"
            f"与前棒重叠/内包/ioi 以完整表为准)\n\n"
            f"{new_feature_table}\n\n"
            f"## 当前完整 K线数据(共{n_bars}根，用于必要时复核整体结构；含阳阴列)\n\n"
            f"{full_kline_table}\n\n"
            f"## 当前完整 K线几何特征(用于逐棒辅助，不替代周期判断；"
            f"基于当前 N 根已收盘 K 线，指标非全历史延续)\n\n"
            f"{full_feature_table}\n\n"
            + (f"{simple_features_block}\n\n" if simple_features_block else "")
            + (f"{prefill_hint}\n\n" if prefill_hint else "")
            + "请基于上一轮结论、新增K线和当前完整K线，严格输出更新后的阶段一 JSON 诊断结果。\n\n"
            f"{_STAGE1_TAIL_REMINDER}"
        )

    def _build_incremental_stage1_continuation_user_prompt(
        self,
        frame: KlineFrame,
        previous_record: AnalysisRecord,
        new_bar_count: int,
        *,
        analysis_mode: str = "original",
    ) -> str:
        """Build the incremental continuation user turn (message [3] in 4-message mode).

        Only sends NEW K-line data; the model can reference the full K-line table
        from the previous Stage 1 user message ([1]) above.
        Injects program prefill hint so the AI knows updated §2.3/§2.4 verdicts
        even when the full K-line table is not re-sent.
        """
        prefill_hint = self._render_program_prefill_hint(frame)
        simple_features_block = self._render_simple_market_features_block(frame)
        if simple_features_block:
            simple_features_block = _MARKET_FEATURES_AUTHORITY_NOTE + simple_features_block
        n_bars = len(frame.bars)
        new_count = max(0, min(new_bar_count, n_bars))
        new_kline_table = self._render_kline_table(frame, limit=new_count)
        new_feature_table = self._render_kline_feature_table(frame, limit=new_count)
        shift_n = max(0, min(new_bar_count, n_bars))
        prev_stage1_shifted = shift_kline_refs(
            previous_record.stage1_diagnosis or {}, shift_n
        )
        prev_stage2_shifted = shift_kline_refs(
            previous_record.stage2_decision or {}, shift_n
        )
        previous_summary = {
            "meta": {k: v for k, v in previous_record.meta.model_dump().items() if k != "ai_provider"},
            "stage1_diagnosis": prev_stage1_shifted,
            "stage2_decision": prev_stage2_shifted,
            "strategy_files_used": previous_record.strategy_files_used or [],
        }
        return (
            "## 阶段一增量更新任务\n\n"
            "上方是你上一轮完成的阶段一诊断。现在基于新增 K 线，更新诊断与闸门判断。\n"
            "完整 K 线数据已包含在上方阶段一用户消息中（K线序号已重新编号，"
            "K1=当前最新已收盘K线），你可以回溯查看任何历史 K 线。\n"
            "⚠ 序号平移说明：本轮新增了 " + str(shift_n) + " 根已收盘K线，"
            "上一轮所有 K 线序号整体 +" + str(shift_n) + "（上一轮 K1 在本轮为 K" + str(shift_n + 1) + "）。"
            "你上方看到的「上一轮阶段一诊断」中所有 K 引用（bar_range、reason、key_signals 等）"
            "均已由程序平移成本轮坐标，可直接引用，无需再换算。\n\n"
            "⚠ 反锚定要求——这是增量分析最重要的原则：\n"
            "- 不要因为上一轮已得出结论就倾向于延续它；上一轮结论只是参考起点，不是约束。\n"
            "- 如果新增 K 线改变了市场结构（突破、反转、趋势加速/衰竭），必须果断推翻上一轮结论，而非在旧结论上微调。\n"
            "- 判断标准：如果你是第一次看到这组完整 K 线（包括上方历史K线+新增K线），你会得出什么结论？那才是正确结论。\n"
            "- 每次增量更新都应视为一次重新诊断——只是你不必重复描述未变的部分。\n\n"
            "增量分析规则：\n"
            "- 先独立审视完整 K 线数据，形成自己的判断，再与上一轮结论对照。\n"
            "- 如果市场结构确实未被破坏，可以延续上一轮 cycle_position/direction，但必须用新增 K 线重新说明依据。\n"
            "- 如果新增 K 线出现突破、反转、极端波动或让原结论失效，必须更新诊断——宁可过度更新，不可锚定延续。\n"
            "- 若 K1 收盘已突破上一轮 resistance_levels 或跌破 support_levels，必须重算支撑/阻力，"
            "不得原样延续已失效价位（程序也会按收盘价剔除失效档位）。\n"
            "- 必须输出顶层字段 **incremental_delta**（不可省略），结构示例：\n"
            '  "incremental_delta": {"new_closed_bars":["K1"],'
            '"changed_fields":["direction","cycle_position"],'
            '"summary":"相对上一轮：新增K1突破区间上沿，方向由中性转偏多"}\n'
            "- new_closed_bars 长度必须等于「新增已收盘K线」数量（1根则只写 [\"K1\"]）。\n"
            "- 并在 summary / risk_warning / gate_trace 中说明相对上一轮变化。\n"
            "- gate_result=proceed 时 gate_trace 仍须覆盖 §1.2、§1.3、§2.1、§2.2、§2.5（§1.1/§2.3/§2.4 由程序填充）。\n"
            "- 输出仍必须是完整阶段一 JSON，而不是差异补丁。\n\n"
            f"{_INCREMENTAL_OUTPUT_HARD_RULES}\n\n"
            f"## 当前分析目标更新\n\n"
            f"品种:{frame.symbol} 周期:{frame.timeframe} K线数量:{n_bars} 新增已收盘K线:{new_count}\n"
            f"（K线序号已重新编号：1=最新已收盘，最大 K{n_bars}；"
            f"每个决策节点的 bar_range 由你自行选择子区间，勿超出 K{n_bars}-K1）\n\n"
            "## 上一轮已完成分析（仅作为延续上下文）\n\n"
            f"```json\n{json.dumps(previous_summary, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## 新增 K线数据(共{new_count}根，序号1=最新已收盘；含阳阴列)\n\n"
            f"{new_kline_table}\n\n"
            f"## 新增 K线几何特征(共{new_count}根；多棒形态按完整{n_bars}根窗口计算，"
            f"与前棒重叠/内包/ioi 以完整表为准)\n\n"
            f"{new_feature_table}\n\n"
            + (f"{simple_features_block}\n\n" if simple_features_block else "")
            + (f"{prefill_hint}\n\n" if prefill_hint else "")
            + "请基于上方完整K线数据、上一轮结论和新增K线，严格输出更新后的阶段一 JSON 诊断结果。\n\n"
            f"{_STAGE1_TAIL_REMINDER}"
        )

    # ── Stage 2 ───────────────────────────────────────────────────────────────

    def build_stage2(
        self,
        frame: KlineFrame,
        stage1_json: dict,
        strategy_files: list[str],
        experience_entries: list[Any],
        *,
        decision_stance: str = "conservative",
        kronos_summary_text: str | None = None,
    ) -> list[dict]:
        """Build a standalone Stage 2 request (kept for tests/tools)."""
        system_content = self._build_stage2_system_prompt()
        user_content = self._build_stage2_user_prompt(
            frame=frame,
            stage1_json=stage1_json,
            strategy_files=strategy_files,
            experience_entries=experience_entries,
            decision_stance=decision_stance,
            enable_next_bar_prediction=False,
            kronos_summary_text=kronos_summary_text,
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _render_previous_prediction(previous_record: Any) -> str:
        """Render previous-bar prediction summary for incremental context (R5.2)."""
        if previous_record is None:
            return ""
        # previous_record may be AnalysisRecord or dict-like
        s2 = getattr(previous_record, "stage2_decision", None)
        if s2 is None and isinstance(previous_record, dict):
            s2 = previous_record.get("stage2_decision")
        if not isinstance(s2, dict):
            return ""
        pred = s2.get("next_bar_prediction")
        if not isinstance(pred, dict):
            return ""

        unpredictable = bool(pred.get("unpredictable", False))
        if unpredictable:
            return (
                "## 上一轮下一根K线预测\n\n"
                "上一轮标记为不可预测；本轮请独立判断。\n"
            )

        direction = pred.get("direction") or "—"
        probs = pred.get("probabilities") or {}
        bull = probs.get("bullish", "?")
        bear = probs.get("bearish", "?")
        neut = probs.get("neutral", "?")
        dir_zh = {"bullish": "阳线", "bearish": "阴线", "neutral": "中性"}.get(direction, direction)
        return (
            "## 上一轮下一根K线预测\n\n"
            f"方向：{dir_zh}（阳 {bull}% / 阴 {bear}% / 中性 {neut}%）。"
            "本轮请基于最新数据独立重新预测，不必延续上轮结论。\n"
        )

    @staticmethod
    def _normalize_stage1_assistant_for_chain(
        stage1_json: dict,
        stage1_reply_content: str,
    ) -> str:
        """Compact validated Stage 1 JSON for assistant turn in prefix-chain mode."""
        if isinstance(stage1_json, dict) and stage1_json:
            return json.dumps(stage1_json, ensure_ascii=False, separators=(",", ":"))
        formatted = _format_legacy_model_json_for_context(stage1_reply_content)
        if formatted:
            return formatted
        return stage1_reply_content or ""

    def build_stage2_continuation(
        self,
        *,
        frame: KlineFrame,
        stage1_messages: list[dict],
        stage1_reply_content: str,
        stage1_json: dict,
        strategy_files: list[str],
        experience_entries: list[Any],
        decision_stance: str = "conservative",
        previous_record: Any | None = None,
        enable_next_bar_prediction: bool = False,
        provider_settings: Any | None = None,
        use_prefix_chain: bool | None = None,
        structure_flip_cooldown_bars: int = 3,
        kronos_summary_text: str | None = None,
    ) -> list[dict]:
        """Build Stage 2 messages, optionally chaining after Stage 1 for KV cache.

        Prefix-chain mode (DeepSeek native, default when safe):
          [system, user(S1…), assistant(S1 JSON), user(S2 task only)]

        Standalone mode (non-prefix-chain providers):
          [system, user(S2 task + full K-line tables)]
        """
        from pa_agent.ai.provider import (
            format_assistant_turn,
            supports_kv_prefix_chain,
        )

        if use_prefix_chain is None:
            use_prefix_chain = supports_kv_prefix_chain(provider_settings)

        chain_after_s1 = bool(use_prefix_chain and stage1_messages)
        stage2_user_content = self._build_stage2_user_prompt(
            frame=frame,
            stage1_json=stage1_json,
            strategy_files=strategy_files,
            experience_entries=experience_entries,
            decision_stance=decision_stance,
            previous_record=previous_record,
            enable_next_bar_prediction=enable_next_bar_prediction,
            omit_kline_block=chain_after_s1,
            structure_flip_cooldown_bars=structure_flip_cooldown_bars,
            kronos_summary_text=kronos_summary_text,
        )

        if chain_after_s1:
            assistant_content = self._normalize_stage1_assistant_for_chain(
                stage1_json,
                stage1_reply_content,
            )
            chain = [dict(m) for m in stage1_messages]
            # stage1_messages already ends with the assistant turn (StageAdjudicator
            # appends it during retry adjudication). Appending another assistant
            # message would produce two consecutive assistant turns, which breaks
            # the chat alternation contract and some providers reject outright.
            # Replace the trailing assistant content with the normalised JSON
            # instead of duplicating it.
            prev_reasoning = (
                chain[-1].get("reasoning_content")
                if chain and chain[-1].get("role") == "assistant"
                else None
            )
            assistant_turn = format_assistant_turn(
                provider_settings,
                assistant_content,
                prev_reasoning,
            )
            if chain and chain[-1].get("role") == "assistant":
                chain[-1] = assistant_turn
            else:
                chain.append(assistant_turn)
            chain.append({"role": "user", "content": stage2_user_content})
            return chain

        system_content = self._build_stage2_system_prompt()
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": stage2_user_content},
        ]

    def _build_stage2_user_prompt(
        self,
        *,
        frame: KlineFrame,
        stage1_json: dict,
        strategy_files: list[str],
        experience_entries: list[Any],
        decision_stance: str = "conservative",
        previous_record: Any | None = None,
        enable_next_bar_prediction: bool = False,
        omit_kline_block: bool = False,
        structure_flip_cooldown_bars: int = 3,
        kronos_summary_text: str | None = None,
    ) -> str:
        """Build the Stage 2 task turn for standalone or prefix-chain mode."""
        from pa_agent.ai.decision_continuity import (
            build_continuity_context,
            render_continuity_prompt_block,
        )

        stance_block = build_decision_stance_guidance(normalize_stance(decision_stance))
        continuity_ctx = build_continuity_context(
            frame=frame,
            stage1_json=stage1_json,
            previous_record=previous_record,
            cooldown_bars=structure_flip_cooldown_bars,
        )
        continuity_block = render_continuity_prompt_block(continuity_ctx)
        conflict_block = self._render_trend_conflict_guidance(stage1_json)
        transition_block = self._render_transition_guidance(stage1_json)
        planned_limit_block = self._render_planned_limit_hint(stage1_json, frame)
        # In prefix-chain mode Stage 1's user turn already sits above in the
        # same conversation and carries STAGE1_TASK_PROMPT_TXT_FILES (e.g.
        # 文件16-K线信号识别.txt); omit those duplicates from the Stage 2 delta.
        already_in_prefix = (
            frozenset(STAGE1_TASK_PROMPT_TXT_FILES) if omit_kline_block else frozenset()
        )
        stage2_txt_names = [
            name
            for name in stage2_user_task_txt_files(
                strategy_files,
                direction=str(stage1_json.get("direction", "") or ""),
                load_full_strategy_library=self._load_full_strategy_library(),
            )
            if name not in already_in_prefix
        ]
        stage2_parts = [
            stance_block,
            continuity_block,
            conflict_block,
            transition_block,
            planned_limit_block,
            *(self._load(name) for name in stage2_txt_names),
        ]
        if experience_entries:
            max_chars = 400
            if self._prompt_settings is not None:
                max_chars = int(
                    getattr(
                        self._prompt_settings,
                        "experience_max_chars_per_entry",
                        400,
                    )
                )
            stage2_parts.append(
                self._render_experience(
                    experience_entries,
                    max_chars_per_entry=max_chars,
                )
            )
        stage2_parts.append(_STAGE2_OUTPUT_CONTRACT)
        if enable_next_bar_prediction:
            stage2_parts.append(_NEXT_BAR_PREDICTION_INSTRUCTION)
        else:
            stage2_parts.append(_NEXT_BAR_DISABLED_NOTE)
        stage2_parts.append(
            _build_next_cycle_prediction_instruction(enable_next_bar=enable_next_bar_prediction)
        )
        # Static strategy / contract blocks first → better KV prefix reuse across runs.
        stage2_context = "\n\n---\n\n".join(p for p in stage2_parts if p)

        from pa_agent.util.price_tick import format_breakout_tick_hint

        n_bars = len(frame.bars)
        breakout_tick_hint = format_breakout_tick_hint(frame)
        prev_pred_block = self._render_previous_prediction(previous_record)

        if omit_kline_block:
            # In prefix-chain mode, messages[1] already carries the full K-line
            # table, geometry features, and program market features, while
            # messages[2] already carries the validated Stage 1 JSON. Avoid
            # duplicating them as cache-miss tokens in the Stage 2 delta turn.
            s1_section = (
                "## 阶段一诊断结果\n\n"
                "已校验通过的阶段一 JSON 见上方 assistant 消息，请直接以此为权威依据（勿重复粘贴）。\n\n"
            )
            kline_block = (
                "## K线数据\n\n"
                "完整 K 线表与几何特征已包含在上方阶段一用户消息中"
                "（K1=最新已收盘），程序结构辅助特征亦见上方阶段一消息。\n\n"
            )
            if breakout_tick_hint:
                kline_block += f"{breakout_tick_hint}\n\n"
        else:
            compact_s1 = json.dumps(
                self._compact_stage1_for_stage2(stage1_json),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            s1_section = f"## 阶段一诊断结果\n\n```json\n{compact_s1}\n```\n\n"
            kline_table = self._render_kline_table(frame)
            feature_table = self._render_kline_feature_table(frame)
            simple_features_block = self._render_simple_market_features_block(frame)
            kline_block = (
                f"## K线数据(共{n_bars}根，含阳阴列；各节点 bar_range 由你据实填写)\n\n"
                f"{kline_table}\n\n"
                "## K线几何特征(程序预计算，仅作逐棒客观辅助；不得替代交易者方程；"
                "基于当前 N 根已收盘 K 线，指标非全历史延续)\n\n"
                f"{feature_table}\n\n"
            )
            if simple_features_block:
                kline_block += f"{simple_features_block}\n\n"
            if breakout_tick_hint:
                kline_block += f"{breakout_tick_hint}\n\n"

        kline_intro = (
            "完整 K 线表见上方阶段一用户消息。\n\n"
            if omit_kline_block
            else "本消息下方附有完整 K 线表与几何特征。\n\n"
        )
        kronos_block = ""
        if kronos_summary_text and kronos_summary_text.strip():
            kronos_block = (
                "## Kronos 量化统计软参考 (仅辅助参考, 不得覆盖阶段一结论)\n\n"
                f"{kronos_summary_text.strip()}\n\n"
            )

        return (
            f"{_STAGE2_API_TASK_RULE}\n\n"
            "## 阶段二任务\n\n"
            "独立执行阶段二：交易决策、风险收益与下单方式评估（基于阶段一诊断结果）。"
            f"{kline_intro}"
            f"{stage2_context}\n\n"
            "---\n\n"
            f"{s1_section}"
            f"{kline_block}"
            f"{prev_pred_block + chr(10) if prev_pred_block else ''}"
            f"{kronos_block}"
            f"{_STAGE2_TAIL_REMINDER}"
        )

    def stage2_system_prompt_only(
        self,
        strategy_files: list[str],
        experience_entries: list[Any],
    ) -> str:
        """Return the shared system prompt used by Stage 2 requests."""
        return self._build_stage2_system_prompt()

    @staticmethod
    def _compact_stage1_for_stage2(stage1_json: dict) -> dict:
        """Subset of Stage 1 fields needed for Stage 2 (reduces prompt noise)."""
        keys = (
            "cycle_position",
            "alternative_cycle_position",
            "direction",
            "diagnosis_confidence",
            "spike_stage",
            "market_phase",
            "transition_risk",
            "detected_patterns",
            "key_signals",
            "htf_context",
            "trend_context",
            "entry_setup",
            "support_levels",
            "resistance_levels",
            "strategy_files_needed",
            "risk_warning",
            "bar_analysis",
            "bar_by_bar_summary",
            "gate_trace",
            "gate_result",
        )
        return {k: stage1_json[k] for k in keys if k in stage1_json}

    @staticmethod
    def _render_trend_conflict_guidance(stage1_json: dict) -> str:
        """Stage-2 guidance when long-range background conflicts with recent direction."""
        tc = stage1_json.get("trend_context")
        if not isinstance(tc, dict) or not tc.get("conflict"):
            return ""
        bg = tc.get("background_direction", "neutral")
        td = tc.get("trading_direction", "neutral")
        spike = tc.get("recent_spike")
        lines = [
            "## 新旧趋势冲突指导（Brooks 并列原则）",
            "",
            f"长程背景方向：**{bg}**；交易主方向（近期）：**{td}**。",
            f"- {tc.get('with_trend_rule', '')}",
            "- **禁止**产出逆近期主方向的三价；顺近期即顺势。",
            "- 禁止追高潮/SCS；climax_risk 预警或触发后禁追原方向。",
            "- 在 risk_assessment / watch_points 写明长程背景磁力位。",
        ]
        if spike:
            lines.append(f"- 程序检测到近端 **{spike}** 尖峰：优先按尖峰/回撤逻辑，不追突破。")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _render_transition_guidance(stage1_json: dict) -> str:
        """Render dynamic risk guidance from Stage 1 market_phase fields."""
        if stage1_json.get("market_phase") != "transitioning":
            return ""
        risk = stage1_json.get("transition_risk") or "medium"
        if risk == "high":
            size = "trade_confidence 倾向 30–45，只接受二次入场/突破回踩/边界强信号"
            selectivity = "只接受最清晰的二次入场、突破回踩或边界信号"
        elif risk == "medium":
            size = "trade_confidence 倾向 45–60，放弃弱信号与中部位置"
            selectivity = "选择性入场，放弃弱信号和中间位置"
        else:
            size = "trade_confidence 略降（约 55–65）"
            selectivity = "保持正常流程，但在 reason 中说明状态转换风险"
        return (
            "## 状态转换期风险指导\n\n"
            f"阶段一判断 market_phase=transitioning，transition_risk={risk}。\n"
            f"- 信号把握：{size}（**禁止**在 JSON 写仓位比例/手数）。\n"
            f"- 入场选择：{selectivity}。\n"
            "- 不因为状态转换而跳过 §9、§10、§14；只是提高信号质量门槛并降低交易频率。"
        )

    @staticmethod
    def _parse_level_midpoint(raw: object) -> float | None:
        """Parse support/resistance level string to a numeric midpoint."""
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        if "-" in text:
            parts = [p.strip() for p in text.split("-", 1)]
            try:
                lo = float(parts[0])
                hi = float(parts[1])
                return (lo + hi) / 2.0
            except (TypeError, ValueError, IndexError):
                return None
        try:
            return float(text)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _render_planned_limit_hint(stage1_json: dict, frame: KlineFrame) -> str:
        """Contextual hint when channel/range structure favors planned limit orders."""
        cycle = str(stage1_json.get("cycle_position", "") or "").strip().lower()
        if cycle not in (
            "broad_channel",
            "trading_range",
            "normal_channel",
            "trending_tr",
        ):
            return ""

        bars = getattr(frame, "bars", None) or ()
        if not bars:
            return ""

        try:
            close = float(getattr(bars[0], "close", 0))
        except (TypeError, ValueError):
            return ""

        indicators = getattr(frame, "indicators", None)
        atr = None
        try:
            atr_vals = getattr(indicators, "atr14", ()) or ()
            if atr_vals and not math.isnan(float(atr_vals[0])):
                atr = float(atr_vals[0])
        except (TypeError, ValueError, IndexError):
            atr = None

        proximity = max(atr * 0.35, abs(close) * 0.0008) if atr and atr > 0 else abs(close) * 0.002

        supports = stage1_json.get("support_levels") or []
        resistances = stage1_json.get("resistance_levels") or []
        if not isinstance(supports, list):
            supports = []
        if not isinstance(resistances, list):
            resistances = []

        near_support: float | None = None
        near_resist: float | None = None
        support_label = ""
        resist_label = ""
        for lv in supports:
            mid = PromptAssembler._parse_level_midpoint(lv)
            if mid is not None and mid <= close and abs(close - mid) <= proximity:
                if near_support is None or mid > near_support:
                    near_support = mid
                    support_label = str(lv)
        for lv in resistances:
            mid = PromptAssembler._parse_level_midpoint(lv)
            if mid is not None and mid >= close and abs(close - mid) <= proximity:
                if near_resist is None or mid < near_resist:
                    near_resist = mid
                    resist_label = str(lv)

        direction = str(stage1_json.get("direction", "neutral") or "neutral").strip().lower()
        lines = [
            "## §9.0 / §9.0P 计划型限价提示（程序根据阶段一结构生成）",
            "",
            "**优先级：市场周期 + 方向背景 > 独立信号棒。**",
            f"- cycle_position=**{cycle}** → 默认优先考虑 **限价单**（§11），"
            "尤其在通道/区间 **边界** 或 **顺势回撤/反弹结构位**（非中部）。",
            "- 若无强信号棒：§9.0=否，**必须** 继续写 **§9.0P** 并尝试背景限价三价。",
            "- §9.0P=是：signal_bar.bar=null、quality=invalid；entry_bar pending；"
            "三价写入 decision，不要只在 watch_points 写触发条件。",
            "- 定价：先定结构 TP1/TP2，再定结构 stop；RR>1.0 时程序自动向外扩 stop（保持 TP 不变）。",
        ]
        if near_support is not None:
            lines.append(
                f"- 价格靠近下方支撑 **{support_label}**（约 {near_support:.4f}）→ "
                "可评估 **做多限价单**（回撤至支撑买入）。"
            )
        if near_resist is not None:
            lines.append(
                f"- 价格靠近上方阻力 **{resist_label}**（约 {near_resist:.4f}）→ "
                "可评估 **做空限价单**（反弹至阻力卖出）。"
            )
        if near_support is None and near_resist is None:
            lines.append(
                "- 未识别到极近的支撑/阻力；若仍在通道/区间边界区域，"
                "请结合 K 线摆动高低点与 EMA 自行定价。"
            )
        if direction == "neutral":
            lines.append(
                "- 阶段一 direction=neutral：**§9.0P 默认 wait**（禁止双边边界挂单）。"
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _render_experience(
        entries: list[Any],
        *,
        max_chars_per_entry: int = 400,
    ) -> str:
        """Render experience library entries as a text block."""
        lines = [
            "## 经验库(最近案例,供参考)",
            "以下案例仅作对照，**不得**因相似就改变对本图结构/方向的独立判断。",
        ]
        for i, entry in enumerate(entries, 1):
            if isinstance(entry, dict):
                blob = json.dumps(entry, ensure_ascii=False, indent=2)
            elif hasattr(entry, "content"):
                blob = json.dumps(
                    getattr(entry, "content", entry),
                    ensure_ascii=False,
                    indent=2,
                )
            else:
                blob = str(entry)
            if len(blob) > max_chars_per_entry:
                blob = blob[: max_chars_per_entry - 3] + "..."
            lines.append(f"\n### 案例 {i}\n```json\n{blob}\n```")
        return "\n".join(lines)
