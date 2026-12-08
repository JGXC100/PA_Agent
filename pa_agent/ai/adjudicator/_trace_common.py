"""Shared pure trace-entry normalization and K-line reference helpers (zero cycles)."""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pa_agent.ai.adjudicator._aliases import (
    GENERIC_TRACE_ANSWER_ALIASES,
    NODE_ANSWER_BY_ID,
)
from pa_agent.ai.decision_tree import (
    _PENDING_BAR_RANGE_VALUES,
    fix_bar_range_string,
    load_decision_tree,
)

logger = logging.getLogger(__name__)

_BAR_RANGE_RE = re.compile(r"^K(\d+)-K(\d+)$", re.IGNORECASE)
_SINGLE_BAR_RE = re.compile(r"^K(\d+)$", re.IGNORECASE)
_K_REF_RE = re.compile(r"K\s*(\d+)", re.IGNORECASE)
_NULLISH_STRINGS = frozenset({"", "null", "none", "nil", "n/a"})

_COMPOSITE_ANSWER_RE = re.compile(r"^(是|否|中性|等待|不适用)\s*[,，:：\-—]\s*(.+)$")
_COMPOSITE_ANSWER_PAREN_RE = re.compile(r"^(是|否|中性|等待|不适用)\s*[（(](.+?)[）)]\s*$")

_CHAPTER_ORDER: dict[str, int] = {
    "3.": 30,
    "4.": 40,
    "5.": 50,
    "6.": 60,
    "7.": 70,
    "8.": 80,
    "9.": 90,
    "10.": 100,
    "11.": 110,
    "12.": 120,
    "13.": 130,
    "14": 140,
}


def is_nullish(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in _NULLISH_STRINGS


def ensure_trace_string_fields(item: dict[str, Any]) -> None:
    """Coerce missing / null JSON values to strings before schema validation."""
    for key in ("node_id", "question", "answer", "reason"):
        if key not in item or is_nullish(item.get(key)):
            if key == "answer" and item.get("skipped"):
                item[key] = "不适用"
            elif key in ("question", "reason"):
                item[key] = "—"
            elif key == "node_id":
                item[key] = ""
            elif key == "answer":
                item[key] = "不适用" if item.get("skipped") else "否"
            else:
                item[key] = ""


def infer_max_bar_seq_from_trace(trace: Sequence[Any]) -> int | None:
    """Infer largest K index mentioned in trace bar_range or reason text."""
    max_seq = 0
    for item in trace:
        if not isinstance(item, dict):
            continue
        for field_name in ("bar_range", "reason"):
            raw = str(item.get(field_name, "") or "")
            for m in re.finditer(r"K(\d+)", raw, re.IGNORECASE):
                max_seq = max(max_seq, int(m.group(1)))
    return max_seq or None


def bar_range_is_canonical(text: str) -> bool:
    compact = str(text or "").strip().upper().replace(" ", "")
    if not compact or compact in ("不适用", "—", "-"):
        return True
    return bool(_BAR_RANGE_RE.match(compact) or _SINGLE_BAR_RE.match(compact))


def bar_seqs_from_range_text(bar_range: str) -> set[int]:
    text = (bar_range or "").strip().upper().replace(" ", "")
    if not text or text in ("不适用", "—", "全局", "GLOBAL"):
        return set()
    m = _BAR_RANGE_RE.match(text)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        lo, hi = min(a, b), max(a, b)
        return set(range(lo, hi + 1))
    single = _SINGLE_BAR_RE.match(text)
    if single:
        return {int(single.group(1))}
    return set()


def bar_seqs_from_reason_text(reason: str) -> set[int]:
    return {int(m.group(1)) for m in _K_REF_RE.finditer(reason or "")}


def bar_range_from_reason(
    item: Mapping[str, Any],
    *,
    default_max_seq: int | None = None,
) -> str | None:
    cited = bar_seqs_from_reason_text(str(item.get("reason", "") or ""))
    if not cited:
        return None
    if default_max_seq and default_max_seq >= 1:
        cited = {s for s in cited if 1 <= s <= default_max_seq}
        if not cited:
            return None
    older, newer = max(cited), min(cited)
    return f"K{older}" if older == newer else f"K{older}-K{newer}"


def expand_bar_range_for_reason_citations(
    item: dict[str, Any],
    *,
    default_max_seq: int | None = None,
) -> None:
    """Widen bar_range when reason cites K-lines outside the declared window."""
    reason = str(item.get("reason", "") or "")
    br = str(item.get("bar_range", "") or "").strip()
    cited = bar_seqs_from_reason_text(reason)
    if not cited or br in ("不适用", "—", "全局", "GLOBAL", ""):
        return

    allowed = bar_seqs_from_range_text(br)
    if not allowed or cited.issubset(allowed):
        return

    merged = allowed | cited
    if default_max_seq and default_max_seq >= 1:
        merged = {s for s in merged if 1 <= s <= default_max_seq} | cited
        if not merged:
            return

    older, newer = max(merged), min(merged)
    expanded = f"K{older}" if older == newer else f"K{older}-K{newer}"
    if expanded != br:
        logger.debug(
            "bar_range expanded %s -> %s (node %s, cited=%s)",
            br,
            expanded,
            item.get("node_id"),
            sorted(cited),
        )
        item["bar_range"] = expanded


def coerce_bar_range(
    item: dict[str, Any],
    *,
    default_max_seq: int | None = None,
    prior_bar_range: str | None = None,
) -> None:
    """Ensure bar_range is a canonical non-null string on a trace entry."""
    nid = str(item.get("node_id", ""))
    skipped = bool(item.get("skipped"))
    ans = str(item.get("answer", "")).strip()

    if skipped and not ans:
        item["answer"] = "不适用"
        ans = "不适用"

    br = item.get("bar_range")
    br_text = str(br or "").strip()
    if br_text.lower() in _PENDING_BAR_RANGE_VALUES:
        inferred = bar_range_from_reason(item, default_max_seq=default_max_seq)
        if inferred:
            item["bar_range"] = inferred
            logger.debug("bar_range %r -> %s (node %s, from reason)", br, inferred, nid)
            expand_bar_range_for_reason_citations(item, default_max_seq=default_max_seq)
            return
        if skipped or ans == "不适用":
            item["bar_range"] = "不适用"
            return
        if prior_bar_range and prior_bar_range not in ("不适用", "—"):
            item["bar_range"] = prior_bar_range
            logger.debug("bar_range %r -> copied %s (node %s)", br, prior_bar_range, nid)
            return

    if is_nullish(br):
        if skipped or ans == "不适用":
            item["bar_range"] = "不适用"
            return
        inferred = bar_range_from_reason(item, default_max_seq=default_max_seq)
        if inferred:
            item["bar_range"] = inferred
            logger.debug("bar_range null -> %s (node %s, from reason)", inferred, nid)
            expand_bar_range_for_reason_citations(item, default_max_seq=default_max_seq)
            return
        if prior_bar_range and prior_bar_range not in ("不适用", "—"):
            item["bar_range"] = prior_bar_range
            logger.debug("bar_range null -> copied %s (node %s)", prior_bar_range, nid)
            return
        if default_max_seq and default_max_seq > 1:
            item["bar_range"] = f"K{default_max_seq}-K1"
            logger.debug("bar_range null -> K%s-K1 (node %s)", default_max_seq, nid)
            return
        item["bar_range"] = "不适用"
        return

    fixed = fix_bar_range_string(str(br), default_max_seq=default_max_seq)
    if fixed != br_text:
        logger.debug("bar_range %s -> %s (node %s)", br, fixed, nid)
    item["bar_range"] = fixed
    if not bar_range_is_canonical(item["bar_range"]):
        inferred = bar_range_from_reason(item, default_max_seq=default_max_seq)
        if inferred:
            item["bar_range"] = inferred
            logger.debug(
                "bar_range %r -> %s (node %s, repaired non-canonical)",
                br,
                inferred,
                nid,
            )
        elif skipped or ans == "不适用":
            item["bar_range"] = "不适用"
    expand_bar_range_for_reason_citations(item, default_max_seq=default_max_seq)


def _branch_from_tail(per_node: dict[str, tuple[str, str]], tail: str) -> str | None:
    tail = tail.strip()
    if not tail or not per_node:
        return None
    if tail in per_node:
        return per_node[tail][1]
    tail_l = tail.lower()
    if tail_l in per_node:
        return per_node[tail_l][1]
    for key in sorted(per_node.keys(), key=len, reverse=True):
        if key in tail or key.lower() in tail_l:
            return per_node[key][1]
    return None


def resolve_trace_answer(
    node_id: str,
    answer: str,
) -> tuple[str, str | None] | None:
    """Map raw AI answer to ``(canonical_answer, optional_branch)``. None = unchanged."""
    ans = answer.strip()
    if not ans:
        return None

    per_node = NODE_ANSWER_BY_ID.get(node_id, {})
    mapped = per_node.get(ans) or per_node.get(ans.lower())
    if mapped:
        return mapped

    for pat in (_COMPOSITE_ANSWER_RE, _COMPOSITE_ANSWER_PAREN_RE):
        m = pat.match(ans)
        if m:
            base, tail = m.group(1), m.group(2).strip()
            branch = _branch_from_tail(per_node, tail)
            return base, branch

    for key in sorted(per_node.keys(), key=len, reverse=True):
        if key in ans or key.lower() in ans.lower():
            return per_node[key]

    if ans in GENERIC_TRACE_ANSWER_ALIASES:
        return GENERIC_TRACE_ANSWER_ALIASES[ans], None
    if ans.lower() in GENERIC_TRACE_ANSWER_ALIASES:
        return GENERIC_TRACE_ANSWER_ALIASES[ans.lower()], None

    if ans.startswith("部分"):
        return "中性", None

    return None


def normalize_trace_item(
    item: dict[str, Any],
    *,
    default_max_seq: int | None = None,
    prior_bar_range: str | None = None,
    normalization_mode: str = "strict",
) -> None:
    """Normalize a single trace entry's node_id, string fields, answer, and bar_range."""
    if is_nullish(item.get("node_id")) and not is_nullish(item.get("node")):
        item["node_id"] = str(item.get("node", "")).strip()
    ensure_trace_string_fields(item)
    lenient = normalization_mode == "lenient"
    nid = str(item.get("node_id", "")).strip()
    nid = nid.lstrip("§")
    if nid != str(item.get("node_id", "")).strip():
        item["node_id"] = nid

    if nid == "14" or (nid.startswith("14") and not nid.startswith("14.")):
        item["node_id"] = "14.1"
        nid = "14.1"

    ans = str(item.get("answer", "")).strip()
    if ans:
        resolved = resolve_trace_answer(nid, ans)
        if resolved is not None:
            new_ans, branch = resolved
            node_specific = bool(NODE_ANSWER_BY_ID.get(nid))
            generic_hit = (
                ans in GENERIC_TRACE_ANSWER_ALIASES
                or ans.lower() in GENERIC_TRACE_ANSWER_ALIASES
            )
            if generic_hit or node_specific or lenient:
                if new_ans != ans:
                    logger.debug(
                        "trace answer %r -> %r (node %s branch=%s)",
                        ans,
                        new_ans,
                        nid,
                        branch,
                    )
                item["answer"] = new_ans
                if branch:
                    item.setdefault("branch", branch)

    bar_from = item.get("bar_from")
    bar_to = item.get("bar_to")
    if bar_from is not None and bar_to is not None and is_nullish(item.get("bar_range")):
        bf, bt = int(bar_from), int(bar_to)
        item["bar_range"] = f"K{max(bf, bt)}-K{min(bf, bt)}" if bf != bt else f"K{bf}"

    coerce_bar_range(
        item,
        default_max_seq=default_max_seq,
        prior_bar_range=prior_bar_range if lenient else None,
    )


def _chapter_rank(item: Any) -> int:
    if not isinstance(item, dict):
        return 999
    nid = str(item.get("node_id", "")).lstrip("§")
    for prefix, rank in _CHAPTER_ORDER.items():
        if nid.startswith(prefix) or nid == prefix.rstrip("."):
            return rank
    return 500


def normalize_trace_list(
    trace: list[Any] | None,
    *,
    default_max_seq: int | None = None,
    normalization_mode: str = "strict",
) -> list[Any] | None:
    """Sort trace entries by chapter and normalize every entry in place."""
    if not isinstance(trace, list):
        return trace

    trace.sort(key=_chapter_rank)

    max_seq = default_max_seq or infer_max_bar_seq_from_trace(trace)
    last_br: str | None = None
    lenient = normalization_mode == "lenient"
    for item in trace:
        if isinstance(item, dict):
            normalize_trace_item(
                item,
                default_max_seq=max_seq,
                prior_bar_range=last_br if lenient else None,
                normalization_mode=normalization_mode,
            )
            br = str(item.get("bar_range", "") or "")
            if br and br not in ("不适用", "—", "-"):
                last_br = br
    return trace


def canonical_tree_questions() -> dict[str, str]:
    """Map canonical decision tree node_id -> question text."""
    tree = load_decision_tree()
    index = tree.get("node_index", {})
    return {
        str(nid): str(node.get("question", "") or "").strip()
        for nid, node in index.items()
        if str(node.get("question", "") or "").strip()
    }


def trace_node_ids(trace: Sequence[Any] | None) -> set[str]:
    out: set[str] = set()
    for item in trace or ():
        if isinstance(item, dict) and item.get("node_id"):
            out.add(str(item["node_id"]))
    return out


def find_trace_item(trace: Sequence[Any] | None, node_id: str) -> dict[str, Any] | None:
    for item in trace or ():
        if isinstance(item, dict) and str(item.get("node_id", "")) == node_id:
            return item
    return None


def max_bar_seq_from_frame(kline_frame: Any) -> int | None:
    bars = getattr(kline_frame, "bars", None) if kline_frame is not None else None
    if not bars:
        return None
    seqs = [int(getattr(b, "seq", 0)) for b in bars if getattr(b, "seq", None)]
    return max(seqs) if seqs else None


def parse_k_seq(value: object) -> int | None:
    if value is None:
        return None
    m = _K_REF_RE.search(str(value))
    if not m:
        return None
    return int(m.group(1))


def bar_by_seq(kline_frame: Any, seq: int) -> Any | None:
    for bar in getattr(kline_frame, "bars", ()) or ():
        if getattr(bar, "seq", None) == seq:
            return bar
    return None
