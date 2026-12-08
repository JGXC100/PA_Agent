"""Pure JSON coalescing, syntax repair, and plain-text/quota classification."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from pa_agent.ai.adjudicator._types import FailureCategory, StageDiagnostic, StageName
from pa_agent.ai.provider_errors import (
    PROVIDER_QUOTA_USER_MESSAGE,
    is_provider_quota_exhausted,
)

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_FENCE_RE = re.compile(r"\n?```\s*$")
_LEADING_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?", re.IGNORECASE)
_INTRUSIVE_FENCE_RE = re.compile(r"```(?:json)?\s*\n\s*\{\s*\n", re.IGNORECASE)

_SMART_QUOTE_MAP: dict[str, str] = {
    "\u201c": '"',  # “ -> "
    "\u201d": '"',  # ” -> "
    "\u2018": "'",  # ‘ -> '
    "\u2019": "'",  # ’ -> '
    "\u2013": "-",  # en-dash
    "\u2014": "-",  # em-dash
}

_STRING_END_CHARS = frozenset(",:}]")


@dataclass(frozen=True, slots=True)
class ParsedJson:
    """Successfully parsed top-level JSON object."""

    obj: dict[str, Any]
    raw_text: str
    repairs: tuple[str, ...] = ()
    ok: Literal[True] = True


@dataclass(frozen=True, slots=True)
class SyntaxFailure:
    """Syntax, plain-text, or provider-quota failure before schema validation."""

    category: Literal["a", "d", "e"]
    diagnostic: StageDiagnostic
    raw_text: str
    parse_position: str | None = None
    base_message: str = ""
    ok: Literal[False] = False


SyntaxParseResult = ParsedJson | SyntaxFailure


def extract_outer_json_object(text: str) -> str:
    """Return the first top-level ``{...}`` object, ignoring trailing prose/fences."""
    start = text.find("{")
    if start < 0:
        return text.strip()

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:].strip()


def repair_fence_inside_string(text: str) -> tuple[str, bool]:
    """Remove a markdown fence injected mid-string by the model."""
    t = text.strip()
    m = _INTRUSIVE_FENCE_RE.search(t)
    if not m:
        return t, False
    before = t[: m.start()]
    after = t[m.end() :]
    if not before.strip():
        return t, False
    quote_count = 0
    esc = False
    for ch in before:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
        elif ch == '"':
            quote_count += 1
    if quote_count % 2 == 0:
        return t, False
    rejoined = before.rstrip() + after.lstrip()
    if not rejoined.lstrip().startswith("{"):
        rejoined = "{" + rejoined
    logger.warning("Repaired markdown fence injected inside a JSON string value")
    return rejoined, True


def repair_unescaped_quotes(text: str) -> str:
    """Escape ``"`` inside JSON string values that were not backslash-escaped."""
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
            continue

        if escape:
            escape = False
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            escape = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j >= n or text[j] in _STRING_END_CHARS:
                in_string = False
                out.append(ch)
            else:
                out.append('\\"')
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def repair_semicolon_separator(text: str) -> str:
    """Replace stray semicolons used as field separators outside JSON strings."""
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ";":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in ('"', "}", "]"):
                out.append(",")
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def escape_control_chars_in_json_strings(text: str) -> str:
    """Escape raw newlines/tabs/control chars inside JSON string literals."""
    out: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            continue
        if escape:
            escape = False
            out.append(ch)
            continue
        if ch == "\\":
            escape = True
            out.append(ch)
            continue
        if ch == '"':
            in_string = False
            out.append(ch)
            continue
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch < " ":
            continue
        else:
            out.append(ch)
    return "".join(out)


def strip_and_repair_fences(text: str) -> tuple[str, tuple[str, ...]]:
    """Strip markdown fences, normalize unicode quotes, and repair common JSON slips."""
    if not isinstance(text, str):
        return "", ()
    t = text.strip()
    if not t:
        return t, ()

    repairs: list[str] = []
    t, fixed_intrusive = repair_fence_inside_string(t)
    if fixed_intrusive:
        repairs.append("repaired_intrusive_fence")

    before_quotes = t
    for bad, good in _SMART_QUOTE_MAP.items():
        t = t.replace(bad, good)
    if t != before_quotes:
        repairs.append("normalized_smart_quotes")

    before_ctrl = t
    t = "".join(ch for ch in t if ch >= " " or ch in "\t\n\r")
    if t != before_ctrl:
        repairs.append("stripped_control_chars")

    m_embedded = _FENCE_RE.search(t)
    if m_embedded:
        t = m_embedded.group(1).strip()
        repairs.append("stripped_markdown_fence")
    else:
        if t.startswith("```"):
            m = _FENCE_RE.search(t)
            if m:
                t = m.group(1).strip()
            else:
                t = _LEADING_FENCE_RE.sub("", t, count=1).strip()
            repairs.append("stripped_markdown_fence")

        trimmed = _TRAILING_FENCE_RE.sub("", t).strip()
        if trimmed != t:
            t = trimmed
            repairs.append("stripped_trailing_fence")

    extracted = extract_outer_json_object(t)
    if extracted != t:
        repairs.append("extracted_outer_json_object")
    t = extracted

    semi = repair_semicolon_separator(t)
    if semi != t:
        repairs.append("repaired_semicolon_separator")
    t = semi

    quoted = repair_unescaped_quotes(t)
    if quoted != t:
        repairs.append("repaired_unescaped_quotes")
    t = quoted

    return t, tuple(repairs)


def strip_fences(text: str) -> str:
    """Remove markdown fences and isolate the repaired JSON payload."""
    stripped, _ = strip_and_repair_fences(text)
    return stripped


def coalesce_reply_text(content: str, reasoning: str | None = None) -> str:
    """Prefer content JSON; fall back to reasoning when content is empty or prose."""
    stripped = strip_fences(content or "")
    if stripped.startswith("{") or stripped.startswith("["):
        return content or ""
    if reasoning:
        from_reasoning = strip_fences(reasoning)
        if from_reasoning.startswith("{") or from_reasoning.startswith("["):
            logger.info("Extracting JSON from reasoning_content (content was not JSON)")
            return from_reasoning
    return content or ""


def balance_json_brackets(text: str) -> str:
    """Close unclosed ``{`` / ``[`` outside JSON strings."""
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            stack.append("{")
        elif ch == "[":
            stack.append("[")
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()
    closers = "".join("]" if opener == "[" else "}" for opener in reversed(stack))
    return text + closers


def _inject_stage1_missing_tail(text: str) -> str:
    """Append minimal gate_trace tail when stage1 JSON was truncated mid-object."""
    tail = text.rstrip()
    if not tail.endswith((",", "]", "}")):
        return text

    if not tail.endswith(","):
        tail += ","

    stub_trace = (
        '{"node_id":"AUTO","question":"输出是否在gate_trace前被截断？",'
        '"answer":"否","reason":"JSON在gate_trace前截断，程序已补全最小闸门记录",'
        '"bar_range":"K1"}'
    )
    tail += f'"gate_trace":[{stub_trace}],"gate_result":"unknown"'
    return balance_json_brackets(tail)


def repair_unclosed_string_before_brace(text: str) -> str:
    """Close strings broken by a raw newline followed by ``}`` / ``]``."""
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
            continue
        if escape:
            escape = False
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            escape = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_string = False
            out.append(ch)
            i += 1
            continue
        if ch == "\n":
            j = i + 1
            while j < n and text[j] in " \t\r":
                j += 1
            if j < n and text[j] in "}]":
                out.append('"')
                in_string = False
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def try_repair_json_syntax(
    text: str,
    stage: StageName,
    *,
    allow_tail_inject: bool = False,
) -> str | None:
    """Return repaired JSON text when truncation/syntax slip caused parse failure."""
    if not text.strip().startswith("{"):
        return None

    bases: list[str] = [text.rstrip()]
    if stage == "stage1" and allow_tail_inject:
        bases.append(_inject_stage1_missing_tail(bases[0]))

    seen: set[str] = set()
    for base in bases:
        for variant in (base, repair_unclosed_string_before_brace(base)):
            candidate = balance_json_brackets(variant.rstrip())
            if candidate in seen:
                continue
            seen.add(candidate)
            try:
                json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if candidate != text.rstrip():
                return candidate
    return None


def parse_stage_json(
    raw_text: str,
    *,
    stage: StageName,
    disable_truncation_repair: bool = False,
) -> SyntaxParseResult:
    """Run Phase 1: strip/repair fences, classify quota/plain-text, and parse JSON."""
    stripped, fence_repairs = strip_and_repair_fences(raw_text)
    repairs = list(fence_repairs)

    # Category d / e: plain text or provider quota error (no JSON structure)
    if not stripped.startswith("{") and not stripped.startswith("["):
        if is_provider_quota_exhausted(stripped):
            return SyntaxFailure(
                category="e",
                diagnostic=StageDiagnostic(
                    kind="provider_quota",
                    detail=PROVIDER_QUOTA_USER_MESSAGE,
                    retryability="never",
                    field_path="provider.quota_exhausted",
                ),
                raw_text=raw_text,
                base_message=PROVIDER_QUOTA_USER_MESSAGE,
            )
        msg = "Response is plain text, not JSON"
        return SyntaxFailure(
            category="d",
            diagnostic=StageDiagnostic(
                kind="plain_text",
                detail=msg,
                retryability="format",
            ),
            raw_text=raw_text,
            base_message=msg,
        )

    # Category a: syntax error (with control-char escaping and optional truncation repair)
    obj: Any = None
    parse_exc: json.JSONDecodeError | None = None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        parse_exc = exc
        escaped = escape_control_chars_in_json_strings(stripped)
        if escaped != stripped:
            try:
                obj = json.loads(escaped)
                logger.debug("Parsed JSON after escaping control chars in strings")
                stripped = escaped
                parse_exc = None
                repairs.append("escaped_control_chars")
            except json.JSONDecodeError as exc2:
                parse_exc = exc2

        if obj is None and parse_exc is not None:
            exc = parse_exc
            allow_inject = stage == "stage1" and not disable_truncation_repair
            repaired = try_repair_json_syntax(
                stripped,
                stage,
                allow_tail_inject=allow_inject,
            )
            if repaired is not None:
                try:
                    obj = json.loads(repaired)
                    repairs.append("repaired_truncated_json")
                    logger.warning(
                        "Repaired truncated %s JSON (%d -> %d chars)",
                        stage,
                        len(stripped),
                        len(repaired),
                    )
                except json.JSONDecodeError:
                    repaired = None
            if repaired is None:
                pos = f"{exc.lineno}:{exc.colno}"
                msg = f"JSON syntax error at {pos}: {exc.msg}"
                return SyntaxFailure(
                    category="a",
                    diagnostic=StageDiagnostic(
                        kind="syntax",
                        detail=msg,
                        retryability="format",
                    ),
                    raw_text=raw_text,
                    parse_position=pos,
                    base_message=msg,
                )

    if not isinstance(obj, dict):
        msg = "Top-level JSON value is not an object"
        return SyntaxFailure(
            category="a",
            diagnostic=StageDiagnostic(
                kind="syntax",
                detail=msg,
                retryability="format",
            ),
            raw_text=raw_text,
            base_message=msg,
        )

    return ParsedJson(obj=obj, raw_text=raw_text, repairs=tuple(repairs))


def detect_json_truncation_hint(
    content: str,
    *,
    category: FailureCategory,
    parse_position: str | None = None,
) -> str | None:
    """Detect incomplete JSON (stream stopped mid-object) vs a stray syntax typo."""
    if category != "a":
        return None
    stripped = (content or "").strip()
    if not stripped.startswith("{"):
        return None
    depth = 0
    in_string = False
    escape = False
    for ch in stripped:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    if depth > 0 or not stripped.rstrip().endswith("}"):
        return (
            f"阶段 JSON 正文约 {len(stripped)} 字符，在输出过程中被截断"
            f"（未闭合对象约 {max(depth, 1)} 层，解析位置 {parse_position}）。"
            " 常见原因：completion 额度主要在思考区用尽，正文 JSON 只写了一小段。"
        )
    return None


def try_parse_json_object(raw: str | None) -> dict[str, Any] | None:
    """Best-effort parse of a raw JSON object string (used for Retry Cheat baselines)."""
    text = (raw or "").strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
