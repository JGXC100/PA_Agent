"""Private per-instance MiMo tool-call reasoning cache and message patcher."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_MIMO_REASONING_MODELS: tuple[str, ...] = (
    "mimo-v2.5",
    "mimo-v2.5-pro",
    "mimo-v2-pro",
    "mimo-v2-omni",
    "mimo-v2-flash",
    "mimo-v2.5-flash",
)


def _is_mimo_reasoning_model(model: str) -> bool:
    m = (model or "").strip().lower()
    if not m:
        return False
    return any(token in m for token in _MIMO_REASONING_MODELS) or "mimo" in m


class ReasoningCache:
    """Per-instance in-memory cache for MiMo assistant reasoning_content."""

    def __init__(
        self, *, max_age_seconds: int = 86_400, max_entries: int = 2_048
    ) -> None:
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._max_age = max_age_seconds
        self._max_entries = max_entries

    @staticmethod
    def _make_key(
        messages: list[dict[str, Any]],
        assistant_index: int,
        tool_call_ids: list[str],
    ) -> str:
        context_msgs = messages[:assistant_index]
        context_str = json.dumps(context_msgs, sort_keys=True, ensure_ascii=False)
        context_hash = hashlib.md5(context_str.encode()).hexdigest()[:12]
        tc_str = "|".join(sorted(tool_call_ids))
        return f"{context_hash}:{assistant_index}:{tc_str}"

    def get(
        self,
        messages: list[dict[str, Any]],
        assistant_index: int,
        tool_call_ids: list[str],
    ) -> str | None:
        key = self._make_key(messages, assistant_index, tool_call_ids)
        with self._lock:
            entry = self._cache.get(key)
            if not entry:
                return None
            if time.time() - float(entry.get("timestamp", 0)) > self._max_age:
                del self._cache[key]
                return None
            value = entry.get("reasoning_content")
            return str(value) if value else None

    def store(
        self,
        messages: list[dict[str, Any]],
        assistant_index: int,
        tool_call_ids: list[str],
        reasoning_content: str,
    ) -> None:
        if not reasoning_content:
            return
        key = self._make_key(messages, assistant_index, tool_call_ids)
        with self._lock:
            self._cache[key] = {
                "reasoning_content": reasoning_content,
                "timestamp": time.time(),
            }
            if len(self._cache) > self._max_entries:
                oldest = min(
                    self._cache,
                    key=lambda k: float(self._cache[k].get("timestamp", 0)),
                )
                del self._cache[oldest]


def patch_messages_for_mimo(
    messages: list[dict[str, Any]],
    *,
    model: str,
    reasoning_cache: ReasoningCache | None = None,
) -> list[dict[str, Any]]:
    """Patch outgoing messages for MiMo API compatibility without mutating input."""
    if not messages:
        return messages

    patched = copy.deepcopy(messages)
    is_reasoning = _is_mimo_reasoning_model(model)
    patch_count = 0

    for i, msg in enumerate(patched):
        if msg.get("role") != "assistant":
            continue

        if msg.get("content") is None:
            msg["content"] = ""
            patch_count += 1

        has_tool_calls = bool(msg.get("tool_calls"))
        has_reasoning = "reasoning_content" in msg

        if has_tool_calls and not has_reasoning:
            cached: str | None = None
            if reasoning_cache is not None:
                tool_call_ids = [
                    str(tc.get("id", ""))
                    for tc in msg.get("tool_calls", [])
                    if isinstance(tc, dict)
                ]
                cached = reasoning_cache.get(patched, i, tool_call_ids)
            msg["reasoning_content"] = cached if cached is not None else ""
            patch_count += 1

        if not is_reasoning and has_reasoning:
            del msg["reasoning_content"]
            patch_count += 1

    if patch_count:
        logger.debug("MiMo message patch applied to %d assistant field(s)", patch_count)
    return patched


def serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Normalize SDK or dict tool_calls into plain JSON-compatible dicts."""
    if not tool_calls:
        return []
    serialized: list[dict[str, Any]] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            serialized.append(tc)
            continue
        fn = getattr(tc, "function", None)
        serialized.append(
            {
                "id": getattr(tc, "id", ""),
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": getattr(fn, "name", "") if fn else "",
                    "arguments": getattr(fn, "arguments", "") if fn else "",
                },
            }
        )
    return serialized


def accumulate_stream_tool_calls(
    acc: dict[int, dict[str, Any]],
    delta_tool_calls: Any,
) -> None:
    """Merge incremental OpenAI streaming delta.tool_calls entries into *acc*."""
    if not delta_tool_calls:
        return
    for pos, tc in enumerate(delta_tool_calls):
        if isinstance(tc, dict):
            idx = int(tc.get("index", pos))
            tc_id = tc.get("id")
            tc_type = tc.get("type")
            fn = tc.get("function") or {}
            fn_name = fn.get("name") if isinstance(fn, dict) else None
            fn_args = fn.get("arguments") if isinstance(fn, dict) else None
        else:
            idx = int(getattr(tc, "index", pos))
            tc_id = getattr(tc, "id", None)
            tc_type = getattr(tc, "type", None)
            fn = getattr(tc, "function", None)
            fn_name = getattr(fn, "name", None) if fn is not None else None
            fn_args = getattr(fn, "arguments", None) if fn is not None else None

        entry = acc.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc_id:
            entry["id"] = str(tc_id)
        if tc_type:
            entry["type"] = str(tc_type)
        if fn_name:
            entry["function"]["name"] += str(fn_name)
        if fn_args:
            entry["function"]["arguments"] += str(fn_args)


def response_message_dict(
    content: str,
    reasoning_content: str,
    tool_calls: Any = None,
) -> dict[str, Any]:
    """Normalize assistant response fields into a plain dict for caching."""
    out: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning_content,
    }
    serialized = serialize_tool_calls(tool_calls)
    if serialized:
        out["tool_calls"] = serialized
    return out


def store_reasoning_from_response(
    request_messages: list[dict[str, Any]],
    response_message: dict[str, Any],
    reasoning_cache: ReasoningCache | None,
) -> None:
    """Cache reasoning_content from an assistant response with tool_calls."""
    if reasoning_cache is None:
        return
    reasoning = str(response_message.get("reasoning_content") or "")
    tool_calls = response_message.get("tool_calls") or []
    if not reasoning or not tool_calls:
        return
    tool_call_ids = [
        str(tc.get("id", "")) for tc in tool_calls if isinstance(tc, dict)
    ]
    assistant_index = len(request_messages)
    reasoning_cache.store(request_messages, assistant_index, tool_call_ids, reasoning)
