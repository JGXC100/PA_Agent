"""Unit / orchestrator-wiring tests for 备用通道-only free-model fallback."""
from __future__ import annotations

from typing import Any

import pytest

from pa_agent.ai.json_validator import Ok
from pa_agent.ai.spare_lane import (
    _LANE_BASE,
    FreeCandidate,
    FreeStageSuccess,
    build_candidates,
    call_free_candidate,
    is_spare_lane_eligible,
    mark_cooldown,
    normalize_base_url,
    reset_fallback_state_for_tests,
    run_free_stage_fallback,
)
from tests.integration.conftest import (
    make_frame,
)


@pytest.fixture(autouse=True)
def _clear_fallback_state() -> None:
    reset_fallback_state_for_tests()
    yield
    reset_fallback_state_for_tests()


def test_normalize_base_url_sensenova_variants() -> None:
    assert normalize_base_url("https://token.sensenova.cn/v1") == (
        "https://token.sensenova.cn/v1"
    )
    assert normalize_base_url("https://token.sensenova.cn/v1/") == (
        "https://token.sensenova.cn/v1"
    )
    assert normalize_base_url("HTTPS://TOKEN.SENSENOVA.CN/v1/") == (
        "https://token.sensenova.cn/v1"
    )
    assert is_spare_lane_eligible("https://token.sensenova.cn/v1/")
    assert not is_spare_lane_eligible("https://api.deepseek.com")
    assert not is_spare_lane_eligible("https://token.sensenova.cn/v1/extra")


def test_build_candidates_filters_cooldown_before_cap() -> None:
    """Cooldown filter must run before the cap so usable models are kept."""

    def _get(url, *, headers, timeout):  # noqa: ANN001
        assert headers.get("user-agent", "").startswith("PA-Agent/")
        ids = [
            "cool-1",
            "cool-2",
            "cool-3",
            "cool-4",
            "cool-5",
            "cool-6",
            "poolside/laguna-s-2.1:free",
        ]
        return {"data": [{"id": i, "isFree": True} for i in ids]}

    # Put the first six sorted cool-* into cooldown; the live-verified preferred
    # model must still appear because cooldown is filtered before capping.
    for mid in ("cool-1", "cool-2", "cool-3", "cool-4", "cool-5", "cool-6"):
        mark_cooldown(FreeCandidate("lane", mid, _LANE_BASE))

    from pa_agent.ai.spare_lane import _PREFERRED_ROUTES

    cands = build_candidates(http_get=_get, max_candidates=60)
    models = [c.model for c in cands]
    # 优先项固定排在最前，冷却中的候选被过滤掉，其余免费模型按清单补齐
    assert models[: len(_PREFERRED_ROUTES)] == [m for m, _ in _PREFERRED_ROUTES]
    assert "poolside/laguna-s-2.1:free" in models
    assert all(not m.startswith("cool-") for m in models)


def test_preferred_order_puts_thinking_routes_first() -> None:
    """A route that reasons must rank ahead of one that never reasons."""
    from pa_agent.ai.spare_lane import _PREFERRED_CODES, _THINKING_CAPABLE

    from pa_agent.ai.spare_lane import _PREFERRED_ROUTES

    kilo_first = [m for m, lane in _PREFERRED_ROUTES if lane == "lane"]
    assert kilo_first[0] in _THINKING_CAPABLE
    # 不产生隐藏推理的路由只能出现在优先席位的后半段
    non_thinking = [i for i, m in enumerate(kilo_first) if m not in _THINKING_CAPABLE]
    assert all(idx >= len(kilo_first) // 2 for idx in non_thinking), (
        f"non-thinking routes too early: {list(zip(kilo_first, [m in _THINKING_CAPABLE for m in kilo_first]))}"
    )
    # A preset must reference a real variant, or the first call would crash.
    from pa_agent.ai.spare_lane import (
        _REASONING_VARIANTS_BY_NAME,
        _REASONING_VARIANT_PRESET,
    )

    for model, variant in _REASONING_VARIANT_PRESET.items():
        assert variant in _REASONING_VARIANTS_BY_NAME, (model, variant)


def test_preferred_order_covers_measured_routes() -> None:
    """顺序按实测耗时；每条候选都必须有推理占比与字数记录。"""
    from pa_agent.ai.spare_lane import (
        _PREFERRED_CODES,
        _REASONING_CHARS,
        _REASONING_CJK_SHARE,
    )

    from pa_agent.ai.spare_lane import _PREFERRED_ROUTES

    # 每条优先项都必须声明车道，且模型不重复
    assert all(lane for _m, lane in _PREFERRED_ROUTES)
    assert len(set(_PREFERRED_CODES)) == len(_PREFERRED_CODES)
    # 车道内出现的优先项必须都有推理记录（用于下发思考控制）
    for model, lane in _PREFERRED_ROUTES:
        if lane == "lane":
            assert model in _REASONING_CJK_SHARE
            assert model in _REASONING_CHARS


def test_chinese_thinking_instruction_is_not_used_as_a_fix() -> None:
    """Language is a model property: the prompt must not carry that claim.

    Measured 2026-10-29: demanding Chinese thinking in the system prompt left
    super-vl at 0% Chinese and lightning at 15%, so the instruction was removed
    and the routes are ranked by language instead.
    """
    from pa_agent.ai.lite_contract import build_messages

    messages = build_messages(make_frame(), "stage2")
    system = messages[0]["content"]
    assert "使用中文解释" in system
    assert "禁止用英文思考" not in system


def test_measured_preset_skips_discovery_on_first_call() -> None:
    """The seeded route is measured to want effort=minimal, not the token budget."""
    from pa_agent.ai.spare_lane import _REASONING_VARIANT_PRESET

    seeded_model = next(iter(_REASONING_VARIANT_PRESET))
    assert _REASONING_VARIANT_PRESET.get(seeded_model) == "minimal"

    bodies: list[dict[str, Any]] = []

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        bodies.append(dict(body))
        return 200, _ok_wait_payload(body["model"])

    cand = FreeCandidate("lane", seeded_model, _LANE_BASE)
    call_free_candidate(cand, [{"role": "user", "content": "ping"}], http_post=_post)

    assert len(bodies) == 1
    assert bodies[0]["reasoning"] == {"effort": "minimal"}


def test_build_candidates_requires_free_flag() -> None:
    def _get(url, *, headers, timeout):  # noqa: ANN001
        return {
            "data": [
                {"id": "paid/model", "isFree": False},
                {"id": "free/model", "isFree": True},
                {"id": "cohere/north-mini-code:free", "isFree": True},
            ]
        }

    cands = build_candidates(http_get=_get, max_candidates=60)
    ids = [c.model for c in cands]
    assert "paid/model" not in ids
    assert "free/model" in ids


def test_call_free_rejects_empty_reasoning_only_and_truncated() -> None:
    cand = FreeCandidate("lane", "m", _LANE_BASE)

    def _empty(url, *, headers, body, timeout):  # noqa: ANN001
        return 200, {
            "choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
        }

    with pytest.raises(RuntimeError, match="empty response"):
        call_free_candidate(cand, [{"role": "user", "content": "x"}], http_post=_empty)

    def _reason_only(url, *, headers, body, timeout):  # noqa: ANN001
        return 200, {
            "choices": [
                {
                    "message": {"content": "", "reasoning": "thinking..."},
                    "finish_reason": "stop",
                }
            ],
        }

    with pytest.raises(RuntimeError, match="reasoning-only"):
        call_free_candidate(cand, [{"role": "user", "content": "x"}], http_post=_reason_only)

    def _trunc(url, *, headers, body, timeout):  # noqa: ANN001
        return 200, {
            "choices": [
                {
                    "message": {"content": '{"gate_result":"wait"'},
                    "finish_reason": "length",
                }
            ],
        }

    with pytest.raises(RuntimeError, match="truncated"):
        call_free_candidate(cand, [{"role": "user", "content": "x"}], http_post=_trunc)


def test_keyboard_interrupt_propagates_from_post() -> None:
    c1 = FreeCandidate("lane", "a", _LANE_BASE)

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run_free_stage_fallback(
            messages=[{"role": "user", "content": "hi"}],
            validate=lambda _r: Ok(obj={}),
            primary_api_key="sk-PRIMARY",
            candidates=[c1],
            http_post=_post,
        )


def test_primary_api_key_never_sent_to_free_upstream() -> None:
    secret = "sk-MUST-NOT-LEAK-TO-FREE"
    seen: dict[str, Any] = {}

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        seen["headers"] = dict(headers)
        seen["body"] = body
        blob = str(headers) + str(body)
        assert secret not in blob
        return 200, {
            "id": "x",
            "model": body["model"],
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
            "usage": {},
        }

    reply = call_free_candidate(
        FreeCandidate("lane", "model-a", _LANE_BASE),
        [{"role": "user", "content": "ping"}],
        primary_api_key=secret,
        http_post=_post,
    )
    assert reply.content == "ok"
    assert "authorization" not in {k.lower() for k in seen["headers"]}
    assert seen["headers"].get("user-agent", "").startswith("PA-Agent/")
    assert seen['body']['reasoning'] == {'max_tokens': 512}


def _ok_wait_payload(model: str) -> dict[str, Any]:
    return {
        "id": "x",
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": '{"gate_result":"wait"}'},
                "finish_reason": "stop",
            }
        ],
        "usage": {},
    }


def test_rejected_reasoning_budget_degrades_to_minimal_effort() -> None:
    """A route refusing the token budget still gets the lowest effort tier."""
    bodies: list[dict[str, Any]] = []

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        bodies.append(dict(body))
        if body.get("reasoning") == {"max_tokens": 512}:
            return 400, {
                "error": {"message": "reasoning.max_tokens is not supported for this model"}
            }
        return 200, _ok_wait_payload(body["model"])

    cand = FreeCandidate(
        "lane", "poolside/laguna-xs-2.1:free", _LANE_BASE
    )
    messages = [{"role": "user", "content": "ping"}]

    reply = call_free_candidate(cand, messages, http_post=_post)
    assert reply.content
    assert bodies[-1]["reasoning"] == {"effort": "minimal"}

    # The negotiated variant is remembered, so later calls skip discovery.
    before = len(bodies)
    call_free_candidate(cand, messages, http_post=_post)
    assert len(bodies) == before + 1
    assert bodies[-1]["reasoning"] == {"effort": "minimal"}


def test_route_refusing_every_reasoning_control_is_still_called() -> None:
    """A route that rejects every control shape is called without any of them."""
    bodies: list[dict[str, Any]] = []

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        bodies.append(dict(body))
        if "reasoning" in body or "reasoning_effort" in body:
            return 400, {"error": {"message": "unknown field: reasoning"}}
        return 200, _ok_wait_payload(body["model"])

    cand = FreeCandidate(
        "lane", "model-g", _LANE_BASE
    )
    reply = call_free_candidate(cand, [{"role": "user", "content": "ping"}], http_post=_post)
    assert reply.content
    assert "reasoning" not in bodies[-1]
    assert "reasoning_effort" not in bodies[-1]


def test_wait_ok_from_validator_is_not_treated_as_error() -> None:
    c1 = FreeCandidate("lane", "good", _LANE_BASE)

    def _post(url, *, headers, body, timeout):  # noqa: ANN001
        return 200, {
            "choices": [
                {
                    "message": {"content": '{"gate_result":"wait"}'},
                    "finish_reason": "stop",
                }
            ],
        }

    outcome = run_free_stage_fallback(
        messages=[{"role": "user", "content": "hi"}],
        validate=lambda _r: Ok(obj={"gate_result": "wait"}),
        primary_api_key="sk-PRIMARY",
        candidates=[c1],
        http_post=_post,
    )
    assert isinstance(outcome, FreeStageSuccess)
    assert outcome.result.obj["gate_result"] == "wait"


# --- streaming: reasoning must reach the UI while it is produced ----------------


def test_sse_line_parser_reads_data_lines_only() -> None:
    from pa_agent.ai.spare_lane import _sse_line_to_event

    assert _sse_line_to_event('data: {"choices": []}') == {"choices": []}
    assert _sse_line_to_event("") is None
    assert _sse_line_to_event("event: ping") is None
    assert _sse_line_to_event("data: [DONE]") is None
    assert _sse_line_to_event("data: not-json") is None


def test_streaming_call_forwards_reasoning_chunks_in_order() -> None:
    seen: dict[str, Any] = {}

    def _stream(url, *, headers, body, timeout, on_event):  # noqa: ANN001
        seen["body"] = body
        seen["accept"] = headers.get("accept")
        for piece in ("想", "一", "下"):
            on_event({"choices": [{"delta": {"reasoning_content": piece}}]})
        for piece in ('{"decision"', ": 1}"):
            on_event({"choices": [{"delta": {"content": piece}}]})
        return 200, {
            "id": "stream-1",
            "model": body["model"],
            "choices": [
                {
                    "message": {
                        "content": '{"decision": 1}',
                        "reasoning_content": "想一下",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 9},
        }

    reasoning: list[str] = []
    content: list[str] = []
    cand = FreeCandidate(
        "lane", "model-f", _LANE_BASE
    )
    reply = call_free_candidate(
        cand,
        [{"role": "user", "content": "ping"}],
        stream=True,
        http_stream=_stream,
        on_reasoning_token=reasoning.append,
        on_content_token=content.append,
    )

    assert seen["body"]["stream"] is True
    assert seen["accept"] == "text/event-stream"
    assert "".join(reasoning) == "想一下"
    assert "".join(content) == '{"decision": 1}'
    assert reply.reasoning_content == "想一下"
    assert reply.content == '{"decision": 1}'
    assert reply.usage.completion_tokens == 9


def test_streaming_truncation_rejects_the_candidate() -> None:
    def _stream(url, *, headers, body, timeout, on_event):  # noqa: ANN001
        on_event({"choices": [{"delta": {"content": "半"}}]})
        return 200, {
            "choices": [
                {
                    "message": {"content": "半", "reasoning_content": ""},
                    "finish_reason": "length",
                }
            ]
        }

    cand = FreeCandidate(
        "lane", "cohere/north-mini-code:free", _LANE_BASE
    )
    with pytest.raises(RuntimeError, match="truncated"):
        call_free_candidate(
            cand,
            [{"role": "user", "content": "x"}],
            stream=True,
            http_stream=_stream,
        )


def test_streamed_answer_is_not_emitted_twice() -> None:
    seen: list[str] = []

    def _stream(url, *, headers, body, timeout, on_event):  # noqa: ANN001
        on_event({"choices": [{"delta": {"reasoning_content": "思"}}]})
        on_event({"choices": [{"delta": {"content": "答"}}]})
        return 200, {
            "choices": [
                {
                    "message": {"content": "答", "reasoning_content": "思"},
                    "finish_reason": "stop",
                }
            ]
        }

    c1 = FreeCandidate(
        "lane", "model-f", _LANE_BASE
    )
    outcome = run_free_stage_fallback(
        messages=[{"role": "user", "content": "hi"}],
        validate=lambda _r: Ok(obj={"gate_result": "wait"}),
        primary_api_key=None,
        candidates=[c1],
        http_stream=_stream,
        stream=True,
        heartbeat_seconds=0,
        on_reasoning_token=seen.append,
        on_content_token=seen.append,
    )

    assert isinstance(outcome, FreeStageSuccess)
    # Each delta once: no whole-blob replay after the call returns.
    assert seen == ["思", "答"]


def test_route_ignoring_stream_still_shows_its_answer() -> None:
    """A route that returns one JSON body despite stream=True still renders."""
    seen: list[str] = []

    def _fake(url, *, headers, body, timeout):  # noqa: ANN001
        return 200, {
            "choices": [
                {
                    "message": {"content": "答", "reasoning_content": "思"},
                    "finish_reason": "stop",
                }
            ]
        }

    c1 = FreeCandidate(
        "lane", "model-g", _LANE_BASE
    )
    outcome = run_free_stage_fallback(
        messages=[{"role": "user", "content": "hi"}],
        validate=lambda _r: Ok(obj={"gate_result": "wait"}),
        primary_api_key=None,
        candidates=[c1],
        http_post=_fake,
        stream=True,
        heartbeat_seconds=0,
        on_reasoning_token=seen.append,
        on_content_token=seen.append,
    )

    assert isinstance(outcome, FreeStageSuccess)
    assert seen == ["思", "答"]


def test_slow_candidate_announces_its_elapsed_wait() -> None:
    import time as _time

    lines: list[str] = []

    def _slow(url, *, headers, body, timeout):  # noqa: ANN001
        _time.sleep(0.3)
        return 200, {
            "choices": [
                {
                    "message": {"content": "答", "reasoning_content": ""},
                    "finish_reason": "stop",
                }
            ]
        }

    c1 = FreeCandidate(
        "lane", "model-f", _LANE_BASE
    )
    outcome = run_free_stage_fallback(
        messages=[{"role": "user", "content": "hi"}],
        validate=lambda _r: Ok(obj={"gate_result": "wait"}),
        primary_api_key=None,
        candidates=[c1],
        http_post=_slow,
        heartbeat_seconds=0.05,
        on_progress=lines.append,
    )

    assert isinstance(outcome, FreeStageSuccess)
    assert any("正在正常分析，请稍等。" in line for line in lines), lines

    # The heartbeat must stop once the call returns.
    settled = len(lines)
    _time.sleep(0.2)
    assert len(lines) == settled
