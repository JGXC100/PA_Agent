"""Integration tests for TwoStageOrchestrator cutover to Stage Adjudicator."""
from __future__ import annotations

import copy
import json
from unittest.mock import MagicMock

from pa_agent.ai.adjudicator import StageAdjudicator
from pa_agent.ai.router import route_strategy_files
from pa_agent.app_context import make_provider_turn_formatter
from pa_agent.config.settings import (
    AIProviderSettings,
    GeneralSettings,
    Settings,
    ValidationSettings,
)
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from tests.fixtures.adjudicators import schema_test_adjudicator

from .conftest import VALID_STAGE1, VALID_STAGE2, make_reply

_NEXT_BAR_PREDICTION = {
    "direction": "bullish",
    "probabilities": {"bullish": 60, "bearish": 30, "neutral": 10},
    "reasoning": "bullish momentum continuation",
    "unpredictable": False,
    "features_used": ["stage1_diagnosis"],
}


def test_next_bar_disabled_omits_prediction_when_absent_or_unsolicited(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """enable_next_bar_prediction=False succeeds when omitted AND strips unsolicited predictions."""
    settings = Settings(general=GeneralSettings(enable_next_bar_prediction=False))

    # Case A: model omits next_bar_prediction
    s2_omitted = copy.deepcopy(VALID_STAGE2)
    s2_omitted.pop("next_bar_prediction", None)
    client_a = MagicMock()
    client_a.stream_chat.side_effect = [make_reply(VALID_STAGE1), make_reply(s2_omitted)]

    orch_a = TwoStageOrchestrator(
        client=client_a,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=schema_test_adjudicator(),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )
    record_a = orch_a.submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)
    assert record_a.exception is None
    assert record_a.stage2_decision is not None
    assert "next_bar_prediction" not in record_a.stage2_decision

    # Case B: model includes unsolicited next_bar_prediction -> stripped by StageAdjudicator
    s2_unsolicited = copy.deepcopy(VALID_STAGE2)
    s2_unsolicited["next_bar_prediction"] = copy.deepcopy(_NEXT_BAR_PREDICTION)
    client_b = MagicMock()
    client_b.stream_chat.side_effect = [make_reply(VALID_STAGE1), make_reply(s2_unsolicited)]

    orch_b = TwoStageOrchestrator(
        client=client_b,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=schema_test_adjudicator(),
        pending_writer=MagicMock(),
        exp_reader=exp_reader,
        settings=settings,
    )
    record_b = orch_b.submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)
    assert record_b.exception is None
    assert record_b.stage2_decision is not None
    assert "next_bar_prediction" not in record_b.stage2_decision


def test_next_bar_enabled_preserves_prediction(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """enable_next_bar_prediction=True validates and preserves next_bar_prediction."""
    settings = Settings(general=GeneralSettings(enable_next_bar_prediction=True))
    s2_with_pred = copy.deepcopy(VALID_STAGE2)
    s2_with_pred["next_bar_prediction"] = copy.deepcopy(_NEXT_BAR_PREDICTION)

    client = MagicMock()
    client.stream_chat.side_effect = [make_reply(VALID_STAGE1), make_reply(s2_with_pred)]

    orch = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=schema_test_adjudicator(),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=lambda _e: None)
    assert record.exception is None
    assert record.stage2_decision is not None
    assert record.stage2_decision["next_bar_prediction"]["direction"] == "bullish"


def test_stage1_rejection_persists_structured_diagnostics(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Rejected stage outcomes persist structured diagnostics on AnalysisRecord.exception."""
    bad_s1 = {k: v for k, v in VALID_STAGE1.items() if k != "cycle_position"}
    client = MagicMock()
    client.stream_chat.return_value = make_reply(bad_s1)

    adjudicator = StageAdjudicator(ValidationSettings(retry_enabled=False))
    orch = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=adjudicator,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )

    events: list[OrchestratorEvent] = []
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert OrchestratorEvent.Stage1Failed in events
    assert record.exception is not None
    assert record.exception["category"] == "b"
    assert record.exception["stage"] == "stage1"
    assert isinstance(record.exception.get("diagnostics"), list)
    assert any(
        d.get("missing") and d.get("field_path") == "cycle_position"
        for d in record.exception["diagnostics"]
    )
    pending_writer.save_partial.assert_called_once()
    assert pending_writer.save_partial.call_args[0][1] == "stage1_b"


def test_orchestrator_retry_uses_injected_mimo_turn_adapter(
    frame, pending_writer, assembler, exp_reader
) -> None:
    """Provider-aware turn adapter wired via AppContext preserves MiMo reasoning on retry."""
    settings = Settings(
        provider=AIProviderSettings(
            model="mimo-v2.5-pro",
            base_url="https://api.xiaomimimo.com/v1",
            api_key="sk-mimo-test",
        ),
        validation=ValidationSettings(
            normalization_mode="lenient",
            trace_semantic_checks=False,
            retry_enabled=True,
            retry_max=2,
        ),
    )
    adjudicator = StageAdjudicator(
        settings.validation,
        format_assistant_turn=make_provider_turn_formatter(lambda: settings.provider),
    )

    # First Stage 1 attempt fails with syntax error + reasoning; second succeeds with reasoning.
    bad_reply = make_reply({})
    bad_reply.content = "{broken json"
    bad_reply.reasoning_content = "first attempt reasoning"
    bad_reply.raw = {"content": bad_reply.content}

    good_s1 = make_reply(VALID_STAGE1)
    good_s1.reasoning_content = "second attempt reasoning"
    good_s2 = make_reply(VALID_STAGE2)
    good_s2.reasoning_content = "stage2 reasoning"

    seen_retry_messages: list[list[dict]] = []

    def _stream_chat(messages, **kwargs):
        seen_retry_messages.append(copy.deepcopy(messages))
        idx = len(seen_retry_messages) - 1
        if idx == 0:
            return bad_reply
        if idx == 1:
            return good_s1
        return good_s2

    client = MagicMock()
    client.stream_chat.side_effect = _stream_chat

    orch = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=adjudicator,
        pending_writer=pending_writer,
        exp_reader=exp_reader,
        settings=settings,
    )
    events: list[OrchestratorEvent] = []
    record = orch.submit(frame=frame, cancel_token=CancelToken(), on_event=events.append)

    assert record.exception is None
    assert OrchestratorEvent.Stage1Retry in events
    assert OrchestratorEvent.RecordSaved in events

    # Retry call (index 1) must preserve reasoning_content on the failed assistant turn.
    retry_assistant_turns = [
        m for m in seen_retry_messages[1] if m.get("role") == "assistant"
    ]
    assert len(retry_assistant_turns) == 1
    assert retry_assistant_turns[0].get("reasoning_content") == "first attempt reasoning"

    # Accepted final Stage 1 messages must preserve reasoning_content on winning assistant turn.
    assert record.stage1_messages[-1]["role"] == "assistant"
    assert record.stage1_messages[-1].get("reasoning_content") == "second attempt reasoning"
    assert json.loads(record.stage1_messages[-1]["content"])["cycle_position"] == "normal_channel"


def test_production_cutover_architectural_invariants() -> None:
    """Zero legacy imports outside the 10 legacy files; zero provider imports in adjudicator; no post-hoc pop."""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    legacy_files = {
        "pa_agent/ai/json_validator.py",
        "pa_agent/ai/stage1_normalizer.py",
        "pa_agent/ai/stage2_normalizer.py",
        "pa_agent/ai/trace_normalize.py",
        "pa_agent/ai/coherence_checks.py",
        "pa_agent/ai/trace_semantic_checks.py",
        "pa_agent/ai/retry_policy.py",
        "pa_agent/ai/retry_feedback.py",
        "pa_agent/ai/validation_messages.py",
        "pa_agent/orchestrator/validation_retry.py",
    }
    legacy_mods = {
        "pa_agent.ai.json_validator",
        "pa_agent.ai.stage1_normalizer",
        "pa_agent.ai.stage2_normalizer",
        "pa_agent.ai.trace_normalize",
        "pa_agent.ai.coherence_checks",
        "pa_agent.ai.trace_semantic_checks",
        "pa_agent.ai.retry_policy",
        "pa_agent.ai.retry_feedback",
        "pa_agent.ai.validation_messages",
        "pa_agent.orchestrator.validation_retry",
    }

    legacy_violations: list[tuple[str, int, str]] = []
    for py in sorted((repo_root / "pa_agent").rglob("*.py")):
        rel = py.relative_to(repo_root).as_posix()
        if rel in legacy_files:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8-sig"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == m or alias.name.startswith(m + ".")
                        for m in legacy_mods
                    ):
                        legacy_violations.append((rel, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == m or mod.startswith(m + ".") for m in legacy_mods):
                    legacy_violations.append((rel, node.lineno, mod))
                if (
                    mod in ("pa_agent.records.schema", "pa_agent.records")
                    and rel != "pa_agent/records/__init__.py"
                ):
                    for alias in node.names:
                        if alias.name == "ValidationError":
                            legacy_violations.append((rel, node.lineno, f"{mod}.{alias.name}"))

    assert legacy_violations == []

    provider_violations: list[tuple[str, int, str]] = []
    for py in sorted((repo_root / "pa_agent" / "ai" / "adjudicator").rglob("*.py")):
        rel = py.relative_to(repo_root).as_posix()
        tree = ast.parse(py.read_text(encoding="utf-8-sig"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(tok in alias.name for tok in ("llm_client", "mimo_compat")):
                        provider_violations.append((rel, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [a.name for a in node.names]
                if (
                    any(tok in mod for tok in ("llm_client", "mimo_compat"))
                    or "AIProviderSettings" in names
                ):
                    provider_violations.append((rel, node.lineno, f"{mod}:{names}"))

    assert provider_violations == []

    two_stage_src = (repo_root / "pa_agent" / "orchestrator" / "two_stage.py").read_text(
        encoding="utf-8"
    )
    assert 'pop("next_bar_prediction"' not in two_stage_src
    assert "pop('next_bar_prediction'" not in two_stage_src

