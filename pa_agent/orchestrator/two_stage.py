"""Two-stage AI analysis orchestrator.

Coordinates the full Stage 1 (diagnosis) → Stage 2 (decision) pipeline:
  1. Build Stage 1 prompt via PromptAssembler
  2. Call LLMClient and adjudicate Stage 1 JSON via ``_stage_runner``
  3. Route strategy files
  4. Load experience entries
  5. Build Stage 2 prompt (or short-circuit on Stage 1 wait/unknown gate)
  6. Call LLMClient and adjudicate Stage 2 JSON via ``_stage_runner``
  7. Persist full record

Cancel checks are performed before each stage and after each API call.
Only the configured client is ever called. A failed call (network / 429 / 402 /
401 / 403 / 5xx / other) ends the analysis; the classified error, stage and
provider error summary are recorded on the partial record.

On adjudication failure, ``StageAdjudicator`` may append a feedback user turn and
re-call the API (see ``ValidationSettings.retry_*``). Non-retryable semantic or
safety diagnostics stop immediately; Retry Cheat detection rejects unauthorized
mutations of immutable thesis fields across retries.
"""
from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from pa_agent.ai.prompt_assembler import PromptAssembler
    from pa_agent.ai.provider import LLMClient
    from pa_agent.config.settings import Settings
    from pa_agent.records.experience_reader import ExperienceReader
    from pa_agent.records.pending_writer import PendingWriter

from pa_agent.ai.adjudicator import Stage1Request, Stage2Request, StageAdjudicator, StageName
from pa_agent.ai.decision_stance import normalize_stance
from pa_agent.config.settings import ReasoningEffort
from pa_agent.data.base import KlineFrame
from pa_agent.orchestrator._stage_runner import (
    StageRunAccepted,
    StageRunCallError,
    StageRunCancelled,
    StageRunContext,
    StageRunRejected,
    StageSpec,
    accumulate_usage_calls,
    build_initial_record,
    emit_buffered_stream,
    run_stage,
)
from pa_agent.records.schema import AnalysisRecord
from pa_agent.util.mask_secret import mask_secret
from pa_agent.util.threading import CancelToken, OrchestratorEvent

logger = logging.getLogger(__name__)


class TwoStageOrchestrator:
    """Orchestrates the two-stage AI analysis pipeline.

    Parameters
    ----------
    client:
        LLMClient instance for API calls.
    assembler:
        PromptAssembler for building Stage 1 and Stage 2 message lists.
    router:
        Either the ``route_strategy_files`` function or an object with a
        ``.route()`` method.
    adjudicator:
        StageAdjudicator for adjudicating Stage 1 and Stage 2 responses.
    pending_writer:
        PendingWriter for persisting full and partial records.
    exp_reader:
        ExperienceReader for loading top-5 experience entries.
    settings:
        Optional Settings object; used for ``ai_provider`` meta and
        ``reasoning_effort`` forwarding.
    """

    def __init__(
        self,
        client: "LLMClient",
        assembler: "PromptAssembler",
        router: Any,
        adjudicator: StageAdjudicator,
        pending_writer: "PendingWriter",
        exp_reader: "ExperienceReader",
        settings: Optional["Settings"] = None,
    ) -> None:
        self._client = client
        self._assembler = assembler
        self._router = router
        self._adjudicator = adjudicator
        self._pending_writer = pending_writer
        self._exp_reader = exp_reader
        self._settings = settings

    # ── Public API ────────────────────────────────────────────────────────────

    def submit(
        self,
        frame: KlineFrame,
        cancel_token: CancelToken,
        on_event: Callable[[OrchestratorEvent], None],
        *,
        on_stage1_reasoning: Callable[[str], None] | None = None,
        on_stage1_content: Callable[[str], None] | None = None,
        on_stage2_reasoning: Callable[[str], None] | None = None,
        on_stage2_content: Callable[[str], None] | None = None,
        on_stage_prompt: Callable[[StageName, str, str], None] | None = None,
        on_stage2_files: Callable[[list[str]], None] | None = None,
        previous_record: AnalysisRecord | None = None,
        incremental_new_bar_count: int | None = None,
        kronos_summary_text: str | None = None,
        kronos_forecast: dict[str, Any] | None = None,
    ) -> AnalysisRecord:
        """Run the two-stage analysis pipeline and return an AnalysisRecord.

        The ``on_event`` callback is called synchronously at each pipeline
        milestone.  The returned record is always fully populated with
        whatever data was collected before the pipeline terminated (whether
        by success, validation failure, cancellation, or network error).

        Parameters
        ----------
        frame:
            Immutable KlineFrame snapshot to analyse.
        cancel_token:
            Token checked before each stage and after each API call.
        on_event:
            Callback invoked with OrchestratorEvent values.

        Returns
        -------
        AnalysisRecord
            Fully or partially populated record.
        """
        # ── Step 1: Build partial record & monotonic usage ledger ─────────────
        record = build_initial_record(frame, self._settings)
        if kronos_forecast is not None:
            record = record.model_copy(
                update={"kronos_forecast": copy.deepcopy(dict(kronos_forecast))}
            )
        usage_calls: list[Any] = []

        # ── Step 2: Pre-Stage-1 cancel check ─────────────────────────────────
        if cancel_token.is_set():
            self._pending_writer.save_partial(record, "user_cancelled")
            on_event(OrchestratorEvent.Cancelled)
            return record

        # ── Step 2.5: Preflight data gate (before Stage1Started) ─────────────
        from pa_agent.ai.decision_nodes import check_preflight_data

        pf = check_preflight_data(frame)
        if not pf.ok:
            record = record.model_copy(
                update={
                    "exception": {
                        "type": "insufficient_data",
                        "stage": "preflight",
                        "failed_check": pf.failed_check,
                        "message": pf.reason,
                    }
                }
            )
            self._pending_writer.save_partial(record, "insufficient_data")
            on_event(OrchestratorEvent.InsufficientData)
            return record

        # ── Step 3: Stage 1 started & prompt assembly ─────────────────────────
        on_event(OrchestratorEvent.Stage1Started)

        analysis_mode = "original"
        if self._settings is not None:
            analysis_mode = str(
                getattr(self._settings.general, "analysis_mode", "original") or "original"
            )

        if previous_record is not None and incremental_new_bar_count is not None:
            messages_s1 = self._assembler.build_incremental_stage1(
                frame,
                previous_record,
                incremental_new_bar_count,
                analysis_mode=analysis_mode,
                provider_settings=getattr(self._settings, "provider", None),
            )
        else:
            messages_s1 = self._assembler.build_stage1(frame, analysis_mode=analysis_mode)

        inc_count = int(incremental_new_bar_count or 0)
        prev_s1: dict[str, Any] | None = None
        if previous_record is not None and inc_count > 0:
            prev_s1 = previous_record.stage1_diagnosis

        thinking, effort = self._thinking_params()
        stage_ctx = StageRunContext(
            client=self._client,
            adjudicator=self._adjudicator,
            cancel_token=cancel_token,
            on_event=on_event,
            thinking=thinking,
            reasoning_effort=effort,
            settings=self._settings,
        )
        stage1_spec = StageSpec(
            stage="stage1",
            log_title="Stage 1",
            messages_field="stage1_messages",
            response_field="stage1_response",
            retry_event=OrchestratorEvent.Stage1Retry,
            failed_event=OrchestratorEvent.Stage1Failed,
            on_reasoning=on_stage1_reasoning,
            on_content=on_stage1_content,
            on_stage_prompt=on_stage_prompt,
        )
        stage1_outcome = run_stage(
            stage_ctx,
            stage1_spec,
            messages_s1,
            Stage1Request(
                kline_frame=frame,
                incremental_new_bar_count=inc_count,
                previous_stage1=prev_s1,
            ),
        )
        usage_calls.extend(stage1_outcome.usage_calls)

        if not isinstance(stage1_outcome, StageRunAccepted):
            return self._finalize_stage_termination(
                record,
                stage1_outcome,
                spec=stage1_spec,
                update={},
                usage_calls=usage_calls,
                on_event=on_event,
            )

        messages_s1 = stage1_outcome.messages
        reply_s1 = stage1_outcome.reply
        stage1_json: dict[str, Any] = stage1_outcome.payload

        # ── Step 4: Stage 1 done, route strategy files & load experience ──────
        on_event(OrchestratorEvent.Stage1Done)

        if callable(self._router) and not hasattr(self._router, "route"):
            strategy_files: list[str] = self._router(stage1_json)
        else:
            strategy_files = self._router.route(stage1_json)

        experience_entries = self._load_experience_entries(stage1_json)
        exp_loaded = [
            e.model_dump() if hasattr(e, "model_dump") else dict(e)
            for e in experience_entries
        ]
        stage1_snapshot: dict[str, Any] = {
            "stage1_messages": messages_s1,
            "stage1_response": reply_s1.raw,
            "stage1_diagnosis": stage1_json,
            "strategy_files_used": strategy_files,
            "experience_loaded": exp_loaded,
        }

        # ── Step 5: Pre-Stage-2 cancel check ─────────────────────────────────
        if cancel_token.is_set():
            record = record.model_copy(
                update={
                    **stage1_snapshot,
                    "usage_total": accumulate_usage_calls(record.usage_total, usage_calls),
                }
            )
            self._pending_writer.save_partial(record, "user_cancelled")
            on_event(OrchestratorEvent.Cancelled)
            return record

        # ── Step 6: Stage 2 started & gate short-circuit ──────────────────────
        on_event(OrchestratorEvent.Stage2Started)
        if on_stage2_files is not None:
            on_stage2_files(list(strategy_files))

        gate_result = str(stage1_json.get("gate_result", "proceed")).lower()
        if gate_result in ("wait", "unknown"):
            from pa_agent.ai.decision_tree import build_stage2_gate_wait_response

            if on_stage_prompt is not None:
                on_stage_prompt("stage2", "", "（阶段一闸门未通过，跳过阶段二模型调用）")
            short_msg = (
                f"阶段一 gate_result={gate_result}，程序已短路生成阶段二结果，"
                "未向模型发起请求。\n"
            )
            emit_buffered_stream(short_msg, on_stage2_content)

            stage2_json = build_stage2_gate_wait_response(stage1_json)
            on_event(OrchestratorEvent.Stage2Done)
            logger.info(
                "next_bar_prediction direction=null probs=null/null/null unpredictable=true "
                "(gate short-circuit)"
            )
            record = record.model_copy(
                update={
                    **stage1_snapshot,
                    "stage2_messages": [],
                    "stage2_response": None,
                    "stage2_decision": stage2_json,
                    "usage_total": accumulate_usage_calls(record.usage_total, usage_calls),
                    "exception": None,
                }
            )
            self._pending_writer.save_full(record)
            on_event(OrchestratorEvent.RecordSaved)
            return record

        # ── Step 7: Build Stage 2 messages & run Stage 2 ──────────────────────
        enable_next_bar = bool(
            getattr(getattr(self._settings, "general", None), "enable_next_bar_prediction", False)
        )
        flip_cooldown = int(
            getattr(
                getattr(self._settings, "general", None),
                "structure_flip_cooldown_bars",
                3,
            )
            or 3
        )
        messages_s2 = self._assembler.build_stage2_continuation(
            frame=frame,
            stage1_messages=messages_s1,
            stage1_reply_content=reply_s1.content,
            stage1_json=stage1_json,
            strategy_files=strategy_files,
            experience_entries=experience_entries,
            decision_stance=record.meta.decision_stance,
            previous_record=previous_record,
            enable_next_bar_prediction=enable_next_bar,
            provider_settings=getattr(self._settings, "provider", None),
            structure_flip_cooldown_bars=flip_cooldown,
            kronos_summary_text=kronos_summary_text,
        )

        stage2_spec = StageSpec(
            stage="stage2",
            log_title="Stage 2",
            messages_field="stage2_messages",
            response_field="stage2_response",
            retry_event=OrchestratorEvent.Stage2Retry,
            failed_event=OrchestratorEvent.Stage2Failed,
            on_reasoning=on_stage2_reasoning,
            on_content=on_stage2_content,
            on_stage_prompt=on_stage_prompt,
        )
        stage2_outcome = run_stage(
            stage_ctx,
            stage2_spec,
            messages_s2,
            Stage2Request(
                stage1_diagnosis=stage1_json,
                kline_frame=frame,
                decision_stance=normalize_stance(record.meta.decision_stance),
                include_next_bar_prediction=enable_next_bar,
                previous_record=previous_record,
                structure_flip_cooldown_bars=flip_cooldown,
            ),
        )
        usage_calls.extend(stage2_outcome.usage_calls)

        if not isinstance(stage2_outcome, StageRunAccepted):
            return self._finalize_stage_termination(
                record,
                stage2_outcome,
                spec=stage2_spec,
                update=stage1_snapshot,
                usage_calls=usage_calls,
                on_event=on_event,
            )

        messages_s2 = stage2_outcome.messages
        reply_s2 = stage2_outcome.reply
        stage2_json = stage2_outcome.payload

        # ── Step 8: Stage 2 done, log predictions & persist full record ───────
        on_event(OrchestratorEvent.Stage2Done)
        self._log_predictions(stage2_json, enable_next_bar=enable_next_bar)

        record = record.model_copy(
            update={
                **stage1_snapshot,
                "stage2_messages": messages_s2,
                "stage2_response": reply_s2.raw,
                "stage2_decision": stage2_json,
                "usage_total": accumulate_usage_calls(record.usage_total, usage_calls),
                "exception": None,
            }
        )
        self._pending_writer.save_full(record)
        on_event(OrchestratorEvent.RecordSaved)
        return record

    def persist_program_error(
        self,
        frame: KlineFrame,
        exc: Exception,
        *,
        kronos_forecast: dict[str, Any] | None = None,
    ) -> AnalysisRecord | None:
        """Persist a minimal partial record when an unexpected error escapes ``submit()``.

        Returns the persisted ``AnalysisRecord`` on success, or ``None`` if
        building or writing the partial record fails.
        """
        try:
            record = build_initial_record(frame, self._settings)
            message = str(exc)
            api_key = str(getattr(getattr(self._settings, "provider", None), "api_key", "") or "")
            if api_key:
                message = message.replace(api_key, mask_secret(api_key))
            update_fields: dict[str, Any] = {
                "exception": {
                    "type": "program_error",
                    "stage": "unknown",
                    "message": message,
                }
            }
            if kronos_forecast is not None:
                update_fields["kronos_forecast"] = copy.deepcopy(dict(kronos_forecast))
            record = record.model_copy(update=update_fields)
            self._pending_writer.save_partial(record, "program_error")
            return record
        except Exception as save_exc:  # noqa: BLE001
            logger.warning("Failed to persist program_error record: %s", save_exc)
            return None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _thinking_params(self) -> tuple[bool, ReasoningEffort]:
        """Return (thinking, reasoning_effort) from the configured provider."""
        p = getattr(self._settings, "provider", None)
        if p is None:
            return True, "low"
        return p.thinking, p.reasoning_effort

    def _load_experience_entries(self, stage1_json: dict[str, Any]) -> list[Any]:
        """Load experience entries matching Stage 1 context according to settings."""
        cycle_position: str = stage1_json.get("cycle_position", "unknown")
        direction = str(stage1_json.get("direction", "") or "")
        patterns = stage1_json.get("detected_patterns") or []
        prompt_cfg = getattr(self._settings, "prompt", None) if self._settings else None
        max_exp = getattr(prompt_cfg, "experience_max_entries", 0) if prompt_cfg else 0
        max_chars = (
            getattr(prompt_cfg, "experience_max_chars_per_entry", 400) if prompt_cfg else 400
        )
        if max_exp <= 0:
            return []
        if hasattr(self._exp_reader, "read_for_stage2"):
            return self._exp_reader.read_for_stage2(
                cycle_position,
                direction=direction,
                patterns=patterns,
                max_entries=max_exp,
                max_chars_per_entry=max_chars,
            )
        return self._exp_reader.read_top5(cycle_position)[:max_exp]

    def _finalize_stage_termination(
        self,
        record: AnalysisRecord,
        outcome: StageRunCallError | StageRunCancelled | StageRunRejected,
        *,
        spec: StageSpec,
        update: dict[str, Any],
        usage_calls: list[Any],
        on_event: Callable[[OrchestratorEvent], None],
    ) -> AnalysisRecord:
        """Persist a partial record and emit the terminal event for a non-accepted stage."""
        usage_total = accumulate_usage_calls(record.usage_total, usage_calls)

        if isinstance(outcome, StageRunCancelled):
            partial = record.model_copy(
                update={
                    **update,
                    spec.messages_field: outcome.messages,
                    spec.response_field: outcome.reply.raw,
                    "usage_total": usage_total,
                }
            )
            self._pending_writer.save_partial(partial, "user_cancelled")
            on_event(OrchestratorEvent.Cancelled)
            return partial

        if isinstance(outcome, StageRunCallError):
            partial = record.model_copy(
                update={
                    **update,
                    spec.messages_field: outcome.messages,
                    "usage_total": usage_total,
                    "exception": outcome.error_fields,
                }
            )
            self._pending_writer.save_partial(partial, outcome.error_fields["type"])
            on_event(spec.failed_event)
            return partial

        partial = record.model_copy(
            update={
                **update,
                spec.messages_field: outcome.messages,
                spec.response_field: outcome.reply.raw if outcome.reply is not None else {},
                "usage_total": usage_total,
                "exception": outcome.rejected.to_record_exception(),
            }
        )
        self._pending_writer.save_partial(partial, outcome.rejected.partial_record_reason)
        on_event(spec.failed_event)
        return partial

    @staticmethod
    def _log_predictions(stage2_json: dict[str, Any], *, enable_next_bar: bool) -> None:
        """Emit structured info logs for next-bar and next-cycle predictions."""
        pred = stage2_json if isinstance(stage2_json, dict) else {}
        nb_pred = pred.get("next_bar_prediction")
        if not enable_next_bar:
            logger.info("next_bar_prediction omitted (feature disabled)")
        elif isinstance(nb_pred, dict):
            if nb_pred.get("unpredictable"):
                logger.info(
                    "next_bar_prediction direction=null probs=null/null/null unpredictable=true"
                )
            else:
                probs = nb_pred.get("probabilities") or {}
                logger.info(
                    "next_bar_prediction direction=%s probs=%s/%s/%s unpredictable=false",
                    nb_pred.get("direction"),
                    probs.get("bullish"),
                    probs.get("bearish"),
                    probs.get("neutral"),
                )
        elif enable_next_bar:
            logger.info("next_bar_prediction absent from stage2 response")

        nc_pred = pred.get("next_cycle_prediction")
        if isinstance(nc_pred, dict):
            if nc_pred.get("unpredictable"):
                logger.info("next_cycle_prediction cycle=null unpredictable=true")
            else:
                logger.info(
                    "next_cycle_prediction cycle=%s direction=%s unpredictable=false",
                    nc_pred.get("cycle"),
                    nc_pred.get("direction"),
                )
        else:
            logger.info("next_cycle_prediction absent from stage2 response")
