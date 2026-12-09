"""End-to-end seam tests for AppContext.apply_settings() and runtime component updates."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import pa_agent.util.logging as logging_module
from pa_agent.ai.adjudicator import (
    RetrySession,
    Stage1Request,
    StageAccepted,
    StageAdjudicator,
    StageRejected,
)
from pa_agent.ai.pattern_routing import STAGE1_DETECTED_PATTERNS_GUIDE
from pa_agent.ai.prompt_assembler import (
    COMMON_SYSTEM_PROMPT_TXT_FILES,
    STAGE1_TASK_PROMPT_TXT_FILES,
    PromptAssembler,
)
from pa_agent.ai.provider import AIUsage, LLMClient
from pa_agent.ai.session_ledger import SessionTokenLedger
from pa_agent.app_context import AppContext
from pa_agent.config.settings import (
    AIProviderSettings,
    GeneralSettings,
    PromptSettings,
    Settings,
    ValidationSettings,
)
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.data.kline_adjust import get_kline_adjust, set_kline_adjust
from pa_agent.records.pending_writer import PendingWriter
from pa_agent.records.schema import AnalysisRecord, RecordMeta
from pa_agent.util.mask_secret import mask_secret
from tests.fixtures.ai_payloads import VALID_STAGE1


def _make_record_with_secret(secret: str, *, timestamp_iso: str = "2026-05-18T14:00:00+08:00") -> AnalysisRecord:
    meta = RecordMeta(
        timestamp_local_iso=timestamp_iso,
        timestamp_local_ms=1_700_000_000_000,
        symbol="XAUUSD",
        timeframe="1h",
        bar_count=50,
        ai_provider={"note": f"key={secret}"},
    )
    return AnalysisRecord(
        meta=meta,
        kline_data=[],
        htf_text=f"htf header {secret}",
        stage1_messages=[{"role": "user", "content": f"Authorization: Bearer {secret}"}],
        stage1_response=None,
        stage1_diagnosis=None,
        stage2_messages=[],
        stage2_response=None,
        stage2_decision=None,
        strategy_files_used=[],
        experience_loaded=[],
        exception={"type": "api_error", "message": f"failed with {secret}"},
        usage_total={"prompt_tokens": 0, "completion_tokens": 0},
    )


def _detach_logging_handlers() -> None:
    for name in ("", "urllib3", "openai", "httpx"):
        lg = logging.getLogger(name)
        for handler in list(lg.handlers):
            try:
                handler.flush()
            except ValueError:
                pass
            try:
                handler.close()
            except ValueError:
                pass
            lg.removeHandler(handler)


@pytest.fixture
def isolated_logging_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    log_file = tmp_path / "pa_agent.log"
    monkeypatch.setattr(logging_module, "LOG_FILE_PATH", log_file)
    _detach_logging_handlers()
    yield log_file
    _detach_logging_handlers()


def test_apply_settings_updates_pending_writer_and_log_masking_for_new_api_key(
    tmp_path: Path,
    isolated_logging_file: Path,
) -> None:
    """After starting with an empty/old key, apply_settings redacts the NEW key on disk and in logs."""
    initial_settings = Settings(
        provider=AIProviderSettings(
            model="deepseek-reasoner",
            base_url="https://api.deepseek.com/v1",
            api_key="",
        )
    )
    logging_module.configure_logging(api_key=initial_settings.provider.api_key)

    pending_dir = tmp_path / "pending"
    writer = PendingWriter(pending_dir=pending_dir, api_key=initial_settings.provider.api_key)
    ctx = AppContext(settings=initial_settings, pending_writer=writer)

    new_key = "sk-runtime-rotated-secret-987654"
    new_settings = Settings(
        provider=AIProviderSettings(
            model="deepseek-reasoner",
            base_url="https://api.deepseek.com/v1",
            api_key=new_key,
        )
    )
    ctx.apply_settings(new_settings)

    # 1. save_full redacts the new key on disk.
    full_path = writer.save_full(
        _make_record_with_secret(new_key, timestamp_iso="2026-05-18T14:00:01+08:00")
    )
    full_text = full_path.read_text(encoding="utf-8")
    assert new_key not in full_text
    assert mask_secret(new_key) in full_text

    # 2. save_partial redacts the new key on disk.
    partial_path = writer.save_partial(
        _make_record_with_secret(new_key, timestamp_iso="2026-05-18T14:00:02+08:00"),
        reason="timeout",
    )
    partial_text = partial_path.read_text(encoding="utf-8")
    assert new_key not in partial_text
    assert mask_secret(new_key) in partial_text

    # 3. Logging MaskingFormatter redacts the new key.
    logging.getLogger("pa_agent.ai.provider").error("request failed key=%s", new_key)
    for handler in logging.getLogger().handlers:
        handler.flush()
    log_text = isolated_logging_file.read_text(encoding="utf-8")
    assert new_key not in log_text
    assert mask_secret(new_key) in log_text

    # 4. Rotating again to a second key redacts the rotated key on disk and in logs.
    rotated_key = "sk-second-rotated-secret-112233"
    ctx.apply_settings(
        Settings(
            provider=AIProviderSettings(
                model="deepseek-reasoner",
                base_url="https://api.deepseek.com/v1",
                api_key=rotated_key,
            )
        )
    )
    rotated_path = writer.save_full(
        _make_record_with_secret(rotated_key, timestamp_iso="2026-05-18T14:00:03+08:00")
    )
    rotated_text = rotated_path.read_text(encoding="utf-8")
    assert rotated_key not in rotated_text
    assert mask_secret(rotated_key) in rotated_text

    logging.getLogger("pa_agent.ai.provider").error("second failure key=%s", rotated_key)
    for handler in logging.getLogger().handlers:
        handler.flush()
    log_text_after = isolated_logging_file.read_text(encoding="utf-8")
    assert rotated_key not in log_text_after
    assert mask_secret(rotated_key) in log_text_after


def test_apply_settings_updates_session_ledger_preserves_tokens_and_rearms_thresholds() -> None:
    """apply_settings updates ledger limits, preserves session totals, and re-arms threshold alerts."""
    initial_settings = Settings(
        provider=AIProviderSettings(context_window=1000),
        general=GeneralSettings(context_warning_threshold_pct=80.0),
    )
    ledger = SessionTokenLedger(
        context_window=initial_settings.provider.context_window,
        warn_pct=initial_settings.general.context_warning_threshold_pct,
    )
    ctx = AppContext(settings=initial_settings, ledger=ledger)

    threshold_events: list[str] = []
    updated_events: list[dict] = []
    ledger.threshold_crossed.connect(lambda level, _data: threshold_events.append(level))
    ledger.updated.connect(updated_events.append)

    ledger.add(AIUsage(prompt_tokens=700, cached_prompt_tokens=100, completion_tokens=150, total_tokens=850))
    assert threshold_events == ["yellow"]

    new_settings = Settings(
        provider=AIProviderSettings(context_window=2000),
        general=GeneralSettings(context_warning_threshold_pct=75.0),
    )
    updated_events.clear()
    ctx.apply_settings(new_settings)

    # Counters preserved and breakdown updated immediately.
    bd = ledger.breakdown()
    assert bd["total_input"] == 700
    assert bd["total_cached_input"] == 100
    assert bd["total_output"] == 150
    assert bd["context_used"] == 850
    assert bd["context_window"] == 2000
    assert bd["context_pct"] == 42.5
    assert updated_events == [bd]

    # Threshold re-armed because 850 / 2000 (42.5%) < 75.0%; crossing 75% fires yellow again.
    ledger.add(AIUsage(prompt_tokens=700, completion_tokens=0, total_tokens=700))  # 1550 / 2000 = 77.5%
    assert threshold_events == ["yellow", "yellow"]


def _make_kline_frame(n: int = 10) -> KlineFrame:
    base_ts = 1_700_000_000
    bars = tuple(
        KlineBar(
            seq=i + 1,
            ts_open=float(base_ts - i * 3600),
            open=2600.0 + i,
            high=2610.0 + i,
            low=2590.0 + i,
            close=2605.0 + i,
            volume=1000.0,
            closed=True,
        )
        for i in range(n)
    )
    indicators = IndicatorBundle(
        ema20=tuple(2600.0 + i for i in range(n)),
        atr14=tuple(5.0 for _ in range(n)),
    )
    return KlineFrame(
        symbol="XAUUSD",
        timeframe="1h",
        bars=bars,
        indicators=indicators,
        snapshot_ts_local_ms=1_700_000_000_000,
    )


def _make_prompt_dir(tmp_path: Path) -> Path:
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for name in (*COMMON_SYSTEM_PROMPT_TXT_FILES, *STAGE1_TASK_PROMPT_TXT_FILES):
        (prompt_dir / name).write_text(f"stub {name}", encoding="utf-8")
    return prompt_dir


def test_apply_settings_refreshes_client_assembler_adjudicator_and_kline_adjust(
    tmp_path: Path,
) -> None:
    """Replacing Settings synchronizes LLMClient, PromptAssembler, StageAdjudicator, and kline_adjust."""
    prev_adjust = get_kline_adjust()
    try:
        initial_settings = Settings(
            provider=AIProviderSettings(
                model="deepseek-reasoner",
                base_url="https://api.deepseek.com/v1",
                api_key="sk-old-1111111111",
            ),
            general=GeneralSettings(kline_adjust="qfq"),
            prompt=PromptSettings(stage1_inject_pattern_briefs=True),
            validation=ValidationSettings(retry_enabled=False, retry_max=0),
        )
        old_client = LLMClient(initial_settings.provider)
        assembler = PromptAssembler(
            prompt_dir=_make_prompt_dir(tmp_path),
            prompt_settings=initial_settings.prompt,
        )
        old_adjudicator = StageAdjudicator(initial_settings.validation)

        ctx = AppContext(
            settings=initial_settings,
            client=old_client,
            assembler=assembler,
            adjudicator=old_adjudicator,
        )

        frame = _make_kline_frame()
        # Before apply_settings: pattern briefs injected; adjudicator does not retry.
        stage1_before = ctx.assembler.build_stage1(frame)
        assert STAGE1_DETECTED_PATTERNS_GUIDE in stage1_before[1]["content"]

        bad_reply = SimpleNamespace(
            content="{not valid json",
            reasoning_content="bad thought",
            raw={"content": "{not valid json"},
            usage=AIUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        good_reply = SimpleNamespace(
            content=json.dumps(VALID_STAGE1, ensure_ascii=False),
            reasoning_content="mimo step-by-step thought",
            raw={"content": "ok"},
            usage=AIUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        base_messages = [{"role": "user", "content": "diagnose"}]

        calls_before = 0

        def _call_before(_msgs):
            nonlocal calls_before
            calls_before += 1
            return good_reply

        rejected_before = ctx.adjudicator.adjudicate(
            bad_reply,
            Stage1Request(),
            retry=RetrySession(messages=base_messages, call_model=_call_before),
        )
        assert isinstance(rejected_before, StageRejected)
        assert calls_before == 0

        # Apply replaced Settings with MiMo provider, disabled pattern briefs, retry enabled, and hfq.
        new_settings = Settings(
            provider=AIProviderSettings(
                model="mimo-v2.5-pro",
                base_url="https://api.xiaomimimo.com/v1",
                api_key="sk-new-2222222222",
            ),
            general=GeneralSettings(kline_adjust="hfq"),
            prompt=PromptSettings(stage1_inject_pattern_briefs=False),
            validation=ValidationSettings(retry_enabled=True, retry_max=2),
        )
        ctx.apply_settings(new_settings)

        # 1. Settings & kline_adjust updated.
        assert ctx.settings is new_settings
        assert get_kline_adjust() == "hfq"

        # 2. Client rebuilt as LLMClient bound to new MiMo Provider Profile.
        assert type(ctx.client) is LLMClient
        assert ctx.client is not old_client
        assert ctx.client.profile.provider_id == "mimo"

        # 3. Assembler reflects toggled PromptSettings in observable Stage 1 prompt.
        stage1_after = ctx.assembler.build_stage1(frame)
        assert STAGE1_DETECTED_PATTERNS_GUIDE not in stage1_after[1]["content"]

        # 4. Adjudicator rebuilt with new ValidationSettings (retries now execute)
        #    and dynamic MiMo/B.AI assistant-turn formatting.
        assert isinstance(ctx.adjudicator, StageAdjudicator)
        assert ctx.adjudicator is not old_adjudicator

        calls_after = 0

        def _call_after(_msgs):
            nonlocal calls_after
            calls_after += 1
            return good_reply

        accepted_mimo = ctx.adjudicator.adjudicate(
            bad_reply,
            Stage1Request(),
            retry=RetrySession(messages=base_messages, call_model=_call_after),
        )
        assert isinstance(accepted_mimo, StageAccepted)
        assert calls_after == 1
        assert accepted_mimo.messages[-1]["role"] == "assistant"
        assert accepted_mimo.messages[-1].get("reasoning_content") == "mimo step-by-step thought"

        # Switching to non-MiMo via apply_settings omits reasoning_content on assistant turns.
        ctx.apply_settings(
            Settings(
                provider=AIProviderSettings(
                    model="deepseek-reasoner",
                    base_url="https://api.deepseek.com/v1",
                    api_key="sk-ds-3333333333",
                ),
                general=GeneralSettings(kline_adjust="none"),
                prompt=PromptSettings(stage1_inject_pattern_briefs=True),
                validation=ValidationSettings(retry_enabled=True, retry_max=1),
            )
        )
        assert get_kline_adjust() == "none"
        assert ctx.client.profile.provider_id == "deepseek"
        assert STAGE1_DETECTED_PATTERNS_GUIDE in ctx.assembler.build_stage1(frame)[1]["content"]
        outcome_ds = ctx.adjudicator.adjudicate(
            good_reply,
            Stage1Request(),
            retry=RetrySession(messages=base_messages, call_model=lambda _m: good_reply),
        )
        assert isinstance(outcome_ds, StageAccepted)
        assert "reasoning_content" not in outcome_ds.messages[-1]

        # Dynamic turn formatter reacts even to subsequent in-place B.AI provider mutation.
        ctx.settings.provider.model = "deepseek-v4-flash"
        ctx.settings.provider.base_url = "https://api.b.ai/v1"
        outcome_bai = ctx.adjudicator.adjudicate(
            good_reply,
            Stage1Request(),
            retry=RetrySession(messages=base_messages, call_model=lambda _m: good_reply),
        )
        assert isinstance(outcome_bai, StageAccepted)
        assert outcome_bai.messages[-1].get("reasoning_content") == "mimo step-by-step thought"
    finally:
        set_kline_adjust(prev_adjust)


def test_apply_settings_handles_partially_populated_app_context() -> None:
    """AppContext() with None optional components applies settings cleanly without error."""
    prev_adjust = get_kline_adjust()
    try:
        ctx = AppContext()
        new_settings = Settings(
            provider=AIProviderSettings(
                model="deepseek-reasoner",
                base_url="https://api.deepseek.com/v1",
                api_key="sk-partial-ctx-44444444",
            ),
            general=GeneralSettings(kline_adjust="hfq"),
        )
        ctx.apply_settings(new_settings)

        assert ctx.settings is new_settings
        assert type(ctx.client) is LLMClient
        assert ctx.client.profile.provider_id == "deepseek"
        assert ctx.pending_writer is None
        assert ctx.ledger is None
        assert ctx.assembler is None
        assert ctx.adjudicator is None
        assert get_kline_adjust() == "hfq"
    finally:
        set_kline_adjust(prev_adjust)


def test_apply_settings_is_atomic_on_invalid_ledger_context_window() -> None:
    """Invalid context_window raises ValueError without mutating ctx.settings or ctx.client."""
    initial_settings = Settings(
        provider=AIProviderSettings(
            model="deepseek-reasoner",
            base_url="https://api.deepseek.com/v1",
            context_window=1000,
        ),
        general=GeneralSettings(context_warning_threshold_pct=80.0),
    )
    initial_client = LLMClient(initial_settings.provider)
    ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
    ctx = AppContext(settings=initial_settings, client=initial_client, ledger=ledger)

    bad_settings = Settings(
        provider=AIProviderSettings(
            model="mimo-v2.5-pro",
            base_url="https://api.xiaomimimo.com/v1",
            context_window=0,
        ),
    )

    with pytest.raises(ValueError, match="context_window must be positive"):
        ctx.apply_settings(bad_settings)

    assert ctx.settings is initial_settings
    assert ctx.client is initial_client
    assert ledger.breakdown()["context_window"] == 1000


def test_apply_settings_is_atomic_on_invalid_warn_pct(tmp_path: Path) -> None:
    """Invalid warn_pct raises ValueError without mutating settings, client, pending_writer, ledger, or kline_adjust."""
    prev_adjust = get_kline_adjust()
    set_kline_adjust("qfq")
    try:
        old_key = "sk-old-atomic-secret-111111"
        new_key = "sk-new-atomic-secret-999999"
        initial_settings = Settings(
            provider=AIProviderSettings(
                model="deepseek-reasoner",
                base_url="https://api.deepseek.com/v1",
                api_key=old_key,
                context_window=1000,
            ),
            general=GeneralSettings(
                context_warning_threshold_pct=80.0,
                kline_adjust="qfq",
            ),
            validation=ValidationSettings(retry_enabled=False, retry_max=0),
        )
        initial_client = LLMClient(initial_settings.provider)
        pending_writer = PendingWriter(pending_dir=tmp_path / "pending", api_key=old_key)
        ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
        initial_adjudicator = StageAdjudicator(initial_settings.validation)
        ctx = AppContext(
            settings=initial_settings,
            client=initial_client,
            pending_writer=pending_writer,
            ledger=ledger,
            adjudicator=initial_adjudicator,
        )

        bad_general = GeneralSettings.model_construct(
            context_warning_threshold_pct="not-a-number",
            kline_adjust="hfq",
        )
        bad_settings = Settings.model_construct(
            provider=AIProviderSettings(
                model="mimo-v2.5-pro",
                base_url="https://api.xiaomimimo.com/v1",
                api_key=new_key,
                context_window=2000,
            ),
            general=bad_general,
            prompt=PromptSettings(),
            validation=ValidationSettings(retry_enabled=True, retry_max=2),
        )

        with pytest.raises(ValueError):
            ctx.apply_settings(bad_settings)

        assert ctx.settings is initial_settings
        assert ctx.client is initial_client
        assert ctx.adjudicator is initial_adjudicator
        assert get_kline_adjust() == "qfq"
        assert ledger.breakdown()["context_window"] == 1000

        # PendingWriter still redacts the old key (not switched to new_key).
        saved_old = pending_writer.save_full(
            _make_record_with_secret(old_key, timestamp_iso="2026-05-18T14:01:00+08:00")
        ).read_text(encoding="utf-8")
        assert old_key not in saved_old
        assert mask_secret(old_key) in saved_old

        saved_new = pending_writer.save_full(
            _make_record_with_secret(new_key, timestamp_iso="2026-05-18T14:01:01+08:00")
        ).read_text(encoding="utf-8")
        assert new_key in saved_new
    finally:
        set_kline_adjust(prev_adjust)


def test_apply_settings_is_atomic_when_adjudicator_construction_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If StageAdjudicator construction fails, no AppContext component or global state is mutated."""
    import pa_agent.ai.adjudicator as adjudicator_mod

    prev_adjust = get_kline_adjust()
    set_kline_adjust("qfq")
    try:
        old_key = "sk-adj-old-secret-111111"
        new_key = "sk-adj-new-secret-999999"
        initial_settings = Settings(
            provider=AIProviderSettings(
                model="deepseek-reasoner",
                base_url="https://api.deepseek.com/v1",
                api_key=old_key,
                context_window=1000,
            ),
            general=GeneralSettings(
                context_warning_threshold_pct=80.0,
                kline_adjust="qfq",
            ),
            prompt=PromptSettings(stage1_inject_pattern_briefs=True),
            validation=ValidationSettings(retry_enabled=False, retry_max=0),
        )
        initial_client = LLMClient(initial_settings.provider)
        pending_writer = PendingWriter(pending_dir=tmp_path / "pending", api_key=old_key)
        ledger = SessionTokenLedger(context_window=1000, warn_pct=80.0)
        assembler = PromptAssembler(
            prompt_dir=_make_prompt_dir(tmp_path),
            prompt_settings=initial_settings.prompt,
        )
        initial_adjudicator = StageAdjudicator(initial_settings.validation)
        ctx = AppContext(
            settings=initial_settings,
            client=initial_client,
            pending_writer=pending_writer,
            ledger=ledger,
            assembler=assembler,
            adjudicator=initial_adjudicator,
        )

        def _failing_adjudicator(*_args, **_kwargs):
            raise RuntimeError("adjudicator init failed")

        monkeypatch.setattr(adjudicator_mod, "StageAdjudicator", _failing_adjudicator)

        new_settings = Settings(
            provider=AIProviderSettings(
                model="mimo-v2.5-pro",
                base_url="https://api.xiaomimimo.com/v1",
                api_key=new_key,
                context_window=2000,
            ),
            general=GeneralSettings(
                context_warning_threshold_pct=75.0,
                kline_adjust="hfq",
            ),
            prompt=PromptSettings(stage1_inject_pattern_briefs=False),
            validation=ValidationSettings(retry_enabled=True, retry_max=2),
        )

        with pytest.raises(RuntimeError, match="adjudicator init failed"):
            ctx.apply_settings(new_settings)

        assert ctx.settings is initial_settings
        assert ctx.client is initial_client
        assert ctx.adjudicator is initial_adjudicator
        assert get_kline_adjust() == "qfq"
        assert ledger.breakdown()["context_window"] == 1000
        assert STAGE1_DETECTED_PATTERNS_GUIDE in assembler.build_stage1(_make_kline_frame())[1]["content"]

        saved_old = pending_writer.save_full(
            _make_record_with_secret(old_key, timestamp_iso="2026-05-18T14:02:00+08:00")
        ).read_text(encoding="utf-8")
        assert old_key not in saved_old
        assert mask_secret(old_key) in saved_old
    finally:
        set_kline_adjust(prev_adjust)


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_debug_widget_set_api_key_redacts_existing_and_subsequent_turns(qapp) -> None:
    """DebugWidget.set_api_key immediately re-renders displayed turns and redacts future turns."""
    from PyQt6.QtWidgets import QTextEdit

    from pa_agent.gui.debug_widget import DebugWidget

    widget = DebugWidget(api_key="")
    try:
        # Calling set_api_key on an empty widget is a clean no-op.
        widget.set_api_key("sk-unused-initial-000000")
        widget.set_api_key("")

        first_key = "sk-debug-live-secret-987654"
        widget.add_turn(
            {
                "label": "Stage1",
                "system_prompt": f"sys header key={first_key}",
                "user_prompt": f"user prompt key={first_key}",
                "raw_response": {"body": f"Bearer {first_key}"},
                "validation_info": f"error with {first_key}",
            }
        )

        # Before updating API key, the plaintext key is visible in the text edits.
        before_texts = [edit.toPlainText() for edit in widget.findChildren(QTextEdit)]
        assert any(first_key in text for text in before_texts)

        # Updating via public set_api_key immediately re-renders the selected turn with redaction.
        widget.set_api_key(first_key)
        after_texts = [edit.toPlainText() for edit in widget.findChildren(QTextEdit)]
        assert len(after_texts) == 4
        for text in after_texts:
            assert first_key not in text
            assert mask_secret(first_key) in text
        bundle = widget.build_debug_bundle()
        assert first_key not in bundle
        assert mask_secret(first_key) in bundle

        # Rotating to a second key redacts newly added turns as well.
        rotated_key = "sk-debug-rotated-secret-112233"
        widget.set_api_key(rotated_key)
        widget.add_turn(
            {
                "label": "Stage2",
                "system_prompt": f"stage2 {rotated_key}",
                "user_prompt": f"prompt {rotated_key}",
                "raw_response": {"error": rotated_key},
                "validation_info": f"diag {rotated_key}",
            }
        )
        rotated_texts = [edit.toPlainText() for edit in widget.findChildren(QTextEdit)]
        for text in rotated_texts:
            assert rotated_key not in text
            assert mask_secret(rotated_key) in text
        rotated_bundle = widget.build_debug_bundle()
        assert rotated_key not in rotated_bundle
        assert mask_secret(rotated_key) in rotated_bundle
    finally:
        widget.close()


def test_debug_widget_export_turn_json_redacts_active_api_key(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exporting a turn's JSON via DebugWidget redacts the active API key updated via set_api_key."""
    from unittest.mock import patch

    from PyQt6.QtWidgets import QMessageBox, QPushButton

    import pa_agent.gui.debug_widget as debug_mod

    monkeypatch.setattr(debug_mod, "RECORDS_PENDING_DIR", tmp_path)

    active_key = "sk-export-live-secret-556677"
    widget = debug_mod.DebugWidget(api_key="")
    try:
        widget.add_turn(
            {
                "label": "Stage1",
                "system_prompt": f"sys header key={active_key}",
                "user_prompt": f"user prompt key={active_key}",
                "raw_response": {"headers": {"Authorization": f"Bearer {active_key}"}},
                "validation_info": f"error with {active_key}",
            }
        )
        widget.set_api_key(active_key)

        export_btn = next(
            (b for b in widget.findChildren(QPushButton) if b.text() == "导出本轮 JSON"),
            None,
        )
        assert export_btn is not None

        with patch.object(QMessageBox, "information") as mock_info:
            export_btn.click()

        mock_info.assert_called_once()
        exported_path = tmp_path / "Stage1.debug-0.json"
        assert exported_path.exists()
        raw_text = exported_path.read_text(encoding="utf-8")
        assert active_key not in raw_text
        assert mask_secret(active_key) in raw_text

        parsed = json.loads(raw_text)
        assert parsed["label"] == "Stage1"
        assert mask_secret(active_key) in parsed["system_prompt"]
        assert mask_secret(active_key) in parsed["raw_response"]["headers"]["Authorization"]
    finally:
        widget.close()


def test_main_window_ai_settings_save_syncs_pending_writer_ledger_and_debug_widget(
    qapp,
    tmp_path: Path,
) -> None:
    """Saving AI Model settings via MainWindow syncs LLMClient, PendingWriter, ledger, and DebugWidget."""
    from unittest.mock import patch

    from PyQt6.QtWidgets import QDialog, QTextEdit

    from pa_agent.gui.debug_widget import DebugWidget
    from pa_agent.gui.main_window import MainWindow

    prev_adjust = get_kline_adjust()
    initial_settings = Settings(
        provider=AIProviderSettings(
            model="deepseek-reasoner",
            base_url="https://api.deepseek.com/v1",
            api_key="",
            context_window=64_000,
        )
    )
    initial_client = LLMClient(initial_settings.provider)
    pending_writer = PendingWriter(
        pending_dir=tmp_path / "pending",
        api_key=initial_settings.provider.api_key,
    )
    ledger = SessionTokenLedger(
        context_window=initial_settings.provider.context_window,
        warn_pct=initial_settings.general.context_warning_threshold_pct,
    )
    ctx = AppContext(
        settings=initial_settings,
        client=initial_client,
        pending_writer=pending_writer,
        ledger=ledger,
    )

    new_key = "sk-ai-save-live-secret-987654"

    class _AcceptedAIDialog:
        def __init__(self, settings: Settings, parent=None) -> None:
            self._target_settings = settings

        def focus_api_key_field(self) -> None:
            pass

        def exec(self) -> int:
            self._target_settings.provider.model = "mimo-v2.5-pro"
            self._target_settings.provider.base_url = "https://api.xiaomimimo.com/v1"
            self._target_settings.provider.api_key = new_key
            self._target_settings.provider.context_window = 200_000
            return int(QDialog.DialogCode.Accepted)

    window = MainWindow(ctx)
    try:
        debug_widget = window.findChild(DebugWidget)
        assert debug_widget is not None
        debug_widget.add_turn(
            {
                "label": "Stage1",
                "system_prompt": f"sys key={new_key}",
                "user_prompt": f"user key={new_key}",
                "raw_response": {"body": f"Bearer {new_key}"},
                "validation_info": f"err {new_key}",
            }
        )

        ai_model_action = next(
            (a for a in window.menuBar().actions() if a.text() == "AI 模型设置"),
            None,
        )
        assert ai_model_action is not None

        with patch(
            "pa_agent.gui.ai_model_settings_dialog.AIModelSettingsDialog",
            _AcceptedAIDialog,
        ):
            ai_model_action.trigger()

        # 1. ctx.client rebuilt for the saved provider.
        assert type(ctx.client) is LLMClient
        assert ctx.client is not initial_client
        assert ctx.client.profile.provider_id == "mimo"

        # 2. PendingWriter redacts the newly saved API key on disk.
        saved_path = pending_writer.save_full(
            _make_record_with_secret(new_key, timestamp_iso="2026-05-18T14:03:00+08:00")
        )
        saved_text = saved_path.read_text(encoding="utf-8")
        assert new_key not in saved_text
        assert mask_secret(new_key) in saved_text

        # 3. SessionTokenLedger context_window updated live.
        assert ledger.breakdown()["context_window"] == 200_000

        # 4. DebugWidget immediately redacts the newly saved API key.
        displayed_texts = [
            edit.toPlainText() for edit in debug_widget.findChildren(QTextEdit)
        ]
        assert len(displayed_texts) == 4
        for text in displayed_texts:
            assert new_key not in text
            assert mask_secret(new_key) in text
    finally:
        window.close()
        set_kline_adjust(prev_adjust)


def test_main_window_general_settings_save_applies_settings_to_ledger_kline_adjust_and_debug_widget(
    qapp,
) -> None:
    """Saving General settings via MainWindow syncs ledger warn_pct, kline_adjust, and DebugWidget masking."""
    from unittest.mock import patch

    from PyQt6.QtWidgets import QDialog, QTextEdit

    from pa_agent.gui.debug_widget import DebugWidget
    from pa_agent.gui.main_window import MainWindow

    prev_adjust = get_kline_adjust()
    set_kline_adjust("qfq")
    initial_settings = Settings(
        provider=AIProviderSettings(context_window=1000, api_key=""),
        general=GeneralSettings(
            context_warning_threshold_pct=80.0,
            kline_adjust="qfq",
        ),
    )
    ledger = SessionTokenLedger(
        context_window=initial_settings.provider.context_window,
        warn_pct=initial_settings.general.context_warning_threshold_pct,
    )
    crossed: list[str] = []
    ledger.threshold_crossed.connect(lambda level, _bd: crossed.append(level))

    # Cross the initial 80% warning threshold (850 / 1000 = 85%).
    ledger.add(AIUsage(prompt_tokens=850, completion_tokens=0, total_tokens=850))
    assert crossed == ["yellow"]

    ctx = AppContext(settings=initial_settings, ledger=ledger)
    synced_key = "sk-general-sync-secret-778899"

    class _AcceptedGeneralDialog:
        def __init__(self, settings: Settings, parent=None) -> None:
            self._target_settings = settings

        def set_decision_flow_play_handler(self, handler) -> None:
            pass

        def exec(self) -> int:
            self._target_settings.provider.api_key = synced_key
            self._target_settings.general.context_warning_threshold_pct = 90.0
            self._target_settings.general.kline_adjust = "hfq"
            return int(QDialog.DialogCode.Accepted)

    window = MainWindow(ctx)
    try:
        debug_widget = window.findChild(DebugWidget)
        assert debug_widget is not None
        debug_widget.add_turn(
            {
                "label": "Stage1",
                "system_prompt": f"sys key={synced_key}",
                "user_prompt": f"user key={synced_key}",
                "raw_response": {"body": f"Bearer {synced_key}"},
                "validation_info": f"err {synced_key}",
            }
        )

        general_action = next(
            (a for a in window.menuBar().actions() if a.text() == "其他通用设置"),
            None,
        )
        assert general_action is not None

        with patch(
            "pa_agent.gui.general_settings_dialog.GeneralSettingsDialog",
            _AcceptedGeneralDialog,
        ):
            general_action.trigger()

        assert get_kline_adjust() == "hfq"

        # Raising warn_pct to 90% re-armed the yellow warning (85% < 90%);
        # crossing 90% (910 / 1000 = 91%) fires yellow again.
        ledger.add(AIUsage(prompt_tokens=60, completion_tokens=0, total_tokens=60))
        assert crossed == ["yellow", "yellow"]

        # DebugWidget masking is also synced on General settings save.
        displayed_texts = [
            edit.toPlainText() for edit in debug_widget.findChildren(QTextEdit)
        ]
        assert len(displayed_texts) == 4
        for text in displayed_texts:
            assert synced_key not in text
            assert mask_secret(synced_key) in text
    finally:
        window.close()
        set_kline_adjust(prev_adjust)


def test_main_window_has_no_direct_debug_api_key_writes_or_manual_llm_client_builds() -> None:
    """Static AST guard: MainWindow never mutates _debug_widget._api_key or builds LLMClient directly."""
    import ast

    main_window_path = (
        Path(__file__).resolve().parents[2] / "pa_agent" / "gui" / "main_window.py"
    )
    tree = ast.parse(main_window_path.read_text(encoding="utf-8"))

    direct_api_key_writes: list[int] = []
    manual_llm_client_calls: list[int] = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "_api_key"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            direct_api_key_writes.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "LLMClient":
                manual_llm_client_calls.append(node.lineno)
            elif isinstance(func, ast.Attribute) and func.attr == "LLMClient":
                manual_llm_client_calls.append(node.lineno)

    assert direct_api_key_writes == [], (
        f"Direct ._api_key writes found in main_window.py at lines {direct_api_key_writes}"
    )
    assert manual_llm_client_calls == [], (
        f"Manual LLMClient() calls found in main_window.py at lines {manual_llm_client_calls}"
    )


def test_deleted_dead_gui_modules_and_symbols_are_absent_repo_wide() -> None:
    """Dead GUI modules/symbols stay deleted from disk, package exports, dark.qss, and all Python imports."""
    import ast

    import pa_agent.gui as gui_pkg
    import pa_agent.gui.widgets as widgets_pkg

    repo_root = Path(__file__).resolve().parents[2]
    deleted_files = (
        repo_root / "pa_agent" / "gui" / "settings_dialog.py",
        repo_root / "pa_agent" / "gui" / "conversation_widget.py",
        repo_root / "pa_agent" / "gui" / "widgets" / "ai_turn_card.py",
        repo_root / "pa_agent" / "gui" / "widgets" / "model_selector.py",
    )
    for path in deleted_files:
        assert not path.exists(), f"Deleted GUI module reappeared: {path}"

    dead_modules = {
        "pa_agent.gui.settings_dialog",
        "pa_agent.gui.conversation_widget",
        "pa_agent.gui.widgets.ai_turn_card",
        "pa_agent.gui.widgets.model_selector",
    }
    dead_module_basenames = {
        "settings_dialog",
        "conversation_widget",
        "ai_turn_card",
        "model_selector",
    }
    dead_symbols = {
        "SettingsDialog",
        "ConversationWidget",
        "AITurnCard",
        "ChatBubble",
        "ModelSelector",
    }

    for pkg in (gui_pkg, widgets_pkg):
        exported = set(getattr(pkg, "__all__", ()))
        for sym in dead_symbols:
            assert sym not in exported, f"{sym} still in {pkg.__name__}.__all__"
            assert not hasattr(pkg, sym), f"{sym} still accessible on {pkg.__name__}"

    dark_qss = (repo_root / "pa_agent" / "gui" / "theme" / "dark.qss").read_text(encoding="utf-8")
    for token in ("aiTurnCard", *dead_symbols, *dead_module_basenames):
        assert token not in dark_qss, f"Orphaned QSS token {token!r} found in dark.qss"

    import_violations: list[tuple[str, int, str]] = []
    for root_dir in (repo_root / "pa_agent", repo_root / "tests"):
        for py in sorted(root_dir.rglob("*.py")):
            rel = py.relative_to(repo_root).as_posix()
            tree = ast.parse(py.read_text(encoding="utf-8-sig"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in dead_modules:
                            import_violations.append((rel, node.lineno, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod in dead_modules:
                        import_violations.append((rel, node.lineno, mod))
                    for alias in node.names:
                        if alias.name in dead_symbols or (
                            mod in {"pa_agent.gui", "pa_agent.gui.widgets"}
                            and alias.name in dead_module_basenames
                        ):
                            import_violations.append((rel, node.lineno, f"{mod}.{alias.name}"))

    assert import_violations == [], f"Dead GUI imports found: {import_violations}"
