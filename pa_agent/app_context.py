"""Application context wiring shared resources without global singletons."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


def make_provider_turn_formatter(
    get_provider: Callable[[], Any],
) -> Callable[[str, str], dict[str, Any]]:
    """Build an assistant-turn formatter that dynamically tracks active provider settings."""
    from pa_agent.ai.provider import format_assistant_turn

    def _format_turn(content: str, reasoning_content: str) -> dict[str, Any]:
        return format_assistant_turn(get_provider(), content, reasoning_content)

    return _format_turn


@dataclass(slots=True)
class AppContext:
    """Carries shared resources to GUI widgets and orchestrators."""

    settings: Any = None
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("pa_agent"))
    event_bus: Any = None

    # Data layer
    data_source: Any = None       # DataSource implementation

    # AI / orchestration layer
    client: Any = None            # LLMClient
    assembler: Any = None         # PromptAssembler
    router: Any = None            # route_strategy_files callable
    adjudicator: Any = None       # StageAdjudicator
    pending_writer: Any = None    # PendingWriter
    exp_reader: Any = None        # ExperienceReader
    ledger: Any = None            # SessionTokenLedger

    def _build_adjudicator(self, validation_settings: Any) -> Any:
        from pa_agent.ai.adjudicator import StageAdjudicator

        return StageAdjudicator(
            validation_settings,
            format_assistant_turn=make_provider_turn_formatter(
                lambda: getattr(self.settings, "provider", None)
            ),
        )

    def apply_settings(self, settings: Any) -> None:
        """Synchronize long-lived runtime components with updated Settings."""
        from pa_agent.ai.provider import LLMClient
        from pa_agent.ai.session_ledger import SessionTokenLedger
        from pa_agent.data.kline_adjust import apply_kline_adjust_from_settings
        from pa_agent.util.logging import update_api_key

        if self.ledger is not None:
            SessionTokenLedger.validate_limits(
                context_window=settings.provider.context_window,
                warn_pct=settings.general.context_warning_threshold_pct,
            )

        new_client = LLMClient(settings.provider, logger_=self.logger)
        new_adjudicator = (
            self._build_adjudicator(settings.validation)
            if self.adjudicator is not None
            else None
        )

        self.settings = settings
        apply_kline_adjust_from_settings(settings)
        update_api_key(settings.provider.api_key)
        self.client = new_client

        if self.pending_writer is not None:
            self.pending_writer.set_api_key(settings.provider.api_key)
        if self.ledger is not None:
            self.ledger.update_limits(
                context_window=settings.provider.context_window,
                warn_pct=settings.general.context_warning_threshold_pct,
            )
        if self.assembler is not None:
            self.assembler.set_prompt_settings(settings.prompt)
        if new_adjudicator is not None:
            self.adjudicator = new_adjudicator

    @classmethod
    def bootstrap(cls) -> "AppContext":
        """Wire all real components and return a fully initialised AppContext."""
        from pa_agent.config.paths import (
            SETTINGS_JSON_PATH,
            RECORDS_PENDING_DIR,
            EXPERIENCE_DIR,
            PROMPT_DIR,
        )
        from pa_agent.config.settings import load_settings
        from pa_agent.util.logging import configure_logging
        from pa_agent.util.event_bus import EventBus
        from pa_agent.data.factory import create_data_source, normalize_data_source_kind
        from pa_agent.ai.provider import LLMClient
        from pa_agent.ai.prompt_assembler import PromptAssembler
        from pa_agent.ai.router import route_strategy_files
        from pa_agent.ai.session_ledger import SessionTokenLedger
        from pa_agent.records.pending_writer import PendingWriter
        from pa_agent.records.experience_reader import ExperienceReader

        # ── Settings ──────────────────────────────────────────────────────────
        settings = load_settings(SETTINGS_JSON_PATH)

        # ── Logging (with API key masking) ────────────────────────────────────
        configure_logging(api_key=settings.provider.api_key)

        app_logger = logging.getLogger("pa_agent")

        # ── Event bus ─────────────────────────────────────────────────────────
        event_bus = EventBus()

        # ── Data layer ────────────────────────────────────────────────────────
        from pa_agent.data.kline_adjust import apply_kline_adjust_from_settings

        apply_kline_adjust_from_settings(settings)
        ds_kind = normalize_data_source_kind(
            getattr(settings.general, "last_data_source", "mt5")
        )
        data_source = create_data_source(ds_kind)

        # Subscribe to the last-used symbol/timeframe from settings
        try:
            data_source.connect()
            if ds_kind == "tradingview":
                from pa_agent.data.tradingview import TradingViewSource

                if isinstance(data_source, TradingViewSource):
                    # Use saved exchange setting, default to auto (empty).
                    saved_exchange = getattr(settings.general, 'last_tradingview_exchange', '') or ''
                    data_source.set_exchange(saved_exchange)
            data_source.subscribe(
                settings.general.last_symbol,
                settings.general.last_timeframe,
            )
            app_logger.info(
                "Data source %s subscribed to %s %s",
                ds_kind,
                settings.general.last_symbol,
                settings.general.last_timeframe,
            )
        except Exception as exc:  # noqa: BLE001
            app_logger.warning("Initial data source subscription failed: %s", exc)

        # ── AI client ─────────────────────────────────────────────────────────
        client = LLMClient(settings.provider, logger_=app_logger)

        # ── Prompt assembler ──────────────────────────────────────────────────
        exp_reader = ExperienceReader(experience_dir=EXPERIENCE_DIR, logger=app_logger)
        assembler = PromptAssembler(
            prompt_dir=PROMPT_DIR,
            experience_reader=exp_reader,
            prompt_settings=settings.prompt,
        )

        # ── Router ────────────────────────────────────────────────────────────
        router = route_strategy_files

        # ── Pending writer ────────────────────────────────────────────────────
        pending_writer = PendingWriter(
            pending_dir=RECORDS_PENDING_DIR,
            event_bus=event_bus,
            api_key=settings.provider.api_key,
        )

        # ── Session ledger ────────────────────────────────────────────────────
        ledger = SessionTokenLedger(
            context_window=settings.provider.context_window,
            warn_pct=settings.general.context_warning_threshold_pct,
        )

        ctx = cls(
            settings=settings,
            logger=app_logger,
            event_bus=event_bus,
            data_source=data_source,
            client=client,
            assembler=assembler,
            router=router,
            pending_writer=pending_writer,
            exp_reader=exp_reader,
            ledger=ledger,
        )
        ctx.adjudicator = ctx._build_adjudicator(settings.validation)
        return ctx
