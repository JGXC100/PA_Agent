"""Integration test: stage 2 with order_type=不下单 and stray prices sanitizes prices to None."""
from __future__ import annotations

import copy
from unittest.mock import MagicMock

from pa_agent.ai.router import route_strategy_files
from pa_agent.orchestrator.two_stage import TwoStageOrchestrator
from pa_agent.util.threading import CancelToken, OrchestratorEvent
from tests.fixtures.adjudicators import schema_test_adjudicator

from .conftest import VALID_STAGE1, VALID_STAGE2, make_reply


def test_no_order_with_non_null_price_sanitized_in_stage2(
    frame, pending_writer, assembler, exp_reader,
) -> None:
    bad_s2 = copy.deepcopy(VALID_STAGE2)
    bad_s2["decision"]["order_type"] = "不下单"
    bad_s2["decision"]["entry_price"] = 0

    client = MagicMock()
    client.stream_chat.side_effect = [
        make_reply(VALID_STAGE1),
        make_reply(bad_s2),
    ]

    orchestrator = TwoStageOrchestrator(
        client=client,
        assembler=assembler,
        router=route_strategy_files,
        adjudicator=schema_test_adjudicator(),
        pending_writer=pending_writer,
        exp_reader=exp_reader,
    )

    events: list[OrchestratorEvent] = []
    record = orchestrator.submit(
        frame=frame,
        cancel_token=CancelToken(),
        on_event=events.append,
    )

    assert OrchestratorEvent.Stage2Done in events
    assert OrchestratorEvent.RecordSaved in events
    assert record.stage2_decision is not None
    decision = record.stage2_decision["decision"]
    assert decision["order_type"] == "不下单"
    assert decision["order_direction"] is None
    assert decision["entry_price"] is None
    assert decision["stop_loss_price"] is None
    assert decision["take_profit_price"] is None
    assert decision["take_profit_price_2"] is None
    pending_writer.save_full.assert_called_once()
