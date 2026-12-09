"""Qt-free post-order followup coordinator (trade logging + notifications).

Persists the trade record CSV/chart via :mod:`pa_agent.records.trade_logger`
and forwards the explicitly returned ``chart_image_path`` directly to Feishu
and (when active) PushPlus notifications, without any Qt dependencies or
directory globbing.
"""
from __future__ import annotations

import logging
from typing import Any

from pa_agent.notify import feishu_notifier, pushplus_notifier
from pa_agent.records import trade_logger
from pa_agent.records.trade_logger import TradeRecordResult

logger = logging.getLogger(__name__)

_DEFAULT_STRUCTURE_FLIP_COOLDOWN_BARS = 3


def _resolve_cooldown(settings: Any, structure_flip_cooldown_bars: int | None) -> int:
    if structure_flip_cooldown_bars is not None:
        return int(structure_flip_cooldown_bars)
    if settings is not None:
        general = getattr(settings, "general", None)
        return int(
            getattr(
                general,
                "structure_flip_cooldown_bars",
                _DEFAULT_STRUCTURE_FLIP_COOLDOWN_BARS,
            )
            or _DEFAULT_STRUCTURE_FLIP_COOLDOWN_BARS
        )
    return _DEFAULT_STRUCTURE_FLIP_COOLDOWN_BARS


def run_post_order_followup(
    *,
    decision_inner: dict[str, Any],
    stage2_full: dict[str, Any],
    stage1_diagnosis: dict[str, Any] | None,
    frame: Any,
    symbol: str,
    timeframe: str,
    decision_stance: str,
    model_name: str,
    settings: Any,
    structure_flip_cooldown_bars: int | None = None,
) -> TradeRecordResult:
    """Persist trade record artifacts and fan out post-order notifications.

    Trade-record logging failures and notification failures are isolated and
    logged so none of them crash the background worker thread.
    """
    cooldown = _resolve_cooldown(settings, structure_flip_cooldown_bars)

    saved = TradeRecordResult()
    try:
        saved = trade_logger.save_trade_record(
            decision_inner=decision_inner,
            stage2_full=stage2_full,
            stage1_diagnosis=stage1_diagnosis,
            frame=frame,
            meta_symbol=symbol,
            meta_timeframe=timeframe,
            decision_stance=decision_stance,
            model_name=model_name,
            structure_flip_cooldown_bars=cooldown,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Trade record logging failed: %s", exc)
        saved = TradeRecordResult()

    try:
        feishu_notifier.send_order_signal(
            decision_inner=decision_inner,
            stage2_full=stage2_full,
            symbol=symbol,
            timeframe=timeframe,
            chart_image_path=saved.chart_image_path,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("飞书下单信号通知失败（不影响主流程）: %s", exc)

    try:
        if pushplus_notifier.pushplus_is_active(settings):
            pushplus_notifier.send_order_signal(
                decision_inner=decision_inner,
                stage2_full=stage2_full,
                symbol=symbol,
                timeframe=timeframe,
                settings=settings,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("PushPlus 下单信号通知失败（不影响主流程）: %s", exc)

    return saved
