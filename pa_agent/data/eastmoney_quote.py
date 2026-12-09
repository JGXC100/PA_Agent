"""East Money push2 order-book models, ten-depth field spec, and payload parser.

Pure leaf module with zero internal ``pa_agent`` imports so both
``eastmoney_client`` and ``ashare_fallback`` can depend on it acyclically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

FREE_DEPTH_LEVELS = 5
L2_DEPTH_LEVELS = 10
DepthSource = Literal["push2_free", "push2_l2", "tencent_free", "zzshare_free"]

# Sell price/volume field pairs: (卖1)..(卖5)
_ASK_FIELD_PAIRS: tuple[tuple[str, str], ...] = (
    ("f39", "f40"),
    ("f37", "f38"),
    ("f35", "f36"),
    ("f33", "f34"),
    ("f31", "f32"),
)

# Buy price/volume field pairs: (买1)..(买5)
_BID_FIELD_PAIRS: tuple[tuple[str, str], ...] = (
    ("f19", "f20"),
    ("f17", "f18"),
    ("f15", "f16"),
    ("f13", "f14"),
    ("f11", "f12"),
)

# L2 extended depth pairs (fltt=1, 卖6..卖10 / 买6..买10)
_L2_ASK_EXTENDED: tuple[tuple[str, str], ...] = (
    ("f29", "f30"),
    ("f27", "f28"),
    ("f25", "f26"),
    ("f23", "f24"),
    ("f21", "f22"),
)
_L2_BID_EXTENDED: tuple[tuple[str, str], ...] = (
    ("f9", "f10"),
    ("f7", "f8"),
    ("f5", "f6"),
    ("f3", "f4"),
    ("f1", "f2"),
)

# Complete ten-depth ``fields`` query string expected by ``/api/qt/stock/get``
# with ``fltt=1`` (reverse-engineered from East Money vendor.js; passing a
# narrow subset causes f11-f40 to come back null).
_TEN_DEPTH_FIELD_IDS: tuple[str, ...] = (
    # L1 depth + precision/prev-close/L2 indirection headers
    "f19", "f59", "f60", "f532", "f39", "f20", "f17", "f531",
    "f18", "f15", "f16", "f13", "f14", "f11", "f12", "f40",
    "f37", "f38", "f35", "f36", "f33", "f34", "f31", "f32",
    "f530",
    # Core OHLCV + symbol metadata
    "f43", "f57", "f58", "f170", "f44", "f45", "f46", "f47", "f48",
    # L2 extended ask/bid price & volume slots (卖10..卖6, 买10..买6)
    "f21", "f23", "f25", "f27", "f29",
    "f22", "f24", "f26", "f28", "f30",
    "f1", "f3", "f5", "f7", "f9",
    "f2", "f4", "f6", "f8", "f10",
    # Depth auxiliary indicators
    "f206", "f207", "f208", "f209", "f210",
    "f211", "f212", "f213", "f214", "f215",
    "f221", "f222",
)
TEN_DEPTH_FIELDS: str = ",".join(_TEN_DEPTH_FIELD_IDS)


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    volume: int  # 手（与东财网页一致）


@dataclass
class StockOrderBook:
    code: str
    name: str
    price: float
    pct_chg: float
    open: float
    high: float
    low: float
    prev_close: float
    volume: int
    amount: float
    bids: list[OrderBookLevel] = field(default_factory=list)
    asks: list[OrderBookLevel] = field(default_factory=list)
    depth_levels: int = FREE_DEPTH_LEVELS
    depth_source: DepthSource = "push2_free"


def _to_float(raw: Any) -> float | None:
    if raw is None or raw == "-":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _to_int(raw: Any) -> int:
    val = _to_float(raw)
    if val is None:
        return 0
    return int(val)


def _infer_fltt(payload: dict[str, Any]) -> int:
    """Detect fltt=1 (分) vs fltt=2 (元)."""
    price = _to_float(payload.get("f43"))
    if price is None:
        return 2
    prev = _to_float(payload.get("f60"))
    if prev is not None and prev > 500 and price > 500:
        return 1
    if price > 500:
        return 1
    return 2


def _scale_price(val: float | None, fltt: int) -> float | None:
    if val is None:
        return None
    if fltt == 1:
        return val / 100.0
    return val


def _scale_pct(val: float | None, fltt: int) -> float:
    if val is None:
        return 0.0
    if fltt == 1:
        return val / 100.0
    return val


def _levels_from_pairs(
    payload: dict[str, Any],
    pairs: tuple[tuple[str, str], ...],
    *,
    fltt: int,
) -> list[OrderBookLevel]:
    out: list[OrderBookLevel] = []
    for px_key, vol_key in pairs:
        px = _scale_price(_to_float(payload.get(px_key)), fltt)
        vol = _to_int(payload.get(vol_key))
        if px is not None and px > 0:
            out.append(OrderBookLevel(px, vol))
    return out


def parse_order_book_payload(
    payload: dict[str, Any],
    *,
    fltt: int | None = None,
) -> StockOrderBook | None:
    """Parse ``/api/qt/stock/get`` — 五档 + 可选 L2 六~十档（f21–f30 / f1–f10）。"""
    if not payload:
        return None
    flt = fltt or _infer_fltt(payload)
    code = str(payload.get("f57") or "").strip()
    name = str(payload.get("f58") or code).strip()
    price = _scale_price(_to_float(payload.get("f43")), flt)
    if price is None:
        return None

    asks = _levels_from_pairs(payload, _ASK_FIELD_PAIRS, fltt=flt)
    bids = _levels_from_pairs(payload, _BID_FIELD_PAIRS, fltt=flt)

    l2_asks = _levels_from_pairs(payload, _L2_ASK_EXTENDED, fltt=flt)
    l2_bids = _levels_from_pairs(payload, _L2_BID_EXTENDED, fltt=flt)
    source: DepthSource
    if l2_asks or l2_bids:
        asks = asks + l2_asks
        bids = bids + l2_bids
        depth = L2_DEPTH_LEVELS
        source = "push2_l2"
    else:
        depth = FREE_DEPTH_LEVELS
        source = "push2_free"

    return StockOrderBook(
        code=code,
        name=name,
        price=price,
        pct_chg=_scale_pct(_to_float(payload.get("f170")), flt),
        open=_scale_price(_to_float(payload.get("f46")), flt) or 0.0,
        high=_scale_price(_to_float(payload.get("f44")), flt) or 0.0,
        low=_scale_price(_to_float(payload.get("f45")), flt) or 0.0,
        prev_close=_scale_price(_to_float(payload.get("f60")), flt) or 0.0,
        volume=_to_int(payload.get("f47")),
        amount=_to_float(payload.get("f48")) or 0.0,
        bids=bids,
        asks=asks,
        depth_levels=depth,
        depth_source=source,
    )
