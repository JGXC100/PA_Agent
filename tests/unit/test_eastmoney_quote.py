"""Unit tests for the pure leaf ``pa_agent.data.eastmoney_quote`` module."""
from __future__ import annotations

import pytest

from pa_agent.data.eastmoney_quote import (
    FREE_DEPTH_LEVELS,
    L2_DEPTH_LEVELS,
    OrderBookLevel,
    StockOrderBook,
    TEN_DEPTH_FIELDS,
    parse_order_book_payload,
)

EXPECTED_TEN_DEPTH_FIELDS = (
    "f19,f59,f60,f532,f39,f20,f17,f531,f18,f15,f16,f13,f14,f11,f12,f40,"
    "f37,f38,f35,f36,f33,f34,f31,f32,f530,f43,f57,f58,f170,f44,f45,f46,"
    "f47,f48,f21,f23,f25,f27,f29,f22,f24,f26,f28,f30,f1,f3,f5,f7,f9,f2,"
    "f4,f6,f8,f10,f206,f207,f208,f209,f210,f211,f212,f213,f214,f215,f221,f222"
)


def test_ten_depth_fields_matches_legacy_vendor_spec() -> None:
    fields = TEN_DEPTH_FIELDS.split(",")
    assert TEN_DEPTH_FIELDS == EXPECTED_TEN_DEPTH_FIELDS
    assert len(fields) == 66
    assert len(set(fields)) == len(fields)


def test_parse_order_book_fltt2_free_five_levels() -> None:
    payload = {
        "f57": "000001",
        "f58": "平安银行",
        "f43": 11.25,
        "f170": 1.35,
        "f46": 11.10,
        "f44": 11.40,
        "f45": 11.05,
        "f60": 11.10,
        "f47": 123456,
        "f48": 138800000.0,
        "f39": 11.26, "f40": 100,
        "f37": 11.27, "f38": 200,
        "f19": 11.25, "f20": 150,
        "f17": 11.24, "f18": 250,
        "f29": "-", "f30": "-",
        "f9": "-", "f10": "-",
    }
    book = parse_order_book_payload(payload, fltt=2)
    assert isinstance(book, StockOrderBook)
    assert book.code == "000001"
    assert book.name == "平安银行"
    assert book.price == pytest.approx(11.25)
    assert book.pct_chg == pytest.approx(1.35)
    assert book.open == pytest.approx(11.10)
    assert book.high == pytest.approx(11.40)
    assert book.low == pytest.approx(11.05)
    assert book.prev_close == pytest.approx(11.10)
    assert book.volume == 123456
    assert book.amount == pytest.approx(138800000.0)
    assert book.asks == [OrderBookLevel(11.26, 100), OrderBookLevel(11.27, 200)]
    assert book.bids == [OrderBookLevel(11.25, 150), OrderBookLevel(11.24, 250)]
    assert book.depth_levels == FREE_DEPTH_LEVELS
    assert book.depth_source == "push2_free"


def test_parse_order_book_fltt1_with_l2_ten_levels_and_auto_infer() -> None:
    payload = {
        "f57": "600519",
        "f58": "贵州茅台",
        "f43": 150000,
        "f170": -250,
        "f46": 151000,
        "f44": 152000,
        "f45": 149500,
        "f60": 153846,
        "f47": 25000,
        "f48": 3.75e9,
        "f39": 150100, "f40": 10,
        "f19": 149900, "f20": 12,
        "f29": 150600, "f30": 3,
        "f9": 149400, "f10": 5,
    }
    # fltt=None auto-infers fltt=1 (cents) from high raw integers
    book = parse_order_book_payload(payload)
    assert book is not None
    assert book.price == pytest.approx(1500.0)
    assert book.pct_chg == pytest.approx(-2.50)
    assert book.prev_close == pytest.approx(1538.46)
    assert book.asks == [OrderBookLevel(1501.0, 10), OrderBookLevel(1506.0, 3)]
    assert book.bids == [OrderBookLevel(1499.0, 12), OrderBookLevel(1494.0, 5)]
    assert book.depth_levels == L2_DEPTH_LEVELS
    assert book.depth_source == "push2_l2"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"f57": "000001", "f43": "-"},
        {"f57": "000001", "f43": None},
        {"f57": "000001", "f43": "bad"},
    ],
)
def test_parse_order_book_returns_none_on_empty_or_invalid_price(
    payload: dict,
) -> None:
    assert parse_order_book_payload(payload) is None
