"""Protect decision ordering around daily close marks."""

import pytest

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.research_accounting_caller import DurableCaller

pytestmark = pytest.mark.study


def test_trade_after_close_mark_requires_later_date_and_survives_replay(tmp_path):
    """A close mark cannot be observed before a same-day trade."""
    state, path = tmp_path / "caller.json", tmp_path / "book.json"
    caller = DurableCaller.create(
        state,
        path,
        journal,
        {"cash": 100, "source_pin": "s1"},
        {"version": 1, "events": []},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    mark = caller.transact(
        "mark",
        {
            "kind": "mark",
            "inputs": {
                "prices": {"X": 110},
                "day": "2025-01-05",
                "source_pin": "s1",
            },
        },
    )
    audited = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-01-05", "source_pin": "s1"}}
    )
    assert audited["mark"] == mark["mark"]
    assert DurableCaller(state, journal).read() == audited
    sale = {
        "kind": "fill",
        "inputs": {
            "side": "sell",
            "symbol": "X",
            "qty": 1,
            "price": 110,
            "day": "2025-01-05",
            "source_pin": "s1",
        },
    }
    with pytest.raises(ValueError, match="mark"):
        caller.transact("sale", sale)
    assert DurableCaller(state, journal).read() == audited
    sale["inputs"]["day"] = "2025-01-06"
    assert caller.transact("sale", sale)["cash"] == 110
