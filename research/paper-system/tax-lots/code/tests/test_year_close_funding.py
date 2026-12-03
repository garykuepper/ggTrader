"""Exercise the synthetic chronological close and explicit funding fills."""

import importlib
import importlib.util

import pandas as pd
import pytest
from opening_history import import_opening_history
from tax_lots import InsufficientCash, TaxParams

pytestmark = pytest.mark.study


def book_with_bill() -> object:
    """Create the hand-calculated two-asset example."""
    lots = [
        {
            "symbol": symbol,
            "qty": qty,
            "basis_per_share": 50,
            "acquired": "2024-06-01",
            "purchased": "2024-06-01",
            "replacement_used": False,
            "purchase_id": symbol,
            "purchase_order": order,
        }
        for symbol, qty, order in [("X", 2, 1), ("Y", 1, 2)]
    ]
    book = import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
    )
    book.interest(1000, pd.Timestamp("2024-12-01"))
    book.buy("Z", 10, 100, pd.Timestamp("2024-12-01"))
    return book


def test_close_before_january_funding_and_follow_on_tax() -> None:
    """Net sale proceeds fund the old bill and gains belong to the new year."""
    assert importlib.util.find_spec("year_close_funding") is not None
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    fills = [
        module.FundingSale("X", 2, 100, 0.1, "2025-01-02"),
        module.FundingSale("Y", 1, 100, 0.1, "2025-01-02"),
    ]
    assert module.close_and_fund(book, 2024, 240, fills, "2025-01-02", 2) == 240
    assert book.cash == pytest.approx(30)
    assert book.unpaid_tax == pytest.approx(0)
    events = book.events
    assert [e.kind for e in events].index("tax_assessment") < [e.kind for e in events].index("sell")
    assert [(e.payload["symbol"], e.payload["gain"]) for e in events if e.kind == "sell"] == [
        ("X", 80),
        ("Y", 40),
    ]
    opening = {
        e.payload["lot_id"]: e.payload["purchase_id"] for e in events if e.kind == "opening_lot"
    }
    assert [opening[e.payload["lot_id"]] for e in events if e.kind == "sell"] == ["X", "Y"]
    assert book.year_end(2025, pd.Timestamp("2025-12-31")) == pytest.approx(28.8)
    assert book.verify_chain()


def test_failure_keeps_close_and_all_sales_atomic() -> None:
    """Cash shortfall and nonconvergence cannot leave partially sold lots."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    fills = [module.FundingSale("X", 2, 100, 0.1, "2025-01-02")]
    with pytest.raises(InsufficientCash):
        module.close_and_fund(book, 2024, 240, fills, "2025-01-02", 1)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0
    with pytest.raises(ValueError, match="limit"):
        module.close_and_fund(book, 2024, 240, fills, "2025-01-02", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0


def test_rejects_close_after_new_year_action_and_missing_shares() -> None:
    """A late close or an unavailable asset cannot mutate the book."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    book.interest(1, pd.Timestamp("2025-01-01"))
    events = book.events
    with pytest.raises(ValueError, match="chronolog"):
        module.close_and_fund(book, 2024, 240, [], "2025-01-02", 0)
    assert book.events == events
    book = book_with_bill()
    events = book.events
    with pytest.raises(ValueError, match="insufficient holdings"):
        module.close_and_fund(
            book, 2024, 240, [module.FundingSale("NONE", 1, 100, 0, "2025-01-02")], "2025-01-02", 1
        )
    assert book.events == events


def test_no_cash_or_shares_fails_without_closing() -> None:
    """A $24 assessment cannot be paid after the only asset is lost."""
    module = importlib.import_module("year_close_funding")
    book = import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
    )
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("X", 1, 100, pd.Timestamp("2024-12-01"))
    book.sell("X", 1, 0, pd.Timestamp("2024-12-02"))
    events = book.events
    with pytest.raises(InsufficientCash):
        module.close_and_fund(book, 2024, 24, [], "2025-01-02", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0
    assert book.verify_chain()


def test_january_dividend_follows_close_and_is_taxed_in_new_year() -> None:
    """A January dividend is excluded from the already closed previous year."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    fills = [
        module.FundingSale("X", 2, 100, 0.1, "2025-01-02"),
        module.FundingSale("Y", 1, 100, 0.1, "2025-01-02"),
    ]
    module.close_and_fund(book, 2024, 240, fills, "2025-01-02", 2)
    book.dividend("Z", 1, pd.Timestamp("2025-01-03"), True)
    assert book.year_end(2024, pd.Timestamp("2025-01-03")) == 240
    assert book.year_end(2025, pd.Timestamp("2025-12-31")) == pytest.approx(30.3)
    assert book.cash == pytest.approx(40)
    assert book.verify_chain()


@pytest.mark.parametrize("date", ["2024-12-31", "2025-01-04"])
def test_sale_outside_funding_window_rejected(date: str) -> None:
    """Funding fills must occur after close and no later than payment."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    with pytest.raises(ValueError, match="chronology"):
        module.close_and_fund(
            book, 2024, 240, [module.FundingSale("X", 1, 100, 0, date)], "2025-01-02", 1
        )
    assert book.events == events
