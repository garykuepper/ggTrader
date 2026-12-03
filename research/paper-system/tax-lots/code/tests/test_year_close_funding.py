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


def test_rejects_payment_after_next_year_end_without_mutation() -> None:
    """A 2026 payment would skip the required 2025 close."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    with pytest.raises(ValueError, match="chronolog"):
        module.close_and_fund(book, 2024, 0, [], "2026-01-01", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0


def test_rejects_assessment_before_year_end_without_mutation() -> None:
    """An earlier partial-year assessment is not a December 31 close."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    book.year_end(2024, pd.Timestamp("2024-12-15"))
    events = book.events
    with pytest.raises(ValueError, match="assess"):
        module.close_and_fund(book, 2024, 0, [], "2025-01-02", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 240


def test_exact_costed_sale_funds_payment_without_negative_cash() -> None:
    """One share at $500 less 7% funds exactly $465."""
    module = importlib.import_module("year_close_funding")
    book = import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[
            {
                "symbol": "X",
                "qty": 1,
                "basis_per_share": 250,
                "acquired": "2024-06-01",
                "purchased": "2024-06-01",
                "replacement_used": False,
                "purchase_id": "X",
                "purchase_order": 1,
            }
        ],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
    )
    book.interest(1937.5, pd.Timestamp("2024-12-01"))
    book.buy("Z", 19.375, 100, pd.Timestamp("2024-12-01"))
    assert (
        module.close_and_fund(
            book,
            2024,
            465,
            [module.FundingSale("X", 1, 500, 0.07, "2025-01-02")],
            "2025-01-03",
            1,
        )
        == 465
    )
    assert book.cash == 0 and book.unpaid_tax == 0
    assert [
        (e.kind, e.date)
        for e in book.events
        if e.kind in {"tax_assessment", "funding_sale", "sell", "tax_payment"}
    ] == [
        ("tax_assessment", pd.Timestamp("2024-12-31")),
        ("funding_sale", pd.Timestamp("2025-01-02")),
        ("sell", pd.Timestamp("2025-01-02")),
        ("tax_payment", pd.Timestamp("2025-01-03")),
    ]
    assert book.verify_chain()


def test_overflowing_funding_proceeds_roll_back() -> None:
    """Finite inputs whose aggregate cash overflows cannot be committed."""
    module = importlib.import_module("year_close_funding")
    book = import_opening_history(
        TaxParams(),
        cash=1e308,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[
            {
                "symbol": "X",
                "qty": 1,
                "basis_per_share": 1,
                "acquired": "2024-06-01",
                "purchased": "2024-06-01",
                "replacement_used": False,
                "purchase_id": "X",
                "purchase_order": 1,
            }
        ],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
    )
    events = book.events
    with pytest.raises(ValueError, match="nonfinite"):
        module.close_and_fund(
            book,
            2024,
            0,
            [module.FundingSale("X", 1, 1e308, 0, "2025-01-02")],
            "2025-01-02",
            1,
        )
    assert book.events == events and book.cash == 1e308 and book.unpaid_tax == 0


def test_cash_shortfall_above_tolerance_rolls_back() -> None:
    """A real shortfall cannot be treated as floating-point roundoff."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    fills = [module.FundingSale("X", 2, 100, 0, "2025-01-02")]
    with pytest.raises(InsufficientCash):
        module.close_and_fund(book, 2024, 240, fills, "2025-01-02", 1)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0


def test_existing_year_end_assessment_and_next_december_payment() -> None:
    """A correctly dated assessment and payment by next December 31 are valid."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    fills = [
        module.FundingSale("X", 2, 100, 0, "2025-12-31"),
        module.FundingSale("Y", 1, 100, 0, "2025-12-31"),
    ]
    assert module.close_and_fund(book, 2024, 240, fills, "2025-12-31", 2) == 240
    assert book.cash == 60 and book.unpaid_tax == 0
    assert len([event for event in book.events if event.kind == "tax_assessment"]) == 1
    assert book.verify_chain()


def test_overflowing_tax_assessment_rolls_back() -> None:
    """Two finite interest credits can overflow their annual aggregate."""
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
    book.interest(1e308, pd.Timestamp("2024-12-01"))
    book.buy("X", 1, 1e308, pd.Timestamp("2024-12-01"))
    book.interest(1e308, pd.Timestamp("2024-12-02"))
    events = book.events
    with pytest.raises(ValueError, match="nonfinite"):
        module.close_and_fund(book, 2024, 0, [], "2025-01-02", 0)
    assert book.events == events and book.cash == 1e308 and book.unpaid_tax == 0


def test_missing_prior_year_assessment_rolls_back() -> None:
    """A later close cannot skip the year in which the imported history starts."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    with pytest.raises(ValueError, match="assessment"):
        module.close_and_fund(book, 2025, 0, [], "2026-01-02", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0


def test_premature_prior_year_assessment_rolls_back() -> None:
    """A partial-year assessment cannot satisfy a later close's prerequisite."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    book.year_end(2024, pd.Timestamp("2024-12-15"))
    events = book.events
    with pytest.raises(ValueError, match="assessment"):
        module.close_and_fund(book, 2025, 0, [], "2026-01-02", 0)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 240


def test_cash_roundoff_is_recorded_and_reconciles() -> None:
    """The dated correction makes cash derivable from the recorded events."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    shortfall = 5e-11
    fills = [module.FundingSale("X", 2, (240 - shortfall) / 2, 0, "2025-01-02")]
    module.close_and_fund(book, 2024, 240, fills, "2025-01-03", 1)
    corrections = [e for e in book.events if e.kind == "cash_roundoff"]
    assert len(corrections) == 1
    assert corrections[0].date == pd.Timestamp("2025-01-03")
    cash = 0.0
    for event in book.events:
        if event.kind == "opening_history":
            cash += event.payload["cash"]
        elif event.kind in {"interest", "cash_roundoff"}:
            cash += event.payload["amount"]
        elif event.kind == "buy":
            cash -= event.payload["qty"] * event.payload["price"]
        elif event.kind == "sell":
            cash += event.payload["proceeds"]
        elif event.kind == "tax_payment":
            cash -= event.payload["amount"]
    assert cash == book.cash == 0
    assert 0 < corrections[0].payload["amount"] <= module.CASH_ROUNDOFF_TOLERANCE
    assert book.verify_chain()


def test_shortfall_just_above_tolerance_rolls_back() -> None:
    """A shortage immediately outside the absolute tolerance remains unfunded."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    events = book.events
    shortfall = 1.01e-10
    fills = [module.FundingSale("X", 2, (240 - shortfall) / 2, 0, "2025-01-02")]
    with pytest.raises(InsufficientCash):
        module.close_and_fund(book, 2024, 240, fills, "2025-01-03", 1)
    assert book.events == events and book.cash == 0 and book.unpaid_tax == 0
    assert book.verify_chain()


def test_consecutive_closes_start_at_imported_history() -> None:
    """Older acquisition dates do not require assessments before import."""
    module = importlib.import_module("year_close_funding")
    book = book_with_bill()
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    assert module.close_and_fund(book, 2025, 0, [], "2026-01-02", 0) == 0
    assert [
        (e.payload["year"], e.date.year) for e in book.events if e.kind == "tax_assessment"
    ] == [
        (2024, 2024),
        (2025, 2025),
    ]
    assert book.verify_chain()
