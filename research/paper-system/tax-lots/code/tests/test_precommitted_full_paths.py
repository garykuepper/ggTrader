"""Compare the separately committed synthetic full-path calculations."""

import pandas as pd
import pytest
from comparison_boundary import open_comparison
from tax_lots import InsufficientCash, TaxParams
from year_close_funding import FundingSale

pytestmark = pytest.mark.study


def lot(date: str, order: int) -> dict:
    """Describe one synthetic X purchase."""
    return {
        "symbol": "X",
        "qty": 1,
        "basis_per_share": 100,
        "acquired": date,
        "purchased": date,
        "replacement_used": False,
        "purchase_id": str(order),
        "purchase_order": order,
    }


def opening(lots: list[dict], cash: float = 0, history: list[dict] | None = None) -> object:
    """Open the attested synthetic comparison path."""
    return open_comparison(
        TaxParams(),
        cash=cash,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=history or [],
        no_pending_prior_washes=True,
        complete_history=True,
        zero_prior_tax_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
    )


def test_january_dividend_is_rejected_before_full_path() -> None:
    book = opening([lot("2024-06-01", 1)])
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="January"):
        book.entitle_dividend(
            "d",
            "X",
            1,
            10,
            "2024-12-02",
            "2025-01-02",
            False,
            "synthetic",
            "2024-12-02",
        )
    assert (book.events, book.cash) == before


def test_mixed_term_terminal() -> None:
    book = opening([lot("2023-01-02", 1), lot("2024-06-01", 2)])
    assert book.terminal_liquidate({"X": 150}, pd.Timestamp("2024-12-02")) == pytest.approx(280.5)
    sales = [e.payload for e in book.events if e.kind == "sell"]
    assert sorted((s["term"], s["basis"], s["gain"]) for s in sales) == [
        ("LT", 100, 50),
        ("ST", 100, 50),
    ]
    assert book.unpaid_tax == 0 and book.verify_chain()


def test_pre_window_replacement() -> None:
    book = opening(
        [lot("2024-01-02", 1)],
        80,
        [{"kind": "buy", "symbol": "X", "qty": 1, "price": 80, "date": "2024-10-20"}],
    )
    book.sell("X", 1, 70, pd.Timestamp("2024-11-05"))
    assert book.cash == 70
    assert book.terminal_liquidate({"X": 120}, pd.Timestamp("2024-12-02")) == pytest.approx(187.6)
    sales = [e.payload for e in book.events if e.kind == "sell"]
    assert [(s["basis"], s["gain"]) for s in sales] == [(100, -30), (110, 10)]
    assert book.unpaid_tax == 0 and book.verify_chain()


def test_funding_sale_gain_is_next_year() -> None:
    book = opening([lot("2024-06-01", 1)])
    book.interest(100, pd.Timestamp("2024-12-01"))
    assert (
        book.close_and_fund(
            2024, 24, [FundingSale("X", 1, 150, 0.1, "2025-01-02")], "2025-01-02", 1
        )
        == 24
    )
    assert book.cash == pytest.approx(211)
    assert book.terminal_liquidate({}, pd.Timestamp("2025-01-03")) == pytest.approx(202.6)
    assessments = [
        (e.payload["year"], e.payload["amount"]) for e in book.events if e.kind == "tax_assessment"
    ]
    assert assessments == [(2024, 24), (2025, pytest.approx(8.4))]
    sale = next(e.payload for e in book.events if e.kind == "sell")
    assert sale["gain"] == pytest.approx(35)


def test_insolvent_terminal_rolls_back() -> None:
    book = opening([lot("2024-06-01", 1)])
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("Z", 1, 100, pd.Timestamp("2024-12-01"))
    book.sell("X", 1, 0, pd.Timestamp("2024-12-02"))
    before = (book.events, book.cash)
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Z": 0}, pd.Timestamp("2024-12-03"))
    assert (book.events, book.cash) == before
    assert book.verify_chain()
