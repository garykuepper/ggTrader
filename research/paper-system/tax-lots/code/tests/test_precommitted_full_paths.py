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
    openings = {
        e.payload["purchase_id"]: e.payload["lot_id"]
        for e in book.events
        if e.kind == "opening_lot"
    }
    by_id = {s["lot_id"]: s for s in sales}
    assert (by_id[openings["1"]]["term"], by_id[openings["1"]]["qty"]) == ("LT", 1)
    assert (by_id[openings["2"]]["term"], by_id[openings["2"]]["qty"]) == ("ST", 1)
    assert [e.payload["amount"] for e in book.events if e.kind == "tax_assessment"] == [19.5]
    assert [e.payload["amount"] for e in book.events if e.kind == "tax_payment"] == [19.5]
    assert book.unpaid_tax == 0 and book.verify_chain()


def test_pre_window_replacement() -> None:
    book = opening(
        [lot("2024-01-02", 1)],
        80,
        [{"kind": "buy", "symbol": "X", "qty": 1, "price": 80, "date": "2024-10-20"}],
    )
    book.sell("X", 1, 70, pd.Timestamp("2024-11-05"))
    assert book.cash == 70
    purchase = next(
        e for e in book.events if e.kind == "buy" and e.date == pd.Timestamp("2024-10-20")
    )
    adjustment = next(e for e in book.events if e.kind == "wash_adjustment")
    assert adjustment.payload["replacement_lot_id"] == purchase.payload["lot_id"]
    assert (adjustment.payload["disallowed"], adjustment.payload["basis_per_share"]) == (30, 110)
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
    actions = [
        (e.kind, str(e.date.date()))
        for e in book.events
        if e.kind in {"tax_assessment", "funding_sale", "sell", "tax_payment"}
    ]
    assert actions == [
        ("tax_assessment", "2024-12-31"),
        ("funding_sale", "2025-01-02"),
        ("sell", "2025-01-02"),
        ("tax_payment", "2025-01-02"),
        ("tax_assessment", "2025-01-03"),
        ("tax_payment", "2025-01-03"),
    ]


def test_insolvent_terminal_rolls_back() -> None:
    book = opening([lot("2024-06-01", 1)])
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("Z", 1, 100, pd.Timestamp("2024-12-01"))
    book.sell("X", 1, 0, pd.Timestamp("2024-12-02"))
    before = (book.events, book.cash)
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Z": 0}, pd.Timestamp("2024-12-03"))
    assert (book.events, book.cash) == before
    assert book.unpaid_tax == 0
    assert book.terminal_liquidate({"Z": 100}, pd.Timestamp("2024-12-03")) == pytest.approx(76)
    sale = [e.payload for e in book.events if e.kind == "sell" and e.payload["symbol"] == "Z"]
    assert [(s["qty"], s["basis"]) for s in sale] == [(1, 100)]
    assert book.verify_chain()
