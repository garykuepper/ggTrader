"""Exercise the precommitted synthetic comparison boundary."""

import importlib

import pandas as pd
import pytest
from tax_lots import InsufficientCash, TaxParams
from year_close_funding import FundingDividend, FundingSale

pytestmark = pytest.mark.study


def make_book(params: TaxParams | None = None) -> object:
    """Create the precommitted opening positions."""
    module = importlib.import_module("comparison_boundary")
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
    return module.open_comparison(
        params or TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        zero_prior_tax_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
    )


def prepared() -> object:
    """Earn and invest the synthetic ordinary income."""
    book = make_book()
    book.interest(1000, pd.Timestamp("2024-12-01"))
    book.buy("Z", 10, 100, pd.Timestamp("2024-12-01"))
    return book


def test_full_path_and_event_identity() -> None:
    book = prepared()
    sales = [
        FundingSale("X", 2, 100, 0.1, "2025-01-02"),
        FundingSale("Y", 1, 100, 0.1, "2025-01-02"),
    ]
    assert book.close_and_fund(2024, 240, sales, "2025-01-02", 2) == 240
    assert book.cash == pytest.approx(30)
    assert book.terminal_liquidate({"Z": 100}, pd.Timestamp("2025-01-03")) == pytest.approx(1001.2)
    events = book.events
    opening = {
        e.payload["lot_id"]: e.payload["purchase_id"] for e in events if e.kind == "opening_lot"
    }
    sold = [e for e in events if e.kind == "sell"]
    assert [opening[e.payload["lot_id"]] for e in sold[:2]] == ["X", "Y"]
    assert [e.payload["gain"] for e in sold] == pytest.approx([80, 40, 0])
    assert [str(e.date.date()) for e in sold] == ["2025-01-02", "2025-01-02", "2025-01-03"]
    assert [
        (e.payload["year"], str(e.date.date())) for e in events if e.kind == "tax_assessment"
    ] == [(2024, "2024-12-31"), (2025, "2025-01-03")]
    assert book.unpaid_tax == 0 and book.verify_chain()
    with pytest.raises(ValueError, match="sealed"):
        book.interest(1, pd.Timestamp("2025-01-04"))


def test_close_is_required_and_insufficient_funding_rolls_back() -> None:
    book = prepared()
    before = (book.events, book.cash)
    with pytest.raises(ValueError):
        book.interest(1, pd.Timestamp("2025-01-01"))
    with pytest.raises(InsufficientCash):
        book.close_and_fund(
            2024, 240, [FundingSale("X", 2, 100, 0.1, "2025-01-02")], "2025-01-02", 1
        )
    assert (book.events, book.cash) == before
    assert not hasattr(book, "pay_tax") and not hasattr(book, "year_end")
    with pytest.raises(ValueError):
        book.close_and_fund(2024, 0, [], "2025-01-02", 0)
    assert (book.events, book.cash) == before


def test_receivable_income_and_ambiguous_order() -> None:
    book = prepared()
    book.entitle_dividend(
        "d", "X", 2, 5, "2024-12-02", "2025-02-02", False, "synthetic", "2024-12-02"
    )
    before = book.events
    with pytest.raises(ValueError):
        book.close_and_fund(2024, 240, [FundingSale("X", 2, 100, 0, "2025-02-02")], "2025-02-03", 1)
    assert book.events == before
    book.close_and_fund(
        2024,
        240,
        [FundingSale("X", 2, 100, 0, "2025-02-03"), FundingSale("Y", 1, 100, 0, "2025-02-03")],
        "2025-02-03",
        2,
    )
    receipt = next(e for e in book.events if e.kind == "dividend_payment")
    assert receipt.payload["amount"] == 10 and str(receipt.date.date()) == "2025-02-02"
    assert book.cash == 70
    assert book.terminal_liquidate({"Z": 100}, pd.Timestamp("2025-02-04")) == pytest.approx(1031.6)
    assessment = [e for e in book.events if e.kind == "tax_assessment"][-1]
    assert assessment.payload["year"] == 2025
    assert assessment.payload["amount"] == pytest.approx(38.4)


def test_sale_identity_survives_staged_actions() -> None:
    book = make_book()
    realization = book.sell("X", 1, 40, pd.Timestamp("2024-12-01"))[0]
    book.interest(1, pd.Timestamp("2024-12-02"))
    assert book.loss_status(realization, pd.Timestamp("2024-12-02")) == "provisional"
    book.buy("X", 1, 40, pd.Timestamp("2024-12-03"))
    assert book.loss_status(realization, pd.Timestamp("2024-12-03")) == "final"


def test_january_receivable_and_cross_year_opening_rejected() -> None:
    book = make_book()
    before = book.events
    with pytest.raises(ValueError, match="January"):
        book.entitle_dividend(
            "d", "X", 2, 5, "2024-12-02", "2025-01-02", False, "synthetic", "2024-12-02"
        )
    assert book.events == before
    module = importlib.import_module("comparison_boundary")
    with pytest.raises(ValueError, match="Cross-year"):
        module.open_comparison(
            TaxParams(),
            history_start="2024-12-01",
            window_start="2025-01-02",
            zero_prior_tax_history=True,
        )


def test_closed_year_wash_amendment_is_rejected_atomically() -> None:
    book = make_book()
    book.sell("X", 1, 40, pd.Timestamp("2024-12-30"))
    book.sell("Y", 1, 100, pd.Timestamp("2024-12-30"))
    book.close_and_fund(2024, 9.6, [], "2025-01-01", 0)
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="amend"):
        book.buy("X", 1, 40, pd.Timestamp("2025-01-02"))
    assert (book.events, book.cash) == before


def test_insolvent_terminal_leaves_ledger_unchanged() -> None:
    book = make_book()
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("Z", 1, 100, pd.Timestamp("2024-12-01"))
    book.sell("X", 2, 0, pd.Timestamp("2024-12-02"))
    book.sell("Y", 1, 0, pd.Timestamp("2024-12-02"))
    before = (book.events, book.cash)
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Z": 0}, pd.Timestamp("2024-12-03"))
    assert (book.events, book.cash) == before
    assert book.verify_chain()


def test_legacy_funding_dividend_rejected_without_entitlement() -> None:
    book = make_book()
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="[Ll]egacy dividend"):
        book.close_and_fund(
            2024,
            0,
            [],
            "2025-02-03",
            0,
            dividends=[FundingDividend("X", 5, False, "2025-02-02", entitled_shares=2)],
        )
    assert (book.events, book.cash) == before


def test_closed_year_wash_with_unchanged_tax_and_carry_is_rejected() -> None:
    book = make_book(TaxParams(st_rate=0, lt_rate=0))
    book.sell("X", 1, 40, pd.Timestamp("2024-12-30"))
    book.sell("Y", 1, 100, pd.Timestamp("2024-12-30"))
    book.close_and_fund(2024, 0, [], "2025-01-01", 0)
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="amend"):
        book.buy("X", 1, 40, pd.Timestamp("2025-01-02"))
    assert (book.events, book.cash) == before


@pytest.mark.parametrize("ratio", [1e308, 1e-308])
def test_split_nonfinite_holdings_rolls_back(ratio: float) -> None:
    book = make_book()
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="[Nn]onfinite"):
        book.split("X", ratio, pd.Timestamp("2024-12-01"))
    assert (book.events, book.cash) == before
    book.sell("X", 2, 50, pd.Timestamp("2024-12-02"))
    assert book.cash == 100


def test_split_nonfinite_pending_wash_rolls_back() -> None:
    book = make_book()
    book.sell("X", 2, 40, pd.Timestamp("2024-12-01"))
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="[Nn]onfinite"):
        book.split("X", 1e308, pd.Timestamp("2024-12-02"))
    assert (book.events, book.cash) == before
    book.buy("X", 2, 40, pd.Timestamp("2024-12-03"))
    assert book.cash == 0
