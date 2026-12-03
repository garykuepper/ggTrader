"""Check precommitted synthetic opening, close, funding and terminal examples."""

import pandas as pd
import pytest
from opening_history import import_opening_history
from tax_lots import InsufficientCash, TaxParams
from year_close_funding import FundingSale

pytestmark = pytest.mark.study


def opening(lots: list[dict], *, attested: bool = True) -> object:
    """Import the shared synthetic opening history."""
    return import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=attested,
    )


def lot(symbol: str, qty: float, basis: float, purchased: str, order: int) -> dict:
    """Describe a single original purchase."""
    return {
        "symbol": symbol,
        "qty": qty,
        "basis_per_share": basis,
        "acquired": purchased,
        "purchased": purchased,
        "replacement_used": False,
        "purchase_id": f"{symbol}{order}{purchased}",
        "purchase_order": order,
    }


def funded_book() -> object:
    """Create the documented interest and funding example."""
    book = opening([lot("X", 2, 50, "2024-06-01", 1), lot("Y", 1, 50, "2024-06-01", 2)])
    book.interest(1000, pd.Timestamp("2024-12-01"))
    book.buy("Z", 10, 100, pd.Timestamp("2024-12-01"))
    return book


def test_fractional_zero_tax_terminal() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1), lot("X", 0.2, 50, "2023-01-02", 1)])
    assert book.terminal_liquidate({"X": 50}, pd.Timestamp("2024-12-01")) == pytest.approx(60)
    sells = [e for e in book.events if e.kind == "sell"]
    assert [e.payload["qty"] for e in sells] == [1, 0.2]
    assert sum(e.payload["basis"] for e in sells) == pytest.approx(110)
    assert book.unpaid_tax == 0 and book.verify_chain()


def test_funded_close_then_terminal() -> None:
    book = funded_book()
    sales = [
        FundingSale("X", 2, 100, 0.1, "2025-01-02"),
        FundingSale("Y", 1, 100, 0.1, "2025-01-02"),
    ]
    assert book.close_and_fund(2024, 240, sales, "2025-01-02", 2) == 240
    assert book.cash == pytest.approx(30)
    assert book.terminal_liquidate({"Z": 100}, pd.Timestamp("2025-01-03")) == pytest.approx(1001.2)
    assert book.unpaid_tax == 0 and book.verify_chain()
    assert [e.payload["year"] for e in book.events if e.kind == "tax_assessment"] == [2024, 2025]


def test_insolvent_terminal_rolls_back() -> None:
    book = funded_book()
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    assert book.unpaid_tax == 240 and book.cf_st == 0
    book.sell("X", 2, 0, pd.Timestamp("2025-01-02"))
    book.sell("Y", 1, 0, pd.Timestamp("2025-01-02"))
    assert book.cf_st == 0 and book._book._taxes()[2025].cf_st == -150 and book.cash == 0
    before = (
        book.events,
        book.cash,
        book.unpaid_tax,
        book.cf_st,
        [(lot.symbol, lot.qty, lot.per_share) for lot in book._book._lots],
        book._book._boundary,
    )
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Z": 1}, pd.Timestamp("2025-01-02"))
    assert (
        book.events,
        book.cash,
        book.unpaid_tax,
        book.cf_st,
        [(lot.symbol, lot.qty, lot.per_share) for lot in book._book._lots],
        book._book._boundary,
    ) == before
    assert before[4] == [("Z", 10, 100)]
    assert book.verify_chain()


def test_january_wash_adjusts_carry_and_preserves_sale_identity() -> None:
    book = opening([lot("X", 1, 100, "2024-01-01", 1)])
    loss = book.sell("X", 1, 50, pd.Timestamp("2024-12-30"))[0]
    assert book.close_and_fund(2024, 0, [], "2025-01-01", 0) == 0
    assert book.cf_st == -50
    book.buy("X", 1, 50, pd.Timestamp("2025-01-02"))
    assert book.cf_st == 0 and book.loss_status(loss, pd.Timestamp("2025-01-02")) == "final"
    assert book.terminal_liquidate({"X": 100}, pd.Timestamp("2025-01-03")) == 100
    assert book.loss_status(loss, pd.Timestamp("2025-01-03")) == "final"
    sells = [e for e in book.events if e.kind == "sell"]
    assert sells[-1].payload["basis"] == 100 and sells[-1].payload["gain"] == 0
    assert book.verify_chain()


def test_unknown_history_and_missing_prior_close_fail_atomically() -> None:
    book = opening([], attested=False)
    before = book.events
    with pytest.raises(ValueError, match="prior tax"):
        book.terminal_liquidate({}, pd.Timestamp("2024-12-01"))
    assert book.events == before
    book = funded_book()
    before = book.events
    with pytest.raises(ValueError, match="assessment"):
        book.terminal_liquidate({"X": 1, "Y": 1, "Z": 1}, pd.Timestamp("2025-01-02"))
    assert book.events == before


def test_terminal_rejects_nonfinite_tax_and_existing_current_assessment() -> None:
    """Terminal valuation cannot commit an overflow or assess after a partial close."""
    book = opening([])
    book.interest(1e308, pd.Timestamp("2024-12-01"))
    book.buy("X", 1, 1e308, pd.Timestamp("2024-12-01"))
    book._book.interest(1e308, pd.Timestamp("2024-12-02"))
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="nonfinite"):
        book.terminal_liquidate({"X": 0}, pd.Timestamp("2024-12-03"))
    assert (book.events, book.cash) == before
    book = opening([])
    book.year_end(2024, pd.Timestamp("2024-12-01"))
    before = book.events
    with pytest.raises(ValueError, match="already has an assessment"):
        book.terminal_liquidate({}, pd.Timestamp("2024-12-02"))
    assert book.events == before


def test_terminal_seals_against_later_wash_and_retains_sale_identity() -> None:
    book = opening([lot("X", 1, 100, "2024-06-01", 1), lot("Y", 1, 50, "2024-06-01", 2)])
    prior = book.sell("Y", 1, 100, pd.Timestamp("2024-11-30"))[0]
    assert book.terminal_liquidate({"X": 50}, pd.Timestamp("2024-12-01")) == 150
    before = (book.events, book.cash, book.unpaid_tax)
    with pytest.raises(ValueError, match="sealed"):
        book.buy("X", 1, 50, pd.Timestamp("2024-12-02"))
    with pytest.raises(ValueError, match="sealed"):
        book.interest(1, pd.Timestamp("2024-12-02"))
    assert (book.events, book.cash, book.unpaid_tax) == before
    assert book.loss_status(prior, pd.Timestamp("2024-12-02")) == "final"
    with pytest.raises(ValueError, match="sealed"):
        book.close_and_fund(2024, 0, [], "2025-01-02", 0)
    unsealed = opening([lot("X", 1, 100, "2024-06-01", 1), lot("Y", 1, 50, "2024-06-01", 2)])
    unsealed.sell("Y", 1, 100, pd.Timestamp("2024-11-30"))
    unsealed.sell("X", 1, 50, pd.Timestamp("2024-12-01"))
    unsealed.year_end(2024, pd.Timestamp("2024-12-01"))
    unsealed.buy("X", 1, 50, pd.Timestamp("2024-12-02"))
    assert unsealed.unpaid_tax == pytest.approx(12)


def test_close_includes_intervening_dividend_atomically() -> None:
    from year_close_funding import FundingDividend

    book = funded_book()
    dividends = [FundingDividend("X", 5, False, "2025-01-02", entitled_shares=2)]
    sales = [FundingSale("X", 2, 100, 0, "2025-01-10")]
    before = (book.events, book.cash, book._book._boundary)
    with pytest.raises(InsufficientCash):
        book.close_and_fund(2024, 240, sales, "2025-01-10", 1, dividends=dividends)
    assert (book.events, book.cash, book._book._boundary) == before
    sales.append(FundingSale("Y", 1, 100, 0, "2025-01-10"))
    book.close_and_fund(2024, 240, sales, "2025-01-10", 2, dividends=dividends)
    events = [
        e
        for e in book.events
        if e.kind in {"tax_assessment", "unqualified_dividend", "funding_sale", "tax_payment"}
    ]
    assert [(e.kind, str(e.date.date())) for e in events] == [
        ("tax_assessment", "2024-12-31"),
        ("unqualified_dividend", "2025-01-02"),
        ("funding_sale", "2025-01-10"),
        ("funding_sale", "2025-01-10"),
        ("tax_payment", "2025-01-10"),
    ]
    assert book.cash == 70
    with pytest.raises(ValueError):
        book.close_and_fund(2024, 0, [], "2025-01-11", 0)


def test_close_rejects_ambiguous_or_unsupported_actions() -> None:
    from year_close_funding import FundingDividend

    book = funded_book()
    before = (book.events, book.cash, book._book._boundary)
    sale = FundingSale("X", 2, 100, 0, "2025-01-10")
    with pytest.raises(ValueError, match="same day"):
        book.close_and_fund(
            2024,
            240,
            [sale],
            "2025-01-10",
            1,
            dividends=[FundingDividend("X", 1, False, "2025-01-10", entitled_shares=2)],
        )
    with pytest.raises(ValueError, match="Unsupported"):
        book.close_and_fund(2024, 0, [], "2025-01-10", 0, dividends=[object()])
    assert (book.events, book.cash, book._book._boundary) == before


def test_dividend_after_same_symbol_funding_sale_is_rejected() -> None:
    from year_close_funding import FundingDividend

    book = funded_book()
    before = book.events
    sales = [FundingSale("X", 1, 100, 0, "2025-01-09")]
    dividends = [FundingDividend("X", 5, False, "2025-01-10", entitled_shares=1)]
    with pytest.raises(ValueError, match="entitlement"):
        book.close_and_fund(2024, 100, sales, "2025-01-10", 1, dividends=dividends)
    assert book.events == before


def test_loss_status_queries_do_not_change_chronology() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    loss = book.sell("X", 1, 50, pd.Timestamp("2024-12-01"))[0]
    book.terminal_liquidate({}, pd.Timestamp("2024-12-01"))
    book.loss_status(loss, pd.Timestamp("2024-12-02"))
    assert book.loss_status(loss, pd.Timestamp("2024-12-01")) == "provisional"


def test_prior_sale_dividend_requires_matching_entitled_shares() -> None:
    from year_close_funding import FundingDividend

    book = opening([lot("X", 2, 50, "2024-06-01", 1)])
    book.sell("X", 1, 50, pd.Timestamp("2024-12-30"))
    before = book.events
    with pytest.raises(ValueError, match="entitlement"):
        book.close_and_fund(
            2024,
            0,
            [],
            "2025-01-10",
            0,
            dividends=[FundingDividend("X", 5, False, "2025-01-10", entitled_shares=2)],
        )
    assert book.events == before


def test_loss_status_before_sale_rejected_and_later_query_does_not_block_action() -> None:
    book = opening([lot("X", 2, 100, "2023-01-01", 1)])
    loss = book.sell("X", 1, 50, pd.Timestamp("2024-12-01"))[0]
    with pytest.raises(ValueError, match="precede the sale"):
        book.loss_status(loss, pd.Timestamp("2024-11-30"))
    book.loss_status(loss, pd.Timestamp("2024-12-10"))
    book.interest(1, pd.Timestamp("2024-12-02"))


def test_funding_dividend_requires_explicit_entitlement() -> None:
    from year_close_funding import FundingDividend

    book = opening([lot("X", 1, 50, "2024-06-01", 1)])
    before = book.events
    with pytest.raises(ValueError, match="entitlement"):
        book.close_and_fund(
            2024,
            0,
            [],
            "2025-01-10",
            0,
            dividends=[FundingDividend("X", 5, False, "2025-01-10")],
        )
    assert book.events == before


def test_fractional_entitlement_with_roundoff_is_accepted() -> None:
    from year_close_funding import FundingDividend

    book = opening([lot("X", 0.3, 50, "2024-06-01", 1)])
    book.sell("X", 0.1, 50, pd.Timestamp("2024-12-30"))
    book.close_and_fund(
        2024,
        0,
        [],
        "2025-01-10",
        0,
        dividends=[FundingDividend("X", 5, False, "2025-01-10", entitled_shares=0.2)],
    )
    assert any(event.kind == "unqualified_dividend" for event in book.events)
