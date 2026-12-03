"""Check precommitted synthetic dividend entitlement examples."""

import pandas as pd
import pytest
from opening_history import import_opening_history
from tax_lots import TaxParams

pytestmark = pytest.mark.study


def lot(symbol: str, qty: float, basis: float, purchased: str, order: int) -> dict:
    """Describe a synthetic opening purchase."""
    return {
        "symbol": symbol,
        "qty": qty,
        "basis_per_share": basis,
        "acquired": purchased,
        "purchased": purchased,
        "replacement_used": False,
        "purchase_id": symbol,
        "purchase_order": order,
    }


def opening(lots: list[dict]) -> object:
    """Import a synthetic history with no omitted activity."""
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
        zero_prior_tax_history=True,
    )


def entitlement(book: object, qty: float = 1) -> None:
    book.entitle_dividend(
        "d1", "X", qty, 1, "2024-12-02", "2025-01-02", True, "synthetic-action", "2024-12-01"
    )


def test_ex_date_value_and_sale_before_payment() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    assert book.value_with_receivables({"X": 99}, "2024-12-02", "raw") == 100
    book.sell("X", 1, 99, pd.Timestamp("2024-12-03"))
    assert book.value_with_receivables({}, "2024-12-03", "raw") == 100
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.pay_dividend("d1", "2025-01-02")
    assert book.cash == 100
    assert book._book._taxes()[2025].dividend_tax == pytest.approx(0.15)
    before = book.events
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2025-01-02")
    assert book.events == before and book.cash == 100


def test_partial_sale_and_terminal_unpaid() -> None:
    book = opening([lot("X", 2, 100, "2023-01-01", 1)])
    entitlement(book, 2)
    book.sell("X", 1, 99, pd.Timestamp("2024-12-03"))
    assert book.value_with_receivables({"X": 99}, "2024-12-03", "raw") == 200
    before = book.events
    with pytest.raises(ValueError):
        book.terminal_liquidate({"X": 99}, pd.Timestamp("2024-12-04"))
    assert book.events == before and book.cash == 99
    book.sell("X", 1, 99, pd.Timestamp("2024-12-04"))
    assert book.value_with_receivables({}, "2024-12-04", "raw") == 200


@pytest.mark.parametrize(
    "qualified,source,known",
    [(None, "evidence", "2024-12-01"), (True, "", "2024-12-01"), (True, "evidence", "2024-12-03")],
)
def test_missing_or_late_evidence_fails_atomically(
    qualified: object, source: str, known: str
) -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError):
        book.entitle_dividend("d1", "X", 1, 1, "2024-12-02", "2025-01-02", qualified, source, known)
    assert book.events == before and book.cash == 0


def test_reject_adjusted_prices_and_out_of_order() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.value_with_receivables({"X": 99}, "2024-12-02", "adjusted")
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2024-12-01")
    assert book.events == before and book.cash == 0


def test_bad_shares_and_overdue_actions_fail_without_mutation() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError):
        entitlement(book, 2)
    assert book.events == before
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.sell("X", 1, 99, pd.Timestamp("2025-01-03"))
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2025-01-03")
    assert book.events == before and book.cash == 0


def test_legacy_dividend_and_funding_cannot_bypass_receivable() -> None:
    from year_close_funding import close_and_fund

    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.dividend("X", 1, pd.Timestamp("2024-12-03"), True)
    with pytest.raises(ValueError):
        close_and_fund(book, 2024, 0, [], "2025-01-03", 0)
    assert book.events == before and book.cash == 0
