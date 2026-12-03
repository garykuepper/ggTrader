"""Check synthetic accounting examples against independently calculated amounts."""

import pytest
from b5_c8_examples import run_examples

pytestmark = pytest.mark.study


def test_examples_detect_wrong_year_lot_wash_payment_and_liquidation() -> None:
    """Each result catches a distinct accounting or cash-state regression."""
    cases = run_examples()
    assert cases["january"] == pytest.approx(
        {"tax_2024": 0, "tax_2025": 16.2, "cash": 308, "basis": 800}
    )
    assert cases["mixed"] == pytest.approx({"tax": 24, "cash": 500, "basis": 900})
    assert cases["replacement"] == pytest.approx(
        {"tax": 0, "cash": 700, "basis": 550, "carry_st": -150}
    )
    assert cases["funding"] == pytest.approx(
        {"tax_2024": 120, "tax_2025": 9, "cash": 0, "basis": 1440, "unpaid": 9}
    )
    assert cases["insufficient"] == pytest.approx(
        {"rejected": True, "cash": 0, "basis": 2000, "unpaid": 240}
    )
    assert cases["terminal"] == pytest.approx({"estimate": 1877, "cash": 1877, "basis": 0})


def test_terminal_insolvency_leaves_sold_positions_and_unpaid_tax() -> None:
    """A failed terminal payment follows liquidation and is not atomic."""
    import pandas as pd
    from tax_lots import InsufficientCash, TaxLotBook, TaxParams

    book = TaxLotBook(TaxParams(), cash=1000)
    book.buy("X", 10, 100, pd.Timestamp("2024-01-01"))
    book.sell("X", 10, 200, pd.Timestamp("2024-12-31"))
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.buy("Y", 20, 100, pd.Timestamp("2025-01-01"))
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Y": 1}, pd.Timestamp("2025-01-02"))
    assert book.cash == pytest.approx(20)
    assert not book._lots
    assert book.unpaid_tax == pytest.approx(240)
