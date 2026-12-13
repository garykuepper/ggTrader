"""Verify the registered fills, distribution dates and tax on synthetic bars."""

import pandas as pd
import pytest
from b12_replay import FEE, LONG_TERM, OPENING_CASH, SLIPPAGE, Distribution, Portfolio, replay

pytestmark = pytest.mark.study


def test_entitlement_precedes_ex_date_trade_and_cash_reinvests_after_payment() -> None:
    """Capture all shares owned on the ex-date and keep an unchanged target from rebalancing."""
    dates = pd.to_datetime(["2024-06-03", "2024-06-04", "2024-06-07", "2024-06-10"])
    bars = pd.DataFrame({"open": 100.0, "close": 100.0}, index=dates)
    result = replay(
        bars,
        {dates[0]: 1.0, dates[1]: 0.75, dates[3]: 0.75},
        [Distribution(dates[1], dates[2], 1.0)],
        taxable=False,
    )
    assert result["cash_distributions"] == pytest.approx(1000.0)
    assert result["terminal_value"] == pytest.approx(101_000.0)
    assert result["trades"] == 4
    initial, trim, reinvest, terminal = result["fills"]
    assert initial["shares"] == pytest.approx(1000.0)
    assert trim["shares"] == pytest.approx(242.5)
    assert reinvest["shares"] == pytest.approx(10.0)
    assert reinvest["session"] == "2024-06-10"
    assert terminal["reason"] == "terminal"


def test_new_target_combines_available_distribution_cash_in_one_trade() -> None:
    """Restore SPY at the next open without a separate dividend order."""
    dates = pd.to_datetime(["2024-06-03", "2024-06-04", "2024-06-07", "2024-06-10"])
    bars = pd.DataFrame({"open": 100.0, "close": 100.0}, index=dates)
    result = replay(
        bars,
        {dates[0]: 0.75, dates[3]: 1.0},
        [Distribution(dates[1], dates[2], 1.0)],
        taxable=False,
    )
    assert result["trades"] == 3
    assert result["fills"][1]["reason"] == "target"
    assert result["fills"][1]["shares"] == pytest.approx(257.5)
    assert result["terminal_value"] == pytest.approx(100_750.0)


def test_december_dividend_funds_tax_sale_before_the_january_cash_payment() -> None:
    """Use the ex-date tax year, apply fill costs and never spend the unpaid receivable."""
    dates = pd.to_datetime(["2023-12-27", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"])
    bars = pd.DataFrame({"open": 100.0, "close": 100.0}, index=dates)
    result = replay(
        bars,
        {dates[0]: 1.0},
        [Distribution(dates[1], dates[3], 1.0)],
        taxable=True,
    )
    purchase = 100 * (1 + SLIPPAGE) * (1 + FEE)
    sale = 100 * (1 - SLIPPAGE) * (1 - FEE)
    initial_shares = OPENING_CASH / purchase
    due = initial_shares * LONG_TERM
    funding_shares = due / sale
    reinvested_shares = initial_shares / purchase
    assert result["cash_distributions"] == pytest.approx(initial_shares)
    assert result["taxes_paid"] == pytest.approx(due)
    assert result["fills"][1]["session"] == "2024-01-02"
    assert result["fills"][1]["reason"] == "tax_funding"
    assert result["fills"][1]["shares"] == pytest.approx(funding_shares)
    assert result["fills"][2]["shares"] == pytest.approx(reinvested_shares)
    assert result["terminal_value"] == pytest.approx(
        sale * (initial_shares - funding_shares + reinvested_shares)
    )


def test_partial_sale_keeps_a_wash_adjustment_in_the_shared_book() -> None:
    """A quick return to full weight matches replacement shares to a realized loss."""
    portfolio = Portfolio(taxable=True)
    portfolio.execute_open(1.0, 100.0, pd.Timestamp("2024-06-03"))
    portfolio.execute_open(0.75, 80.0, pd.Timestamp("2024-06-10"))
    portfolio.execute_open(1.0, 90.0, pd.Timestamp("2024-06-17"))
    adjustments = [event for event in portfolio.book.events if event.kind == "wash_adjustment"]
    assert len(adjustments) == 1
    assert adjustments[0].payload["disallowed"] > 0
    assert portfolio.book.cash == pytest.approx(0.0)
