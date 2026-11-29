"""Check the screen table uses the stored comparison and cell values."""

import pytest
from cm_report_tables import annual_values, concentration, contributions, render, render_periods

pytestmark = pytest.mark.study


def test_render() -> None:
    """Show returns, differences and dollar amounts from the input."""
    result = render(
        {
            "comparison": {"cagr_after_tax": 0.06},
            "cells": [
                {
                    "measure": "example",
                    "cost": 0.005,
                    "dead_stock_loss": 0.5,
                    "cagr_after_tax": 0.075,
                    "max_drawdown_pct": -20.0,
                    "n_trades": 10,
                    "n_dead_exits": 2,
                    "tax_paid": 123.0,
                    "cost_paid": 45.0,
                }
            ],
        }
    )
    assert "| example | 0.500 | 50 | 7.50 | +1.50 | -20.00 | 10 | 2 | 123.00 | 45.00 |" in result


def test_allocation_reconciles_after_tax_and_costs() -> None:
    """Allocate pooled tax while retaining losing stocks and reconciling the account."""
    cell = {
        "cost": 0.0,
        "tax_paid": 20.0,
        "after_tax_final": 100_070.0,
        "trades": [
            {"symbol": "A", "qty": 1, "price": 100},
            {"symbol": "A", "qty": -1, "price": 200},
            {"symbol": "B", "qty": 1, "price": 100},
            {"symbol": "B", "qty": -1, "price": 90},
        ],
        "account_value_month_end": [["2001-12-31", 100_070.0]],
    }
    assert contributions(cell) == {"A": 80.0, "B": -10.0}
    count, top, share, _ = concentration(cell)
    assert count == 2
    assert top[0] == ("A", 80.0)
    assert share == pytest.approx(1.0)
    assert annual_values(cell)["2001"] == pytest.approx(0.0007)
    cell["after_tax_final"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        concentration(cell)


def test_periods_compare_saved_account_endpoints() -> None:
    """Period growth uses prior year-end values and the final saved account value."""
    spy = {
        "account_value_month_end": [
            ["2002-12-31", 100_000],
            ["2013-12-31", 110_000],
            ["2023-12-29", 121_000],
        ]
    }
    table = render_periods({"comparison": spy, "cells": []})
    assert "| SPY | — | 0.00% | 0.91% | 0.96% | — |" in table
