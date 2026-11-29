"""Check the screen table uses the stored comparison and cell values."""

import pytest
from cm_report_tables import render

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
