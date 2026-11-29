"""Tests for compounding and converting the French market factor."""

import pytest
from benchmark_check import compare

pytestmark = pytest.mark.study


def test_french_adds_risk_free_before_compounding() -> None:
    """The market factor excludes the bill return, both are percentage points."""
    rows = [("1998-01-02", 0.02, 1.0, 1.0), ("1998-01-05", -0.01, -1.0, 0.0)]
    result = compare(rows)
    assert result["largest_daily_difference"] == pytest.approx(0)
    assert result["monthly_difference"] == pytest.approx(0)
    assert result["french_monthly"] == pytest.approx(1.02 * 0.99 - 1)
