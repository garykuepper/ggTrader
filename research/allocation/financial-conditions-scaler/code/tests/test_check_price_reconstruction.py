"""Test reversing cash adjustments without touching live bars."""

import pandas as pd
import pytest
from check_price_reconstruction import reconstruct_prices

pytestmark = pytest.mark.study


def test_reverse_two_cash_adjustments_on_open_and_close() -> None:
    """Each adjustment changes preceding dates and leaves its ex-date alone."""
    dates = pd.date_range("2024-06-03", periods=4)
    unadjusted = pd.DataFrame(
        {"open": [98.0, 100.0, 101.0, 99.0], "close": [100.0, 102.0, 100.0, 103.0]},
        index=dates,
    )
    payouts = pd.Series([2.0, 1.0], index=dates[[3, 1]])
    adjusted = unadjusted.mul([0.99 * 0.98, 0.98, 0.98, 1.0], axis=0)
    pd.testing.assert_frame_equal(reconstruct_prices(adjusted, payouts), unadjusted)


def test_cash_adjustment_requires_its_preceding_bar() -> None:
    """Fail when the tape begins on an ex-date."""
    dates = pd.date_range("2024-06-03", periods=2)
    adjusted = pd.DataFrame({"open": [98.0, 100.0], "close": [100.0, 102.0]}, index=dates)
    with pytest.raises(ValueError, match="prior SPY bar"):
        reconstruct_prices(adjusted, pd.Series([1.0], index=dates[:1]))
