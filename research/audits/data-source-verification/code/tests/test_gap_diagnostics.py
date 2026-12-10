"""Verify the saved evidence for an observed daily return gap."""

import pandas as pd
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

pytestmark = pytest.mark.study


def test_single_day_residual_compounds_unchanged_days() -> None:
    """Replace the largest absolute daily gap and measure what remains for the month."""
    from gap_diagnostics import measure_daily_gap

    dates = pd.to_datetime(["2016-07-29", "2016-08-01", "2016-08-02", "2016-08-31"])
    crsp = pd.DataFrame(
        {"date": dates, "prc": [100.0, 80.0, 88.0, 92.4], "ret": [0.50, -0.20, 0.10, 0.05]}
    )
    yahoo = pd.Series([100.0, 100.0, 110.0, 116.6], index=dates)
    month = {
        "permno": 101,
        "symbol": "EXM",
        "month": "2016-08",
        "previous_day": dates[0],
        "crsp_last_day": dates[-1],
    }

    evidence = measure_daily_gap(month, crsp, yahoo)

    day = evidence["largest_daily_gap"]
    assert day["date"] == "2016-08-01"
    assert day["crsp_total_return"] == pytest.approx(-0.20)
    assert day["yahoo_return"] == pytest.approx(0)
    assert day["monthly_residual_pts"] == pytest.approx(-1.1)
    assert evidence["daily"][-1]["date"] == "2016-08-31"
