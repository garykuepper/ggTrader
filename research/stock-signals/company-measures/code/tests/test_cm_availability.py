"""Checks for company-measure availability."""

import pandas as pd
import pytest
from cm_availability import change_month_profile, link_rate, measure_coverage, timing_check

pytestmark = pytest.mark.study


def test_measure_coverage_counts_nulls() -> None:
    frame = pd.DataFrame({"date": pd.to_datetime(["2020-01-31", "2020-02-29"]), "x": [1, None]})
    assert measure_coverage(frame, ["x"]).loc[2020, "x"] == 0.5


def test_change_month_profile_flags_june_clustering() -> None:
    frame = pd.DataFrame(
        {
            "permno": [1, 1, 1],
            "date": pd.to_datetime(["2019-06-30", "2020-05-31", "2020-06-30"]),
            "x": [1, 1, 2],
        }
    )
    assert change_month_profile(frame, "x").loc[6] == 1.0


def test_timing_check_flags_same_month_target() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"]),
            "ret_eom": pd.to_datetime(["2020-01-31"]),
            "stock_exret": [0.1],
        }
    )
    assert timing_check(frame)["target_is_next_month_share"] < 1.0


def test_link_rate_counts_unmatched() -> None:
    assert link_rate({1, 2}, {2, 3}) == 0.5
