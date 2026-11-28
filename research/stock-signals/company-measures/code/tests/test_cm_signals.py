"""Check point-in-time rankings."""

import pandas as pd
import pytest
from cm_signals import rank_scores, scores_by_month

pytestmark = pytest.mark.study


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "permno": [1, 2, 3, 1],
            "date": pd.to_datetime(["2020-01-31", "2020-01-31", "2019-12-01", "2020-02-29"]),
            "x": [1.0, None, 3.0, 100.0],
        }
    )


def test_rank_scores_ignore_rows_after_decision_date() -> None:
    assert rank_scores(frame(), "x", True, pd.Timestamp("2020-01-31")).loc[1] == 1.0


def test_rank_scores_drop_missing_not_zero() -> None:
    assert 2 not in rank_scores(frame(), "x", True, pd.Timestamp("2020-01-31"))


def test_rank_scores_direction() -> None:
    data = frame().iloc[:2].copy()
    data.loc[data.permno == 2, "x"] = 2.0
    assert (
        rank_scores(data, "x", False, pd.Timestamp("2020-01-31")).loc[1]
        > rank_scores(data, "x", False, pd.Timestamp("2020-01-31")).loc[2]
    )


def test_stale_row_over_one_month_old_is_dropped() -> None:
    assert 3 not in rank_scores(frame(), "x", True, pd.Timestamp("2020-01-31"))


def test_scores_by_month() -> None:
    result = scores_by_month(frame(), "x", True, [pd.Timestamp("2020-01-31")])
    assert result.loc[pd.Timestamp("2020-01-31"), 1] == 1.0
