"""Check earnings-estimate file measurements."""

import pandas as pd
import pytest
from check_eps import classify_date_meaning, profile_eps, revision_counts

pytestmark = pytest.mark.study


def test_classify_snapshot_series() -> None:
    """Frequent repeated dates satisfy the series rule."""
    frame = pd.DataFrame({"symbol": ["A"] * 20, "date": pd.date_range("2020-01-01", periods=20)})
    assert classify_date_meaning(frame) == "snapshot_series"


def test_classify_single_snapshot() -> None:
    """One date is a single snapshot."""
    frame = pd.DataFrame({"symbol": ["A", "B"], "date": ["2020-01-01"] * 2})
    assert classify_date_meaning(frame) == "single_snapshot"


def test_classify_event_dates() -> None:
    """Sparse dates do not satisfy the series rule."""
    frame = pd.DataFrame({"symbol": ["A", "A"], "date": ["2020-01-01", "2020-04-15"]})
    assert classify_date_meaning(frame) == "event_dates"


def test_revision_counts_finds_changed_estimates() -> None:
    """Count revisions only within the same symbol and period across dates."""
    frame = pd.DataFrame(
        {
            "symbol": ["A", "A", "A"],
            "date": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "current_qtr": ["Q1", "Q1", "Q2"],
            "avg_estimate_current_qtr": [1.0, 2.0, 3.0],
        }
    )
    assert revision_counts(frame)["changed_pairs"] == 1


def test_duplicate_symbol_dates_counted(tmp_path) -> None:
    """Repeated symbol-date keys are counted as extra rows."""
    path = tmp_path / "data.parquet"
    pd.DataFrame({"symbol": ["A", "A"], "date": ["2020-01-01"] * 2}).to_parquet(path)
    assert profile_eps(path).duplicate_symbol_dates == 1
