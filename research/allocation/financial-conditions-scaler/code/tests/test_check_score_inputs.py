"""Verify the B12 registration and input checks on synthetic data."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from check_score_inputs import main, price_coverage, weekly_decisions
from vintages import COLUMNS

pytestmark = pytest.mark.study


def vintage_rows(
    items: list[tuple[str, str, float, float]],
) -> pd.DataFrame:
    """Make a vintage with two consecutive Friday readings per tuple."""
    rows = []
    for release, most_recent, previous, latest in items:
        observation = pd.Timestamp(most_recent)
        rows.extend(
            [
                (pd.Timestamp(release), observation - pd.Timedelta(days=7), previous),
                (pd.Timestamp(release), observation, latest),
            ]
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def test_targets_use_the_pair_in_force_at_thursday_cutoff() -> None:
    """Later releases cannot revise an earlier decision."""
    table = vintage_rows(
        [
            ("2024-05-02", "2024-04-26", 0.10, 0.20),
            ("2024-05-03", "2024-04-26", 0.30, 0.20),
            ("2024-05-08", "2024-05-03", 0.90, 0.30),
        ]
    )
    decisions = weekly_decisions(table, pd.to_datetime(["2024-05-06", "2024-05-13"]))
    assert [item.release.date().isoformat() for item in decisions] == ["2024-05-02", "2024-05-08"]
    assert [item.target for item in decisions] == [0.75, 1.0]


def test_positive_tie_retains_the_target_but_zero_restores_it() -> None:
    """Honor the initial target, both positive tie cases and the zero boundary."""
    table = vintage_rows(
        [
            ("2024-05-02", "2024-04-26", 0.20, 0.20),
            ("2024-05-08", "2024-05-03", 0.10, 0.20),
            ("2024-05-15", "2024-05-10", 0.10, 0.10),
            ("2024-05-22", "2024-05-17", -0.10, 0.00),
            ("2024-05-29", "2024-05-24", -0.30, -0.10),
        ]
    )
    sessions = pd.to_datetime(
        ["2024-05-06", "2024-05-13", "2024-05-20", "2024-05-28", "2024-06-03"]
    )
    decisions = weekly_decisions(table, sessions)
    assert [item.target for item in decisions] == [1.0, 0.75, 0.75, 1.0, 1.0]
    assert decisions[3].cutoff == pd.Timestamp("2024-05-23")
    assert decisions[3].fill_session == pd.Timestamp("2024-05-28")


def test_two_approved_gaps_carry_the_target_without_using_the_next_release() -> None:
    """Both approved December gaps keep the prior week's allocation."""
    table = vintage_rows(
        [
            ("2022-12-14", "2022-12-09", 0.1, 0.2),
            ("2023-01-04", "2022-12-30", 0.3, 0.1),
        ]
    )
    sessions = pd.to_datetime(["2022-12-19", "2022-12-27", "2023-01-03", "2023-01-09"])
    decisions = weekly_decisions(table, sessions)
    assert [item.target for item in decisions] == [0.75, 0.75, 0.75, 1.0]
    assert [item.carried for item in decisions] == [False, True, True, False]
    assert decisions[2].release == pd.Timestamp("2022-12-14")


def test_release_exactly_on_prior_thursday_is_not_fresh() -> None:
    """Reject a missed release outside the approved four dates."""
    table = vintage_rows([("2024-05-02", "2024-04-26", 0.1, 0.2)])
    with pytest.raises(ValueError, match="2024-05-09.*unapproved"):
        weekly_decisions(table, pd.to_datetime(["2024-05-06", "2024-05-13"]))


def test_carry_exception_does_not_waive_consecutive_observations() -> None:
    """Fail an approved date with malformed archive coverage."""
    table = vintage_rows([("2022-12-14", "2022-12-09", 0.1, 0.2)]).iloc[1:]
    with pytest.raises(ValueError, match="2022-12-22.*missing consecutive"):
        weekly_decisions(table, pd.to_datetime(["2022-12-27"]))


def test_no_cutoff_release_fails_coverage() -> None:
    """The first fill cannot see data released the Friday before that fill."""
    table = vintage_rows([("2024-05-03", "2024-04-26", 0.1, 0.2)])
    with pytest.raises(ValueError, match="2024-05-02.*no NFCI release"):
        weekly_decisions(table, pd.to_datetime(["2024-05-06"]))


def test_price_coverage_uses_exchange_dates_and_checks_both_prices() -> None:
    """UTC midnight is a date label, and an open or close can be unusable."""
    stamps = pd.to_datetime(["2024-05-06", "2024-05-07", "2024-05-09"], utc=True)
    frames = {
        "open": pd.DataFrame({"SPY": [10.0, 10.0, 0.0]}, index=stamps),
        "close": pd.DataFrame({"SPY": [10.0, float("nan"), 10.0]}, index=stamps),
    }
    bars = SimpleNamespace(frame=frames.__getitem__, provenance={"bars_sha256": "synthetic"})
    coverage = price_coverage(bars, pd.date_range("2024-05-06", "2024-05-08"))
    assert coverage["observed_bars"] == 3
    assert coverage["missing_sessions"] == ["2024-05-08"]
    assert coverage["unexpected_sessions"] == ["2024-05-09"]
    assert coverage["invalid_open_or_close"] == ["2024-05-07", "2024-05-09"]


def test_wrong_pinned_dates_fail_before_opening_inputs(tmp_path: Path) -> None:
    """Reject a second evaluation window before touching a file or the database."""
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--eval-start",
                date(2011, 6, 14).isoformat(),
                "--eval-end",
                date(2026, 12, 4).isoformat(),
                "--issuer-distributions",
                str(tmp_path / "missing.xlsx"),
                "--reference-prices",
                str(tmp_path / "missing.csv"),
                "--out",
                str(tmp_path / "score.json"),
            ]
        )
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []
