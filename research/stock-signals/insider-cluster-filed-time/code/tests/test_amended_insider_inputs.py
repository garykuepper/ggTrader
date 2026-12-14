"""Check cash-distribution price reconstruction and the amended input requirements."""

from __future__ import annotations

from types import SimpleNamespace

import insider_amended_inputs as inputs
import insider_score as driver
import insider_stock_sources as sources
import pandas as pd
import pytest

pytestmark = pytest.mark.study


def _sample() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build four sessions crossed by two payouts and a later common scale factor."""
    sessions = pd.date_range("2020-03-19", periods=4, freq="B", tz="UTC")
    original = pd.DataFrame(
        {"open": [96.0, 97.0, 93.0, 94.0], "close": [100, 98, 95, 96]}, index=sessions
    )
    payouts = pd.Series([2.0, 3.0], index=sessions[[1, 2]])
    after = (98.0 - 3.0) / 98.0
    adjusted = original.mul([0.8 * 0.98 * after, 0.8 * after, 0.8, 0.8], axis=0)
    return adjusted, payouts, original


def test_reverse_dividend_adjustments_recovers_both_daily_prices() -> None:
    """Recover known opens and closes on both sides of two consecutive ex-dates."""
    adjusted, payouts, original = _sample()
    prices = inputs.reconstruct(adjusted, payouts, original["close"].iloc[-1])
    pd.testing.assert_frame_equal(prices, original.astype(float))


def test_spy_check_excludes_anchor_and_measures_every_other_close() -> None:
    """One independent two-cent gap blocks the comparison despite a matched anchor."""
    adjusted, payouts, original = _sample()
    reference = original["close"].astype(float)
    reference.iloc[1] += 0.02
    _, evidence = inputs.reconcile(adjusted, payouts, reference)
    assert evidence["passed"] is False
    assert evidence["sessions"] == 4
    assert evidence["independent_sessions"] == 3
    assert evidence["sessions_outside_tolerance"] == 1
    assert evidence["absolute_difference_max_dollars"] == pytest.approx(0.02)
    assert evidence["worst_session"] == original.index[1]


def test_unmatched_ex_date_cannot_be_moved_to_an_actual_session() -> None:
    """An off-calendar payout cannot be used as if the provider adjusted on another date."""
    adjusted, _, original = _sample()
    missing = pd.Series([1.0], index=[pd.Timestamp("2020-03-21", tz="UTC")])
    with pytest.raises(ValueError, match="exact ex-date"):
        inputs.reconstruct(adjusted, missing, original["close"].iloc[-1])


def test_stock_coverage_separates_linked_crsp_closes_from_quotes_and_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored bid-ask midpoint and an adjusted open do not qualify as raw trades."""
    events = [{"symbol": "ABC", "entry_day": "2020-03-19", "exit_day": "2020-03-20"}]
    dates = pd.to_datetime(["2020-03-19", "2020-03-20"], utc=True)
    index = pd.MultiIndex.from_arrays([dates, ["ABC", "ABC"]])
    flags = pd.DataFrame(
        {
            "source": ["yfinance", "crsp"],
            "abs_prc": [float("nan"), 5.0],
            "midpoint_flag": [False, True],
        },
        index=index,
    )
    monkeypatch.setattr(
        inputs,
        "_linked_close_rows",
        lambda *_: ({"kaggle_crsp.daily": "prc, ret"}, [(0, 123, 7.0, 5.0, False, True)]),
    )
    coverage = inputs.stock_coverage(
        SimpleNamespace(flags=flags), events, 1, {"raw_open": 0, "raw_close": 0}
    )
    assert coverage["possible_entries"] == 1
    assert coverage["verified_exact_as_traded_opens"] == 0
    assert coverage["direct_as_traded_exit_closes"] == 0
    assert coverage["linked_crsp_as_traded_entry_closes"] == 1
    assert coverage["linked_crsp_as_traded_exit_closes"] == 0
    assert coverage["verified_cash_distribution_coverage"] == 0


def test_amendment_treats_distributions_as_qualified_without_issuer_claim() -> None:
    """A supplied issuer classification cannot change the registered 20% convention."""
    day = pd.Timestamp("2020-03-19", tz="UTC")
    events = {
        "cash_distributions": [
            {
                "symbol": "ABC",
                "ex_day": "2020-03-19",
                "pay_day": "2020-03-25",
                "per_share": 2.0,
                "qualified": False,
                "source_id": "synthetic",
            }
        ]
    }
    assert driver._cash_actions(events, pd.DatetimeIndex([day]), ["ABC"]) == [
        ("ABC", day, pd.Timestamp("2020-03-25", tz="UTC"), 2.0, True)
    ]


def test_yahoo_share_factor_uses_only_ratios_after_the_execution_date() -> None:
    """A later provider adjustment changes price units without moving a session."""
    actions = [
        {"date": "2020-03-19", "ratio": 2.0},
        {"date": "2020-03-20", "ratio": 3.0},
        {"date": "2020-03-23", "ratio": 0.25},
    ]
    assert inputs.share_factor(actions, "2020-03-18") == pytest.approx(1.5)
    assert inputs.share_factor(actions, "2020-03-19") == pytest.approx(0.75)
    assert inputs.share_factor(actions, "2020-03-20") == pytest.approx(0.25)
    assert inputs.share_factor(actions, "2020-03-23") == 1.0


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"date": "2020-03-19", "prc": 24.50}, 24.50),
        ({"date": "2020-03-19", "prc": -24.50}, None),
        ({"date": "2020-03-18", "prc": 24.50}, None),
    ],
)
def test_crsp_close_requires_a_trade_on_the_exact_session(
    entry: dict[str, str | float], expected: float | None
) -> None:
    """A midpoint or an adjacent session cannot corroborate a close."""
    assert inputs.exact_crsp_close([entry], "2020-03-19") == expected


def test_capture_join_refuses_a_different_execution_session() -> None:
    """A symbol's similar price on another day cannot reproduce the pinned event."""
    event = {
        "symbol": "ABC",
        "issuer_cik": 123,
        "entry_day": "2020-03-19",
        "scheduled_exit_day": "2020-09-01",
        "purchases": [{"accession": "accession"}],
    }
    saved = {"symbol": "ABC", "entry_day": "2020-03-20", "exit_day": "2020-09-01"}
    with pytest.raises(ValueError, match="pinned event"):
        inputs.entry_identity(event, saved)


def test_share_change_requires_independent_closes_and_share_counts() -> None:
    """A spin-off-like price change leaves the share ratio unconfirmed."""
    quote = {
        "prior_close": 101.0,
        "close": 50.0,
        "prior_shares": 100_000,
        "shares": 200_000,
        "total_return": 100.0 / 101.0 - 1.0,
    }
    assert inputs.corroborate_ratio(2.0, quote)
    assert not inputs.corroborate_ratio(2.0, {**quote, "shares": 100_000})
    assert not inputs.corroborate_ratio(2.0, {**quote, "prior_close": -101.0})


def test_dated_identity_requires_an_unchanged_common_share_identifier() -> None:
    """Keep a ticker reuse or shared issuer name from authorizing the wrong security."""
    event = {"symbol": "NRG", "entry_day": "2015-08-07", "exit_day": "2016-02-05"}
    observation = {
        "stock_ticker": "NRG",
        "comp_name": "NRG ENERGY",
        "cusip": "62937750",
        "shrcd": 11,
    }
    before = {"date": "2015-07-31", **observation}
    after = {"date": "2016-02-29", **observation}
    candidate = {
        "issuer_index": [{"company_name": "NRG ENERGY, INC."}],
        "mcgill": [before, after],
        "exact": [{"shrcd": 11}, {"shrcd": 11}],
    }
    assert sources.has_dated_identity(candidate, event)
    assert not sources.has_dated_identity(
        {**candidate, "mcgill": [before, {**after, "cusip": "62937799"}]}, event
    )
    assert not sources.has_dated_identity(
        {**candidate, "issuer_index": [{"company_name": "UNRELATED ISSUER"}]}, event
    )
    assert not sources.has_dated_identity({**candidate, "exact": [{"shrcd": 12}]}, event)
