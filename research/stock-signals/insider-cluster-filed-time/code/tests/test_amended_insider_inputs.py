"""Check cash-distribution price reconstruction and the amended input requirements."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO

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
    assert not inputs.corroborate_ratio(0.0, quote)
    assert not inputs.corroborate_ratio(float("inf"), quote)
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


def _price_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Provide dated prices from the chart and an unlinked saved capture row."""
    event = {
        "index": 0,
        "symbol": "NRG",
        "entry_day": "2015-08-07",
        "exit_day": "2016-02-05",
        "entry_open_utc": "2015-08-07T13:30:00+00:00",
    }
    saved = {
        "yahoo_open": 97.0,
        "yahoo_entry_close": 101.0,
        "yahoo_exit_close": 100.0,
        "crsp_entry_close": None,
        "crsp_exit_close": None,
        "linked_crsp_permno": None,
    }
    chart = {
        event["entry_day"]: {
            "open": 97.0,
            "close": 101.0,
            "chart_timestamp": event["entry_open_utc"],
        },
        event["exit_day"]: {"close": 100.0},
    }
    return event, saved, chart


def _recovery_candidate(permno: int, entry_close: float) -> dict[str, Any]:
    """Provide a complete dated issuer/security bracket with exact raw endpoints."""
    security = {"stock_ticker": "NRG", "comp_name": "NRG ENERGY", "cusip": "62937750", "shrcd": 11}
    return {
        "permno": permno,
        "issuer_index": [{"company_name": "NRG ENERGY, INC."}],
        "mcgill": [{"date": "2015-07-31", **security}, {"date": "2016-02-29", **security}],
        "exact": [
            {"date": "2015-08-07", "prc": entry_close, "shrcd": 11},
            {"date": "2016-02-05", "prc": 100.0, "shrcd": 11},
        ],
    }


@pytest.mark.parametrize(
    ("closes", "refusal", "reason"),
    [
        ([100.0], False, None),
        ([99.99], False, "linked_closes_outside_one_percent_after_share_adjustment"),
        ([100.0, 100.0], False, "ambiguous_dated_crsp_candidates"),
        ([100.0, 100.0], True, "yahoo_exact_open_missing"),
    ],
)
def test_assemble_real_candidates_and_apply_price_disposition(
    closes: list[float], refusal: bool, reason: str | None
) -> None:
    """A boundary match passes, genuine rivals stay ambiguous, and a refusal cancels."""
    event, saved, chart = _price_fixture()
    provider = {"status": "captured"}
    if refusal:
        provider = {"status": "http_error", "http_status": 400}
        chart, _ = inputs._endpoint_prices(provider)
        saved.update(yahoo_open=None, yahoo_entry_close=None, yahoo_exit_close=None)
    candidates = [_recovery_candidate(permno, close) for permno, close in enumerate(closes, 1)]
    row = inputs._assemble_row(event, saved, provider, chart, [], candidates)
    assert inputs._disposition(row) == reason
    assert row["crsp_permno"] == (1 if len(candidates) == 1 else None)
    assert row["yahoo_capture"] == provider


def test_verify_rejects_wrong_bound_capture_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed pinned capture summary fails before opening the CRSP connection."""
    (tmp_path / "_standard_yahoo_input_check.json").write_text("{}")

    def unexpected_query(*args: Any) -> None:
        pytest.fail("CRSP must stay unopened when the capture fingerprint differs")

    monkeypatch.setattr(inputs, "crsp_candidates", unexpected_query)
    with pytest.raises(ValueError, match="registered evaluation window"):
        inputs.verify_stock_prices(tmp_path, eval_end="2024-12-30", study=tmp_path)
    with pytest.raises(ValueError, match="Retained source fingerprint differs"):
        inputs.verify_stock_prices(tmp_path, study=tmp_path)


@pytest.mark.parametrize(
    ("passing", "status"),
    [(119, "price_gate_failed"), (120, "price_gate_passed_actions_still_required")],
)
def test_verification_gate_counts_only_accepted_execution_pairs(
    passing: int, status: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive the verifier across 120 without invoking data or a scorer."""
    event, capture, chart = _price_fixture()
    events = [
        {
            **event,
            "index": index,
            "entry_open_utc": event["entry_open_utc"]
            if index < passing
            else "2015-08-07T13:31:00+00:00",
        }
        for index in range(inputs.POSSIBLE_ENTRIES)
    ]
    saved = {
        "events": [
            {
                **capture,
                "crsp_entry_close": 101.0,
                "crsp_exit_close": 100.0,
                "linked_crsp_permno": 90071,
            }
        ]
        * len(events),
        "checks": dict.fromkeys(
            [
                "yahoo_open_and_exit_close",
                "linked_crsp_at_both_endpoints",
                "both_closes_compared",
                "both_closes_within_one_percent",
            ],
            len(events),
        ),
    }
    monkeypatch.setattr(
        inputs,
        "_capture_inputs",
        lambda _: (saved, events, {"manifest_data": {"records": {"NRG": {"status": "captured"}}}}),
    )
    monkeypatch.setattr(inputs, "_endpoint_prices", lambda _: (chart, []))
    monkeypatch.setattr(inputs, "crsp_candidates", lambda _: ({}, []))
    monkeypatch.setattr(inputs, "crsp_action_evidence", lambda _: [])
    monkeypatch.setattr(
        inputs,
        "archive_inventory",
        lambda _, excluded: ({}, {row["index"]: {} for row in excluded}),
    )
    result = inputs.verify_stock_prices(tmp_path)
    assert result["status"] == status
    assert result["checks"]["execution_price_pairs_verified"] == passing
    assert (
        result["coverage_scenarios"]["ceiling_if_only_share_restatements_are_confirmed"] == passing
    )
    assert result["provenance"]["git_sha"]
    assert all(
        not Path(record["path"]).is_absolute()
        for record in result["provenance"]["verification_code"]
    )
    assert result["scoring_runs"] == 0


def test_verification_output_is_atomic_and_never_clobbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial serialization cannot publish data or replace a previous result."""
    output = tmp_path / "evidence.json"

    def broken_dump(payload: dict[str, Any], target: TextIO, **kwargs: Any) -> None:
        target.write('{"partial": ')
        raise OSError("test write failure")

    with monkeypatch.context() as patch:
        patch.setattr(inputs.json, "dump", broken_dump)
        with pytest.raises(OSError, match="test write failure"):
            inputs._publish_verification(output, {"checks": {}})
        assert list(tmp_path.iterdir()) == []
    inputs._publish_verification(output, {"first": True})
    with pytest.raises(FileExistsError):
        inputs._publish_verification(output, {"second": True})
    assert list(tmp_path.iterdir()) == [output]
    assert json.loads(output.read_text()) == {"first": True}


def test_retained_chart_must_match_processed_csv_quote(tmp_path: Path) -> None:
    """Reject a processed quote mismatch before accepting its close or share actions."""
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "session,Open,Close,Adj Close,Dividends,Stock Splits\n2015-08-07,98.0,101.0,101.0,0.0,0.0\n"
    )
    chart_path = tmp_path / "sample-chart.json"
    raw = {
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": [int(datetime.fromisoformat("2015-08-07T13:30:00+00:00").timestamp())],
        "indicators": {"quote": [{"open": [97.0], "close": [101.0]}]},
    }
    chart_path.write_text(json.dumps({"chart": {"result": [raw]}}))
    record = {
        "status": "captured",
        "rows": 1,
        "file": {"path": str(csv_path)},
        "raw_response": {"path": str(chart_path)},
    }
    with pytest.raises(ValueError, match="Yahoo chart and CSV disagree on the open"):
        inputs._endpoint_prices(record)
