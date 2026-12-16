"""Check cash-distribution price reconstruction and the amended input requirements."""

from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO

import insider_amended_inputs as inputs
import insider_stock_sources as sources
import pandas as pd
import pytest

from ggTrader.utils.manifest import file_record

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


def test_price_adjustment_proof_is_specific_to_security_session_and_factor(tmp_path: Path) -> None:
    """Accept the pinned common-share split and keep competing factors unverified."""
    source = tmp_path / "filing.html"
    source.write_text("Synthetic two-for-one common-stock split on 2025-05-22.")
    proof = {
        "issuer_cik": 815556,
        "permno": 11618,
        "date": "2025-05-22",
        "event_type": "split",
        "security_class": "common stock",
        "factor": 2.0,
        "method": "Two-for-one common-stock split",
        "sources": [
            {
                **inputs.file_record(source),
                "url": "https://issuer.example/filing.html",
                "locator": "Item 5.03",
            }
        ],
    }
    path = tmp_path / "adjustments.json"
    path.write_text(json.dumps([proof]))
    records = inputs._adjustment_records(path)
    row = {"issuer_cik": 815556, "crsp_permno": 11618}
    action = {"date": "2025-05-22", "ratio": 2.0}
    accepted = inputs._independent_adjustment(row, action, records)
    assert accepted["corroborated"]
    assert inputs._independent_adjustment({**row, "issuer_cik": 1}, action, records) is None
    assert inputs._independent_adjustment({**row, "crsp_permno": 2}, action, records) is None
    assert inputs._independent_adjustment(row, {**action, "date": "2025-05-21"}, records) is None
    wrong_factor = inputs._independent_adjustment(row, {**action, "ratio": 1.99}, records)
    assert not wrong_factor["corroborated"]
    assert inputs.share_factor([action], "2024-12-31") == 2.0
    assert inputs.share_factor([action], "2025-05-22") == 1.0
    source.write_text("Modified source")
    with pytest.raises(ValueError, match="Retained source fingerprint differs"):
        inputs._adjustment_records(path)


def test_entry_requires_proof_for_every_applicable_action() -> None:
    """An intervening action affects only the open and remains separate from holdings."""
    event, saved, chart = _price_fixture()
    in_holding = {"date": "2015-11-02", "ratio": 2.0}
    later = {"date": "2025-05-22", "ratio": 3.0}
    actions = [in_holding, later]
    candidate = _recovery_candidate(90071, 606.0)
    candidate["exact"][1]["prc"] = 300.0
    row = inputs._assemble_row(event, saved, {"status": "captured"}, chart, actions, [candidate])
    assert row["entry"]["share_adjustment_factor"] == 6.0
    assert row["exit"]["share_adjustment_factor"] == 3.0
    assert row["entry_open_utc"] == event["entry_open_utc"]
    for action in actions:
        action["crsp_share_change_corroborated"] = False
    later["independent_price_adjustment"] = {"corroborated": True}
    assert inputs._disposition(row) == inputs.UNCONFIRMED_SHARE_RESTATEMENT
    in_holding["independent_price_adjustment"] = {"corroborated": True}
    assert inputs._disposition(row) is None


def test_spin_off_corroboration_requires_the_pinned_parent_close() -> None:
    """A close-derived estimate corroborates the price factor only on its dated anchor."""
    row = {"issuer_cik": 1, "crsp_permno": 2}
    day = "2022-04-11"
    records = {
        (1, 2, day): {"event_type": "spin_off", "factor": 1.3242, "parent_prior_close": 24.14}
    }
    action = {"date": day, "ratio": 1.324}
    assert not inputs._independent_adjustment(row, action, records)["corroborated"]
    action["crsp_daily_share_and_return_evidence"] = {"prior_close": 24.14}
    assert inputs._independent_adjustment(row, action, records)["corroborated"]
    assert not inputs._independent_adjustment(row, {**action, "ratio": 1.34}, records)[
        "corroborated"
    ]


@pytest.fixture
def spin_off_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Any], pd.DatetimeIndex]:
    """Build an offline holding with a corroborated spin-off and bound source files."""
    folder = inputs.STUDY
    pinned = json.loads((folder / "_stock_price_gap_recovery.json").read_text())
    row = pinned["events"][57]
    sessions = pd.bdate_range(row["entry_day"], row["exit_day"], tz="UTC")
    adjustment = row["yahoo_later_share_adjustments"][0]
    ex_day = adjustment["date"]
    dates = sessions.strftime("%Y-%m-%d")
    bars = {
        day: {
            "open": 100.0,
            "close": 100.0,
            "adjusted_close": 99.0 if day == dates[0] else 100.0,
            "cash_dividend": 1.0 if day == dates[1] else 0.0,
            "chart_cash_dividend": 1.0 if day == dates[1] else 0.0,
        }
        for day in dates
    }
    for side, day in (("entry", dates[0]), ("exit", dates[-1])):
        endpoint = row[side]
        factor = endpoint["share_adjustment_factor"]
        bars[day]["chart_timestamp"] = endpoint["yahoo_chart_timestamp"]
        endpoint.update(
            yahoo_open=100.0,
            yahoo_close=100.0,
            crsp_close=100.0 * factor,
            yahoo_close_in_candidate_traded_units=100.0 * factor,
            candidate_as_traded_open=100.0 * factor,
        )
    source = tmp_path / "source.txt"
    source.write_text("Issuer distribution, NYSE ex-date and child dividend")
    citation = {**file_record(source), "url": "https://example.org/issuer", "locator": "Notice"}
    for field in ("file", "raw_response"):
        row["yahoo_capture"][field] = file_record(source)
    monkeypatch.setattr(inputs, "_price_rows", lambda *_: ([row], []))
    monkeypatch.setattr(
        inputs, "_endpoint_prices", lambda *_, **__: (bars, row["yahoo_later_share_adjustments"])
    )
    monkeypatch.setattr(inputs, "MINIMUM_VERIFIED", 1)
    pinned["minimum_verified"] = 1
    price_path = tmp_path / "_stock_price_gap_recovery.json"
    price_path.write_text(json.dumps(pinned))
    monkeypatch.setattr(
        inputs, "PRICE_RECOVERY_SHA256", sha256(price_path.read_bytes()).hexdigest()
    )
    (tmp_path / "_event_coverage.json").write_bytes((folder / "_event_coverage.json").read_bytes())
    mark_path = tmp_path / "marks.json"
    child_ex = "2019-05-09"
    eve_day = dates[dates < ex_day][-1]
    mark_path.write_text(
        json.dumps(
            {
                "symbol": "WAB",
                "permno": 81677,
                "yahoo_actions": {"dividends": {child_ex: {"amount": 0.12}}},
                "marks": [
                    {
                        "date": eve_day,
                        "yahoo_open": 73.45,
                        "yahoo_close": 78.06,
                        "crsp_close": 78.06,
                    },
                    *[
                        {
                            "date": day,
                            "yahoo_open": 76.0,
                            "yahoo_close": 74.0,
                            "crsp_close": 74.0,
                        }
                        for day in dates
                        if ex_day <= day
                    ],
                ],
            }
        )
    )
    security = {key: row[key] for key in ("issuer_cik", "crsp_permno", "symbol")}
    description = "The independently identified spin-off needs a sourced accounting record."
    cash_bundle = {
        "price_recovery_sha256": inputs.PRICE_RECOVERY_SHA256,
        "sources": [{**citation, "id": "issuer"}],
        "holdings": [
            {
                **security,
                "entry_index": row["index"],
                "entry_day": row["entry_day"],
                "exit_day": row["exit_day"],
                "coverage": "unresolved",
                "blockers": [description],
                "source_ids": ["issuer"],
            }
        ],
        "actions": [
            {
                **security,
                "source_id": "issuer",
                "locator": "Notice",
                "ex_day": dates[1],
                "kind": "cash",
                "pay_day": dates[2],
                "per_share": 1.0,
            },
            {
                **security,
                "source_id": "issuer",
                "locator": "Notice",
                "ex_day": ex_day,
                "kind": "unsupported",
                "description": description,
            },
        ],
    }
    (tmp_path / "cash.json").write_text(json.dumps(cash_bundle))
    return (
        tmp_path / "spin-offs.json",
        {
            **security,
            "child": "WAB",
            "child_issuer_cik": 943452,
            "child_permno": 81677,
            "ex_day": ex_day,
            "ratio": 0.005371,
            "value_per_child": 78.06,
            "cash_per_child": 72.77,
            "cash_pay_day": "2019-03-01",
            "evidence_level": "modeled_assumption",
            "cash_assumption_url": "https://example.org/reported-settlement",
            "resolved_blocker": description,
            "sources": [citation],
            "child_marks": {
                **file_record(mark_path),
                "url": "https://example.org/crsp",
                "locator": "Verified child marks",
            },
            "child_distributions": [
                {"ex_day": child_ex, "pay_day": "2019-05-24", "per_share": 0.12, "source": citation}
            ],
        },
        sessions,
    )


def test_spin_off_record_clears_the_matching_holding(
    spin_off_bundle: tuple[Path, dict[str, Any], pd.DatetimeIndex],
) -> None:
    """A sourced spin-off clears the holding and supplies child quotes and late cash."""
    path, record, sessions = spin_off_bundle
    cash = path.parent / "cash.json"
    baseline = inputs.verified_stock_inputs(path.parent, [], sessions, {}, cash)
    assert baseline.evidence["unverified_holding_action_coverage"] == 1
    assert "spin_offs" not in baseline.evidence
    assert "WAB" not in baseline.opens

    path.write_text(json.dumps([record]))
    (action,) = inputs.load_spin_offs(path)
    verified = inputs.verified_stock_inputs(path.parent, [], sessions, {}, cash, path)
    assert verified.evidence["passed"]
    assert verified.evidence["holding_checks"][0]["failed_checks"] == []
    assert (
        verified.evidence["holding_checks"][0]["provider_cash_observations"][0][
            "provider_cash_basis"
        ]
        == "as_traded"
    )
    assert verified.spin_offs == (action,)
    assert verified.opens["WAB"].first_valid_index() == action.ex_day
    assert verified.closes.at[sessions[-1], "WAB"] == 74.0
    child_cash = next(payment for payment in verified.distributions if payment["symbol"] == "WAB")
    assert (child_cash["per_share"], child_cash["pay_day"]) == (0.12, "2019-05-24")


@pytest.mark.parametrize("field", ["ratio", "ex_day", "sha256"])
def test_spin_off_record_with_wrong_ratio_date_or_fingerprint_stays_blocked(
    spin_off_bundle: tuple[Path, dict[str, Any], pd.DatetimeIndex], field: str
) -> None:
    """Wrong entitlement terms or tampered evidence cannot clear GE."""
    path, record, sessions = spin_off_bundle
    if field == "sha256":
        record["sources"][0]["sha256"] = "0" * 64
    else:
        record[field] = 0.02 if field == "ratio" else "2019-02-27"
    path.write_text(json.dumps([record]))
    verified = inputs.verified_stock_inputs(
        path.parent, [], sessions, {}, path.parent / "cash.json", path
    )
    assert not verified.evidence["passed"]
    assert verified.evidence["unverified_holding_action_coverage"] == 1
    assert not verified.spin_offs
    if field == "sha256":
        assert "Retained source fingerprint differs" in verified.evidence["spin_off_bundle_error"]


def test_spin_off_record_for_another_issuer_clears_nothing(
    spin_off_bundle: tuple[Path, dict[str, Any], pd.DatetimeIndex],
) -> None:
    """The same date, ratio and ticker cannot transfer proof between issuers."""
    path, record, sessions = spin_off_bundle
    path.write_text(json.dumps([{**record, "issuer_cik": 42}]))
    verified = inputs.verified_stock_inputs(
        path.parent, [], sessions, {}, path.parent / "cash.json", path
    )
    assert not verified.evidence["passed"]
    assert verified.evidence["unverified_holding_action_coverage"] == 1
    assert not verified.spin_offs
    assert "WAB" not in verified.opens


@pytest.mark.parametrize(
    "tamper",
    [
        "child_symbol",
        "child_permno",
        "missing_eve",
        "wrong_eve_date",
        "eve_crsp_mismatch",
        "mark_crsp_divergence",
    ],
)
def test_spin_off_child_identity_and_marks_reconciliation_are_required(
    spin_off_bundle: tuple[Path, dict[str, Any], pd.DatetimeIndex], tamper: str
) -> None:
    """Right ratio and value still stay blocked on mismatched child identity or marks."""
    path, record, sessions = spin_off_bundle
    mark_path = Path(record["child_marks"]["path"])
    marks_doc = json.loads(mark_path.read_text())
    if tamper == "child_symbol":
        record["child"] = "OTHER"
    elif tamper == "child_permno":
        record["child_permno"] = 99999
    else:
        if tamper == "missing_eve":
            marks_doc["marks"] = marks_doc["marks"][1:]
        elif tamper == "wrong_eve_date":
            marks_doc["marks"][0]["date"] = "2019-02-22"
        elif tamper == "eve_crsp_mismatch":
            marks_doc["marks"][0]["crsp_close"] = 78.06001
        else:
            marks_doc["marks"][1]["crsp_close"] = 73.0
        mark_path.write_text(json.dumps(marks_doc))
        record["child_marks"].update(file_record(mark_path))
    path.write_text(json.dumps([record]))
    if tamper != "wrong_eve_date":
        with pytest.raises(ValueError):
            inputs.load_spin_offs(path)
    verified = inputs.verified_stock_inputs(
        path.parent, [], sessions, {}, path.parent / "cash.json", path
    )
    assert not verified.evidence["passed"]
    assert verified.evidence["unverified_holding_action_coverage"] == 1
    assert not verified.spin_offs
    assert record["child"] not in verified.opens


def test_recovery_carries_only_dated_archive_diagnostics_from_the_pinned_baseline() -> None:
    """Keep historical archive leads separate from the new registered quote check."""
    baseline = json.loads((inputs.STUDY / "_stock_price_verification.json").read_text())
    excluded = next(row for row in baseline["events"] if row["exclusion_reason"])
    inventory, details = inputs._retained_archive_diagnostics(inputs.STUDY, [excluded])
    assert inventory["count_scope"] == "baseline exclusions"
    assert details == {excluded["index"]: excluded["independent_archive_leads"]}
    with pytest.raises(ValueError, match="Archived diagnostic dates differ"):
        inputs._retained_archive_diagnostics(inputs.STUDY, [{**excluded, "exit_day": "2025-01-01"}])


@pytest.mark.parametrize(
    ("passing", "recover_gap", "status"),
    [
        (119, False, "price_gate_failed"),
        (120, False, "price_gate_passed_actions_still_required"),
        (120, True, "price_gate_passed_actions_still_required"),
    ],
)
def test_verification_gate_counts_only_accepted_execution_pairs(
    passing: int, recover_gap: bool, status: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    monkeypatch.setattr(
        inputs,
        "_retained_archive_diagnostics",
        lambda _, excluded: ({}, {row["index"]: {} for row in excluded}),
    )
    options = {}
    if recover_gap:
        gap = passing - 1
        events[gap]["symbol"] = "REC"
        saved["events"][gap] = {
            **saved["events"][gap],
            "yahoo_open": None,
            "yahoo_entry_close": None,
            "yahoo_exit_close": None,
        }
        for check in (
            "yahoo_open_and_exit_close",
            "both_closes_compared",
            "both_closes_within_one_percent",
        ):
            saved["checks"][check] -= 1
        retained = {"status": "captured"}
        monkeypatch.setattr(
            inputs, "_endpoint_prices", lambda rec: (chart if rec == retained else {}, [])
        )
        monkeypatch.setattr(inputs, "_supplemental_records", lambda *_: ({gap: retained}, {}))
        options["supplemental_capture"] = tmp_path / "MANIFEST.json"
    result = inputs.verify_stock_prices(tmp_path, **options)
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
    if recover_gap:
        assert result["events"][0]["yahoo_capture"] == {"status": "captured"}
        assert "supplemental_yahoo_capture" not in result["events"][0]
        assert result["events"][passing - 1]["execution_price_pair_verified"]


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


def test_chart_cash_check_uses_the_registered_capture_window(tmp_path: Path) -> None:
    """An action beyond capture cannot invalidate the held quote and cash history."""
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "session,Open,Close,Adj Close,Dividends,Stock Splits\n2025-06-27,98.0,101.0,101.0,0.0,0.0\n"
    )
    chart_path = tmp_path / "sample-chart.json"
    raw = {
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": [int(datetime.fromisoformat("2025-06-27T13:30:00+00:00").timestamp())],
        "indicators": {"quote": [{"open": [98.0], "close": [101.0]}]},
        "events": {"dividends": {"pay": {"date": 1751376600, "amount": 0.04}}},
    }
    chart_path.write_text(json.dumps({"chart": {"result": [raw]}}))
    record = {
        "status": "captured",
        "rows": 1,
        "file": {"path": str(csv_path)},
        "raw_response": {"path": str(chart_path)},
    }
    quotes, _ = inputs._endpoint_prices(record, cash=True)
    assert quotes["2025-06-27"]["chart_cash_dividend"] == 0.0
    raw["events"]["dividends"]["pay"]["date"] = int(
        datetime.fromisoformat("2025-06-30T13:30:00+00:00").timestamp()
    )
    chart_path.write_text(json.dumps({"chart": {"result": [raw]}}))
    with pytest.raises(ValueError, match="omits chart distribution sessions"):
        inputs._endpoint_prices(record, cash=True)
