"""Tests for the historical B5/C8 capture ledger builder and calibration prefix writer."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, time
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal
import pytest

from ggTrader.lab.etf_capture import PublishedRevision, _canonical, capture_raw, verify_ledger
from ggTrader.lab.etf_provider_adapter import (
    resolve_b5_session_bundles,
    resolve_c8_session_bundles,
)
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import b5_c8_hist_ledger as hist  # noqa: E402

pytestmark = pytest.mark.study

EASTERN = ZoneInfo("America/New_York")
RESEARCH_ACCOUNTING_ALLOWED_FACTS_KEYS = {
    "eligible_fraction",
    "available",
    "source",
    "revision",
    "ordinary",
    "complete_holding_history",
    "no_diminished_risk",
}


def _nyse_days(start: str, end: str) -> list[date]:
    """Return ordered NYSE trading session dates between start and end inclusive."""
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return [ts.date() for ts in schedule.index]


def test_build_historical_ledger_writes_verifiable_chain_and_sidecar(tmp_path: Path) -> None:
    """Built B5 and C8 ledgers verify cryptographically and resolve through the live adapters."""
    # Window crosses year-end 2024 -> 2025 so we exercise both in-year and cross-year dividends.
    sessions = _nyse_days("2024-12-19", "2025-01-10")
    assert date(2024, 12, 20) in sessions
    assert date(2025, 1, 3) in sessions

    b5_prices = {
        "SPY": [
            hist.HistoricalBar(day, 580.0 + i, 581.0 + i, "test_raw")
            for i, day in enumerate(sessions)
        ],
        "BIL": [hist.HistoricalBar(day, 91.50, 91.55, "test_raw") for day in sessions],
    }
    b5_dividends = {
        "SPY": [
            hist.HistoricalDividend(
                ex_date=date(2024, 12, 20),
                pay_date=date(2025, 1, 3),
                cash_amount=1.96,
                issuer="state_street",
                eligible_fraction=0.95,
                ordinary=1.96,
                tax_basis="modeled_issuer_qdi",
                record_date=date(2024, 12, 20),
                declaration_date=date(2024, 12, 19),
            )
        ],
        "BIL": [
            hist.HistoricalDividend(
                ex_date=date(2024, 12, 23),
                pay_date=date(2024, 12, 27),
                cash_amount=0.35,
                issuer="state_street",
                eligible_fraction=0.0,
                ordinary=0.35,
                tax_basis="modeled_treasury_ordinary",
                record_date=date(2024, 12, 23),
            )
        ],
    }

    b5_root = tmp_path / "b5_ledger"
    b5_pin_file = tmp_path / "b5_pin.json"
    b5_pin = hist.build_historical_ledger(
        b5_root,
        b5_pin_file,
        prices=b5_prices,
        dividends=b5_dividends,
        splits={"SPY": [], "BIL": []},
        source_name="unit_test_b5",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )

    assert (b5_root / "observations.jsonl").is_file()
    assert b5_pin_file.is_file()
    pin_payload = json.loads(b5_pin_file.read_text(encoding="utf-8"))
    assert pin_payload["ledger_pin"] == b5_pin
    assert isinstance(pin_payload["updated_at"], str) and pin_payload["updated_at"]

    verified_b5 = verify_ledger(b5_root, expected_pin=b5_pin)
    assert len(verified_b5) == b5_pin["record_count"]

    b5_bundles = resolve_b5_session_bundles(
        b5_root,
        expected_pin=b5_pin,
        instruments=("SPY", "BIL"),
        sessions=[
            (
                day,
                datetime.combine(day, time(9, 0), EASTERN),
                datetime.combine(day, time(20, 30), EASTERN),
                datetime.combine(day, time(20, 30), EASTERN),
            )
            for day in sessions
        ],
    )
    assert len(b5_bundles) == len(sessions)

    by_day = {bundle.session_date: bundle for bundle in b5_bundles}
    spy_ex_bundle = by_day[date(2024, 12, 20)]
    assert len(spy_ex_bundle.morning_actions.distributions) == 1
    spy_dist = spy_ex_bundle.morning_actions.distributions[0]
    assert spy_dist["instrument"] == "SPY"
    assert spy_dist["per_share"] == pytest.approx(1.96)
    assert spy_dist["issuer"] == "ric"
    assert spy_dist["ric_facts"]["declaration"] == "2024-12-19"
    assert spy_dist["ric_facts"]["record"] == "2024-12-20"

    spy_pay_bundle = by_day[date(2025, 1, 3)]
    spy_receipts = [r for r in spy_pay_bundle.morning_actions.receipts if r["instrument"] == "SPY"]
    spy_classes = [
        c for c in spy_pay_bundle.morning_actions.classifications if c["instrument"] == "SPY"
    ]
    assert len(spy_receipts) == 1
    assert spy_receipts[0]["observed_per_share"] == pytest.approx(1.96)
    assert len(spy_classes) == 1
    assert spy_classes[0]["character"] == "qualified"
    assert spy_classes[0]["classification"]["available"] == "2025-01-03"
    assert set(spy_classes[0]["classification"]) <= RESEARCH_ACCOUNTING_ALLOWED_FACTS_KEYS

    # C8 ledger with SSO split, cross-year dividend, and include_settlements=False.
    c8_prices = {
        "SPY": b5_prices["SPY"],
        "SSO": [
            hist.HistoricalBar(day, 80.0 + i * 0.5, 80.5 + i * 0.5, "test_raw")
            for i, day in enumerate(sessions)
        ],
    }
    c8_splits = {
        "SPY": [],
        "SSO": [
            hist.HistoricalSplit(
                effective_date=date(2024, 12, 24),
                split_from=1.0,
                split_to=2.0,
                issuer="proshares",
            )
        ],
    }
    c8_dividends = {
        "SPY": b5_dividends["SPY"],
        "SSO": [
            hist.HistoricalDividend(
                ex_date=date(2024, 12, 23),
                pay_date=date(2025, 1, 2),
                cash_amount=0.14,
                issuer="proshares",
                eligible_fraction=0.0,
                ordinary=0.14,
                tax_basis="modeled_proshares_ordinary",
                record_date=date(2024, 12, 23),
            )
        ],
    }

    c8_root = tmp_path / "c8_ledger"
    c8_pin_file = tmp_path / "c8_pin.json"
    c8_pin = hist.build_historical_ledger(
        c8_root,
        c8_pin_file,
        prices=c8_prices,
        dividends=c8_dividends,
        splits=c8_splits,
        source_name="unit_test_c8",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )
    verified_c8 = verify_ledger(c8_root, expected_pin=c8_pin)
    assert any(rec["record_kind"] == "declaration" for rec in verified_c8)
    assert not any(rec["record_kind"] in ("receipt", "classification") for rec in verified_c8)

    c8_bundles = resolve_c8_session_bundles(
        c8_root,
        expected_pin=c8_pin,
        instruments=("SPY", "SSO"),
        sessions=[(day, datetime.combine(day, time(20, 30), EASTERN)) for day in sessions],
    )
    assert len(c8_bundles) == len(sessions)
    c8_by_day = {bundle.session_date: bundle for bundle in c8_bundles}
    split_bundle = c8_by_day[date(2024, 12, 24)]
    assert len(split_bundle.splits) == 1
    assert split_bundle.splits[0]["instrument"] == "SSO"
    assert split_bundle.splits[0]["ratio"] == pytest.approx(2.0)
    assert split_bundle.classifications == ()


def test_build_spy_calibration_prefix_ends_strictly_before_eval_start(tmp_path: Path) -> None:
    """Prefix takes strictly the last 273 closes before eval_start with exact split/div math."""
    all_days = _nyse_days("2024-01-02", "2025-06-30")
    assert len(all_days) >= 310
    eval_start = all_days[280]

    # Build deterministic bars with a split and a dividend inside the 273-close window.
    window_start_idx = 280 - 273  # index 7 .. 279 inclusive (273 sessions)
    split_day = all_days[window_start_idx + 50]
    div_day = all_days[window_start_idx + 120]

    bars: list[hist.HistoricalBar] = []
    for idx, day in enumerate(all_days[:295]):
        close_price = 400.0 + idx * 0.5
        if day >= split_day:
            close_price /= 2.0
        bars.append(hist.HistoricalBar(day, close_price - 0.25, close_price, "test_spy"))

    dividends = [
        hist.HistoricalDividend(
            ex_date=div_day,
            pay_date=div_day,
            cash_amount=1.75,
            issuer="state_street",
            eligible_fraction=0.95,
            ordinary=1.75,
            tax_basis="modeled_qdi",
        )
    ]
    splits = [
        hist.HistoricalSplit(
            effective_date=split_day,
            split_from=1.0,
            split_to=2.0,
            issuer="state_street",
        )
    ]

    out_path = tmp_path / "spy_prefix.json"
    written = hist.build_spy_calibration_prefix(
        bars,
        dividends,
        splits,
        eval_start=eval_start,
        out_path=out_path,
        count=273,
    )
    assert written == out_path
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    expected_sessions = [d.isoformat() for d in all_days[window_start_idx:280]]
    assert payload["sessions"] == expected_sessions
    assert len(payload["sessions"]) == 273
    assert len(payload["returns"]) == 272
    assert date.fromisoformat(payload["sessions"][-1]) < eval_start

    # Check exact return at split_day and div_day.
    window_bars = bars[window_start_idx:280]
    split_pos = 50
    expected_split_ret = (
        window_bars[split_pos].close_price * 2.0 / window_bars[split_pos - 1].close_price - 1.0
    )
    assert payload["returns"][split_pos - 1] == pytest.approx(expected_split_ret, rel=0, abs=1e-12)

    div_pos = 120
    expected_div_ret = (window_bars[div_pos].close_price + 1.75) / window_bars[
        div_pos - 1
    ].close_price - 1.0
    assert payload["returns"][div_pos - 1] == pytest.approx(expected_div_ret, rel=0, abs=1e-12)

    # Check exact SHA-256 matching volatility_signal.compute_prefix_sha256 contract.
    canonical = json.dumps(
        {"sessions": payload["sessions"], "returns": payload["returns"]},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert payload["sha256"] == hashlib.sha256(canonical).hexdigest()

    # Fewer than count sessions strictly before eval_start must raise ValueError.
    with pytest.raises(ValueError, match="273"):
        hist.build_spy_calibration_prefix(
            bars[:200],
            dividends,
            splits,
            eval_start=eval_start,
            out_path=tmp_path / "short_prefix.json",
            count=273,
        )


def test_rejects_live_prospective_ledger_paths(tmp_path: Path) -> None:
    """Guard refuses any target inside data/b5_option_a or data/c8_option_a."""
    forbidden = [
        Path("data/b5_option_a"),
        Path("data/b5_option_a/pilot-2024-12-10-2026-12-09"),
        Path("data/c8_option_a"),
        Path("data/c8_option_a/pilot-latest.json"),
        tmp_path / "data" / "b5_option_a" / "ledger",
        tmp_path / "data" / "c8_option_a" / "pin.json",
        tmp_path / "data" / "b5_c8_historical" / ".." / "b5_option_a" / "escape",
    ]
    for path in forbidden:
        with pytest.raises(ValueError, match="prospective"):
            hist.validate_safe_historical_path(path)

    sessions = _nyse_days("2025-01-02", "2025-01-06")
    prices = {
        "SPY": [hist.HistoricalBar(d, 500.0, 501.0, "test") for d in sessions],
        "BIL": [hist.HistoricalBar(d, 91.5, 91.5, "test") for d in sessions],
    }

    with pytest.raises(ValueError, match="prospective"):
        hist.build_historical_ledger(
            tmp_path / "data" / "b5_option_a" / "bad_ledger",
            tmp_path / "safe_pin.json",
            prices=prices,
            dividends={},
            splits={},
            source_name="test",
            instruments=("SPY", "BIL"),
        )

    with pytest.raises(ValueError, match="prospective"):
        hist.build_historical_ledger(
            tmp_path / "safe_ledger",
            tmp_path / "data" / "c8_option_a" / "bad_pin.json",
            prices=prices,
            dividends={},
            splits={},
            source_name="test",
            instruments=("SPY", "BIL"),
        )

    with pytest.raises(ValueError, match="prospective"):
        hist.build_spy_calibration_prefix(
            prices["SPY"],
            [],
            [],
            eval_start=date(2025, 1, 7),
            out_path=tmp_path / "data" / "b5_option_a" / "prefix.json",
            count=2,
        )


def test_historical_classification_handles_pre_2010_bil_rows_explicitly(tmp_path: Path) -> None:
    """Pre-2010 BIL STCG distributions emit valid conservative modeled classifications."""
    sessions = _nyse_days("2008-12-26", "2009-01-05")
    assert date(2008, 12, 29) in sessions
    assert date(2008, 12, 31) in sessions

    prices = {
        "SPY": [hist.HistoricalBar(d, 87.0, 88.0, "a23_test") for d in sessions],
        "BIL": [hist.HistoricalBar(d, 91.70, 91.72, "a23_test") for d in sessions],
    }
    dividends = {
        "SPY": [],
        "BIL": [
            hist.HistoricalDividend(
                ex_date=date(2008, 12, 29),
                pay_date=date(2008, 12, 31),
                cash_amount=0.0215,
                issuer="state_street",
                eligible_fraction=0.0,
                ordinary=0.0,
                stcg=0.0215,
                ltcg=0.0,
                tax_basis="modeled_pre_2010_bil_stcg_as_ordinary_37pct",
                record_date=date(2008, 12, 29),
            )
        ],
    }

    ledger_root = tmp_path / "bil_2008_ledger"
    pin_file = tmp_path / "bil_2008_pin.json"
    pin = hist.build_historical_ledger(
        ledger_root,
        pin_file,
        prices=prices,
        dividends=dividends,
        splits={"SPY": [], "BIL": []},
        source_name="a23_test",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )

    verify_ledger(ledger_root, expected_pin=pin)
    bundles = resolve_b5_session_bundles(
        ledger_root,
        expected_pin=pin,
        instruments=("SPY", "BIL"),
        sessions=[
            (
                day,
                datetime.combine(day, time(9, 0), EASTERN),
                datetime.combine(day, time(20, 30), EASTERN),
                datetime.combine(day, time(20, 30), EASTERN),
            )
            for day in sessions
        ],
    )
    by_day = {b.session_date: b for b in bundles}
    pay_bundle = by_day[date(2008, 12, 31)]

    assert len(pay_bundle.morning_actions.receipts) == 1
    assert pay_bundle.morning_actions.receipts[0]["observed_per_share"] == pytest.approx(0.0215)

    assert len(pay_bundle.morning_actions.classifications) == 1
    cls = pay_bundle.morning_actions.classifications[0]
    assert cls["character"] == "unqualified"
    assert cls["ordinary"] == pytest.approx(0.0)
    assert cls["stcg"] == pytest.approx(0.0215)
    assert cls["ltcg"] == pytest.approx(0.0)
    assert cls["eligible_fraction"] == pytest.approx(0.0)
    assert cls["tax_basis"] == "modeled_pre_2010_bil_stcg_as_ordinary_37pct"

    facts = cls["classification"]
    assert set(facts) <= RESEARCH_ACCOUNTING_ALLOWED_FACTS_KEYS
    assert facts["ordinary"] is True
    assert facts["eligible_fraction"] == pytest.approx(0.0)
    assert facts["available"] == "2008-12-31"


def test_ledger_validates_inputs_and_skips_future_settlements(tmp_path: Path) -> None:
    """Reject mismatched dates or pay_date < ex_date; omit settlements past last price bar."""
    sessions = _nyse_days("2025-01-02", "2025-01-06")
    spy_bars = [hist.HistoricalBar(d, 580.0, 581.0, "test") for d in sessions]
    bil_bars = [hist.HistoricalBar(d, 91.5, 91.55, "test") for d in sessions]

    # Mismatched session dates between instruments must raise ValueError.
    with pytest.raises(ValueError, match="session"):
        hist.build_historical_ledger(
            tmp_path / "mismatch",
            tmp_path / "mismatch_pin.json",
            prices={"SPY": spy_bars, "BIL": bil_bars[:-1]},
            dividends={},
            splits={},
            source_name="test",
            instruments=("SPY", "BIL"),
        )

    # pay_date < ex_date must raise ValueError.
    bad_div = hist.HistoricalDividend(
        ex_date=sessions[1],
        pay_date=sessions[0],
        cash_amount=0.5,
        issuer="state_street",
        eligible_fraction=0.0,
        ordinary=0.5,
        tax_basis="test",
    )
    with pytest.raises(ValueError, match="pay_date"):
        hist.build_historical_ledger(
            tmp_path / "bad_pay",
            tmp_path / "bad_pay_pin.json",
            prices={"SPY": spy_bars, "BIL": bil_bars},
            dividends={"BIL": [bad_div]},
            splits={},
            source_name="test",
            instruments=("SPY", "BIL"),
        )

    # Dividend whose pay_date falls after the last price session omits receipt & classification.
    future_div = hist.HistoricalDividend(
        ex_date=sessions[-1],
        pay_date=date(2025, 1, 20),
        cash_amount=0.40,
        issuer="state_street",
        eligible_fraction=0.0,
        ordinary=0.40,
        tax_basis="modeled_ordinary",
    )
    ledger_root = tmp_path / "future_pay"
    pin = hist.build_historical_ledger(
        ledger_root,
        tmp_path / "future_pay_pin.json",
        prices={"SPY": spy_bars, "BIL": bil_bars},
        dividends={"BIL": [future_div]},
        splits={},
        source_name="test",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )
    verified = verify_ledger(ledger_root, expected_pin=pin)
    assert any(r["record_kind"] == "distribution" for r in verified)
    assert not any(r["record_kind"] in ("receipt", "classification") for r in verified)


def test_eodhd_protocol_is_defined() -> None:
    """EodhdHistoricalSource protocol exists as a typed stub for future paid integration."""
    assert issubclass(hist.EodhdHistoricalSource, Protocol)
    for method in ("fetch_bars", "fetch_dividends", "fetch_splits"):
        assert hasattr(hist.EodhdHistoricalSource, method)


def test_ledger_bytes_match_capture_raw_record_for_record(tmp_path: Path) -> None:
    """Fast O(N) historical ledger writer matches repeated capture_raw calls byte-for-byte."""
    sessions = _nyse_days("2025-01-02", "2025-01-06")
    prices = {
        "SPY": [hist.HistoricalBar(d, 580.0 + i, 581.0 + i, "raw") for i, d in enumerate(sessions)],
        "BIL": [hist.HistoricalBar(d, 91.5, 91.55, "raw") for d in sessions],
    }
    dividends = {
        "SPY": [],
        "BIL": [
            hist.HistoricalDividend(
                ex_date=sessions[0],
                pay_date=sessions[1],
                cash_amount=0.33,
                issuer="state_street",
                eligible_fraction=0.0,
                ordinary=0.33,
                tax_basis="modeled_ordinary",
            )
        ],
    }

    fast_root = tmp_path / "fast"
    pin = hist.build_historical_ledger(
        fast_root,
        tmp_path / "fast_pin.json",
        prices=prices,
        dividends=dividends,
        splits={},
        source_name="parity_test",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )

    ref_root = tmp_path / "ref"
    records = verify_ledger(fast_root, expected_pin=pin)
    for rec in records:
        raw_bytes = (fast_root / rec["raw_blob"]).read_bytes()
        observed = datetime.fromisoformat(rec["observed_at_utc"])
        published = datetime.fromisoformat(rec["published_at_utc"])
        capture_raw(
            ref_root,
            instrument=rec["instrument"],
            record_kind=rec["record_kind"],
            source=rec["source"],
            source_id=rec["source_id"],
            observed_at=observed,
            raw=raw_bytes,
            publication=PublishedRevision(published_at=published, raw_sha256=rec["raw_sha256"]),
        )

    assert (fast_root / "observations.jsonl").read_bytes() == (
        ref_root / "observations.jsonl"
    ).read_bytes()
    assert (fast_root / "manifest.json").read_bytes() == (ref_root / "manifest.json").read_bytes()
    assert _canonical(verify_ledger(fast_root, expected_pin=pin)) == _canonical(
        verify_ledger(ref_root, expected_pin=pin)
    )
