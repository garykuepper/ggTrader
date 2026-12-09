"""Synthetic acceptance fixtures for the isolated ETF capture contract."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab.etf_capture import (
    CaptureError,
    ExecutionReference,
    PublishedRevision,
    capture_raw,
    ledger_pin,
    order_quantity,
    read_action_coverage_v1,
    require_action_coverage,
    require_as_of,
    select_revision,
    split_position,
    total_return_from_adjusted,
    total_return_from_raw,
    verify_ledger,
)
from ggTrader.lab.etf_provider_contract import raw_tiingo_prices, require_payable_date

START = "2026-01-01"
END = "2026-01-31"
DECISION_AT = datetime(2026, 2, 1, tzinfo=timezone.utc)
LATER = datetime(2026, 2, 2, tzinfo=timezone.utc)


def test_tiingo_raw_fields_cannot_be_replaced_with_adjusted_fields() -> None:
    """Only the documented unadjusted fields can supply the price pair."""
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"adjOpen": 49, "adjClose": 50})
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"open": 49, "close": 50, "adjusted": True})
    for label in ("true", 1, None):
        with pytest.raises(CaptureError, match="raw open and close"):
            raw_tiingo_prices({"open": 49, "close": 50, "adjusted": label})
    assert raw_tiingo_prices({"open": 98, "close": 100, "adjusted": False}) == (98, 100)
    assert raw_tiingo_prices({"open": 98, "close": 100, "adjOpen": 49, "adjClose": 50}) == (98, 100)


def test_c8_provider_contract_rejects_missing_raw_open_or_split_adjusted_close() -> None:
    """Reject incomplete or split-adjusted C8 execution prices."""
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"open": None, "close": 500.0, "adjusted": False})
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"open": 499.0, "close": 500.0, "adjusted": True})


def test_payable_evidence_is_not_available_before_its_own_observation() -> None:
    """An ex-date and amount alone cannot establish a payable cash date."""
    distribution = {
        "source": "issuer",
        "event_id": "d1",
        "instrument": "SPY",
        "ex_date": "2026-01-10",
    }
    payable = {
        "source": "issuer",
        "event_id": "d1",
        "instrument": "SPY",
        "payable_date": "2026-01-20",
        "available_at": LATER,
    }
    with pytest.raises(CaptureError, match="payable"):
        require_payable_date(distribution, None, as_of=DECISION_AT)
    with pytest.raises(CaptureError, match="payable"):
        require_payable_date(distribution, payable, as_of=DECISION_AT)
    assert require_payable_date(distribution, payable, as_of=LATER).isoformat() == "2026-01-20"
    with pytest.raises(CaptureError, match="payable"):
        require_payable_date(distribution, {**payable, "event_id": "d2"}, as_of=LATER)
    with pytest.raises(CaptureError, match="payable"):
        require_payable_date(distribution, {**payable, "instrument": "BIL"}, as_of=LATER)


def _capture_coverage(
    tmp_path,
    instrument,
    stream,
    *,
    events=(),
    start=START,
    end=END,
    source="fixture issuer archive",
    observed_at=DECISION_AT,
):
    evidence = {
        "stream": stream,
        "start_date": start,
        "end_date": end,
        "complete": True,
        "events": list(events),
    }
    return capture_raw(
        tmp_path,
        instrument=instrument,
        record_kind="action_coverage",
        source=source,
        source_id=f"{instrument}-{stream}-coverage-{start}-{end}",
        observed_at=observed_at,
        raw=json.dumps(evidence, sort_keys=True).encode(),
    )


def test_missing_split_and_distribution_fail_through_verified_read_path(tmp_path) -> None:
    records = [_capture_coverage(tmp_path, "SPY", "distribution")]
    with pytest.raises(CaptureError, match="SPY:split"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )

    records.append(_capture_coverage(tmp_path, "SPY", "split"))
    with pytest.raises(CaptureError, match="SSO:split"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )

    records.extend(
        _capture_coverage(tmp_path, instrument, stream)
        for instrument, stream in (
            ("SSO", "split"),
            ("SSO", "distribution"),
            ("BIL", "split"),
        )
    )
    with pytest.raises(CaptureError, match="BIL:distribution"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_explicit_no_action_interval_is_covered_by_same_read_path(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            records.append(_capture_coverage(tmp_path, instrument, stream))

    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=ledger_pin(records)
    )
    assert actions == {}


def test_action_coverage_resolves_ids_to_same_instrument_action_and_effective_date(
    tmp_path,
) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            events = ["SPY-div-1"] if instrument == "SPY" and stream == "distribution" else []
            records.append(_capture_coverage(tmp_path, instrument, stream, events=events))
    event_record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="distribution",
        source="fixture issuer archive",
        source_id="SPY-div-1",
        observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        raw=json.dumps(
            {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
        ).encode(),
    )
    records.append(event_record)

    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=ledger_pin(records)
    )
    assert actions["SPY:distribution"] == [
        {
            "instrument": "SPY",
            "record_kind": "distribution",
            "source": "fixture issuer archive",
            "source_id": "SPY-div-1",
            "record_sha256": event_record["record_sha256"],
        }
    ]


@pytest.mark.parametrize(
    ("stream", "action_kind", "provider_a", "provider_b"),
    [
        (
            "distribution",
            "distribution",
            {"amount": 1, "tax_character": "ordinary"},
            {"amount": 2, "tax_character": "ordinary"},
        ),
        (
            "distribution",
            "distribution",
            {"amount": 1, "tax_character": "ordinary"},
            {"amount": 1, "tax_character": "qualified"},
        ),
        ("split", "split", {"ratio": 2}, {"ratio": 3}),
    ],
)
def test_action_coverage_rejects_same_date_economic_disagreement(
    tmp_path, stream, action_kind, provider_a, provider_b
) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            covered_stream,
            events=["same-date-action"] if instrument == "SPY" and covered_stream == stream else [],
            source="provider A",
        )
        for instrument in ("SPY", "SSO", "BIL")
        for covered_stream in ("split", "distribution")
    ]
    records.append(
        _capture_coverage(
            tmp_path,
            "SPY",
            stream,
            events=["same-date-action"],
            source="provider B",
        )
    )
    records.extend(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind=action_kind,
            source=source,
            source_id="same-date-action",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {
                    "effective_date": "2026-01-15",
                    **(provider_a if source == "provider A" else provider_b),
                }
            ).encode(),
        )
        for source in ("provider A", "provider B")
    )

    with pytest.raises(CaptureError, match="conflicting action coverage"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_action_result_pins_source_when_providers_reuse_event_id(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["reused-id"] if instrument == "SPY" and stream == "distribution" else [],
            source="provider A" if instrument == "SPY" and stream == "distribution" else "archive",
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    selected_record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="distribution",
        source="provider A",
        source_id="reused-id",
        observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        raw=json.dumps(
            {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
        ).encode(),
    )
    records.append(selected_record)
    records.append(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="distribution",
            source="provider B",
            source_id="reused-id",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-01-15", "amount": 2, "tax_character": "qualified"}
            ).encode(),
        )
    )

    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=ledger_pin(records)
    )

    assert actions["SPY:distribution"] == [
        {
            "instrument": "SPY",
            "record_kind": "distribution",
            "source": "provider A",
            "source_id": "reused-id",
            "record_sha256": selected_record["record_sha256"],
        }
    ]


def test_action_coverage_rejects_overlapping_narrower_empty_claim(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            events = ["SPY-div-1"] if instrument == "SPY" and stream == "distribution" else []
            records.append(_capture_coverage(tmp_path, instrument, stream, events=events))
    records.append(
        _capture_coverage(
            tmp_path,
            "SPY",
            "distribution",
            events=(),
            start="2026-01-10",
            end="2026-01-20",
        )
    )
    records.append(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="distribution",
            source="fixture issuer archive",
            source_id="SPY-div-1",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
            ).encode(),
        )
    )

    with pytest.raises(CaptureError, match="conflicting action coverage"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_action_coverage_does_not_treat_reused_ids_as_same_event_across_sources(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            events = ["reused-id"] if instrument == "SPY" and stream == "distribution" else []
            records.append(
                _capture_coverage(
                    tmp_path,
                    instrument,
                    stream,
                    events=events,
                    source="provider A",
                )
            )
    records.extend(
        [
            _capture_coverage(
                tmp_path,
                "SPY",
                "distribution",
                events=["reused-id"],
                source="provider B",
            ),
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="distribution",
                source="provider A",
                source_id="reused-id",
                observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
                raw=json.dumps(
                    {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
                ).encode(),
            ),
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="distribution",
                source="provider B",
                source_id="reused-id",
                observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
                raw=json.dumps(
                    {"effective_date": "2026-01-20", "amount": 1, "tax_character": "ordinary"}
                ).encode(),
            ),
        ]
    )

    with pytest.raises(CaptureError, match="conflicting action coverage"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_action_coverage_rejects_missing_event_record(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            events = ["missing-event"] if instrument == "SPY" and stream == "distribution" else []
            records.append(_capture_coverage(tmp_path, instrument, stream, events=events))

    with pytest.raises(CaptureError, match="missing action event.*missing-event"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


@pytest.mark.parametrize(("instrument", "record_kind"), [("SSO", "distribution"), ("SPY", "split")])
def test_action_coverage_rejects_event_from_different_instrument_or_action(
    tmp_path, instrument, record_kind
) -> None:
    records = []
    for coverage_instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            events = (
                ["wrong-target"]
                if coverage_instrument == "SPY" and stream == "distribution"
                else []
            )
            records.append(_capture_coverage(tmp_path, coverage_instrument, stream, events=events))
    records.append(
        capture_raw(
            tmp_path,
            instrument=instrument,
            record_kind=record_kind,
            source="fixture issuer archive",
            source_id="wrong-target",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
            ).encode(),
        )
    )

    with pytest.raises(CaptureError, match="missing action event.*wrong-target"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_action_coverage_rejects_event_with_wrong_action_or_date(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            is_spy_distribution = instrument == "SPY" and stream == "distribution"
            events = ["outside-request"] if is_spy_distribution else []
            records.append(
                _capture_coverage(
                    tmp_path,
                    instrument,
                    stream,
                    events=events,
                    start="2025-12-01" if is_spy_distribution else START,
                    end="2026-02-28" if is_spy_distribution else END,
                )
            )
    records.append(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="distribution",
            source="fixture issuer archive",
            source_id="outside-request",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-02-01", "amount": 1, "tax_character": "ordinary"}
            ).encode(),
        )
    )

    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=ledger_pin(records)
    )
    assert "SPY:distribution" not in actions


def test_action_coverage_requires_dated_interval_and_source_evidence(tmp_path) -> None:
    records = [_capture_coverage(tmp_path, "SPY", "split", start="2026-01-10", end=END)]
    with pytest.raises(CaptureError, match="SPY:split"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_split_preserves_position_value_and_aggregate_basis() -> None:
    shares, price, basis = split_position(10, 80, 80, 2)
    assert (shares, price, basis) == (20, 40, 40)
    assert shares * price == 800
    assert shares * basis == 800


def test_split_aware_return_across_boundary_does_not_double_count() -> None:
    # The 2:1 split converts the prior $80 close to $40; $40 after split is a flat return.
    adjusted_shares, split_adjusted_prior, _ = split_position(1, 80, 80, 2)
    assert adjusted_shares == 2
    assert total_return_from_raw(split_adjusted_prior, 40, 0) == pytest.approx(0)


def test_raw_distribution_and_adjusted_close_returns_cannot_mix_basis() -> None:
    assert total_return_from_raw(100, 99, 1) == pytest.approx(0)
    assert total_return_from_adjusted(100, 100) == pytest.approx(0)
    with pytest.raises(CaptureError, match="already includes distributions"):
        total_return_from_adjusted(100, 100, distribution=1)


def test_later_source_publication_does_not_override_observed_revision_time() -> None:
    raw = b"corrected revision"
    record = {
        "observed_at_utc": "2026-12-10T22:00:00+00:00",
        "published_at_utc": "2026-01-01T00:00:00+00:00",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "published_revision_sha256": hashlib.sha256(b"earlier revision").hexdigest(),
    }
    decision_at = datetime(2026, 12, 10, 21, 30, tzinfo=timezone.utc)
    with pytest.raises(CaptureError, match="not available"):
        require_as_of(record, decision_at)


def test_matching_but_malformed_publication_digest_does_not_establish_availability() -> None:
    record = {
        "observed_at_utc": "2026-12-10T22:00:00+00:00",
        "published_at_utc": "2026-12-10T20:00:00+00:00",
        "raw_sha256": "same-but-not-a-sha256",
        "published_revision_sha256": "same-but-not-a-sha256",
    }
    with pytest.raises(CaptureError, match="not available"):
        require_as_of(record, datetime(2026, 12, 10, 21, tzinfo=timezone.utc))


def test_exact_revision_publication_timestamp_can_establish_availability(tmp_path) -> None:
    raw = b"revision exactly identified"
    revision = hashlib.sha256(raw).hexdigest()
    record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-revision-1",
        observed_at=datetime(2026, 12, 10, 22, tzinfo=timezone.utc),
        publication=PublishedRevision(
            published_at=datetime(2026, 12, 10, 20, tzinfo=timezone.utc),
            raw_sha256=revision,
        ),
        raw=raw,
    )
    decision_at = datetime(2026, 12, 10, 21, tzinfo=timezone.utc)
    require_as_of(record, decision_at)


def test_revision_selection_uses_cutoff_and_only_exact_nonempty_publication_digest(
    tmp_path,
) -> None:
    first = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2026-12-10",
        observed_at=datetime(2026, 12, 10, 18, tzinfo=timezone.utc),
        publication=PublishedRevision(
            published_at=datetime(2026, 12, 10, 17, tzinfo=timezone.utc), raw_sha256=""
        ),
        raw=b"first revision",
    )
    second = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2026-12-10",
        observed_at=datetime(2026, 12, 10, 20, tzinfo=timezone.utc),
        publication=PublishedRevision(
            published_at=datetime(2026, 12, 10, 19, tzinfo=timezone.utc),
            raw_sha256=hashlib.sha256(b"second revision").hexdigest(),
        ),
        raw=b"second revision",
    )

    with pytest.raises(CaptureError, match="no matching revision"):
        select_revision(
            tmp_path,
            instrument="SPY",
            source="fixture",
            source_id="spy-2026-12-10",
            record_kind="daily_bar",
            decision_at=datetime(2026, 12, 10, 17, 30, tzinfo=timezone.utc),
            expected_pin=ledger_pin([first, second]),
        )
    first_chosen = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture",
        source_id="spy-2026-12-10",
        record_kind="daily_bar",
        decision_at=datetime(2026, 12, 10, 18, 30, tzinfo=timezone.utc),
        expected_pin=ledger_pin([first, second]),
    )
    assert first_chosen["raw_sha256"] == first["raw_sha256"]
    second_chosen = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture",
        source_id="spy-2026-12-10",
        record_kind="daily_bar",
        decision_at=datetime(2026, 12, 10, 19, 30, tzinfo=timezone.utc),
        expected_pin=ledger_pin([first, second]),
    )
    assert second_chosen["raw_sha256"] == second["raw_sha256"]


def test_revision_selection_rejects_unresolved_same_cutoff_conflict(tmp_path) -> None:
    observed_at = datetime(2026, 12, 10, 18, tzinfo=timezone.utc)
    records = [
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="daily_bar",
            source="fixture",
            source_id="spy-2026-12-10",
            observed_at=observed_at,
            raw=raw,
        )
        for raw in (b"revision A", b"revision B")
    ]
    with pytest.raises(CaptureError, match="unresolved revision conflict"):
        select_revision(
            tmp_path,
            instrument="SPY",
            source="fixture",
            source_id="spy-2026-12-10",
            record_kind="daily_bar",
            decision_at=datetime(2026, 12, 10, 19, tzinfo=timezone.utc),
            expected_pin=ledger_pin(records),
        )


def test_quantity_uses_dated_reference_and_later_fills_only_change_cash_cost() -> None:
    reference_at = datetime(2026, 12, 10, 20, tzinfo=timezone.utc)
    decision_at = datetime(2026, 12, 10, 21, tzinfo=timezone.utc)
    reference = ExecutionReference(price=100, price_basis="raw", available_at=reference_at)
    quantity = order_quantity(2_000, reference, decision_at=decision_at)
    assert quantity == 20
    assert [quantity * fill for fill in (90, 110)] == [1_800, 2_200]
    with pytest.raises(CaptureError, match="execution prices must be raw"):
        order_quantity(
            2_000,
            ExecutionReference(price=100, price_basis="adjusted", available_at=reference_at),
            decision_at=decision_at,
        )


def test_quantity_rejects_reference_available_after_decision() -> None:
    with pytest.raises(CaptureError, match="not available by the decision timestamp"):
        order_quantity(
            2_000,
            ExecutionReference(
                price=100,
                price_basis="raw",
                available_at=datetime(2026, 12, 10, 22, tzinfo=timezone.utc),
            ),
            decision_at=datetime(2026, 12, 10, 21, tzinfo=timezone.utc),
        )


def test_two_appends_are_verifiable_and_external_pin_detects_removed_tail(tmp_path) -> None:
    first = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-1",
        observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        raw=b"first immutable fixture",
    )
    second = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2",
        observed_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
        raw=b"second immutable fixture",
    )
    pin = {"record_count": 2, "final_record_sha256": second["record_sha256"]}
    assert second["previous_record_sha256"] == first["record_sha256"]
    assert verify_ledger(tmp_path, expected_pin=pin) == [first, second]

    ledger = tmp_path / "observations.jsonl"
    ledger.write_bytes(ledger.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(CaptureError, match="external ledger pin"):
        verify_ledger(tmp_path, expected_pin=pin)


def test_empty_ledger_and_interrupted_append_recover_before_next_append(tmp_path) -> None:
    ledger = tmp_path / "observations.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(b"")
    first = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-1",
        observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        raw=b"first immutable fixture",
    )
    with ledger.open("ab") as stream:
        stream.write(b'{"interrupted":')
    second = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2",
        observed_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
        raw=b"second immutable fixture",
    )
    assert second["previous_record_sha256"] == first["record_sha256"]
    assert len(verify_ledger(tmp_path, expected_pin=ledger_pin([first, second]))) == 2
    recovery_files = list((tmp_path / "recovery").glob("*.partial"))
    assert len(recovery_files) == 1
    assert recovery_files[0].read_bytes() == b'{"interrupted":'


def test_recovery_publish_interruption_is_retry_safe_before_ledger_truncation(
    tmp_path, monkeypatch
) -> None:
    import ggTrader.lab.etf_capture as capture

    ledger = tmp_path / "observations.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(b'{"interrupted":')
    real_sync = capture._sync_directory
    interrupted = False

    def fail_first_recovery_directory_sync(path):
        nonlocal interrupted
        if path.name == "recovery" and not interrupted:
            interrupted = True
            raise OSError("simulated interruption after recovery publish")
        real_sync(path)

    monkeypatch.setattr(capture, "_sync_directory", fail_first_recovery_directory_sync)
    with pytest.raises(OSError, match="simulated interruption"):
        capture._recover_interrupted_append(tmp_path)
    assert ledger.read_bytes() == b'{"interrupted":'
    published = list((tmp_path / "recovery").glob("*.partial"))
    assert len(published) == 1
    assert published[0].read_bytes() == b'{"interrupted":'

    capture._recover_interrupted_append(tmp_path)
    assert ledger.read_bytes() == b""


def test_recovery_parent_directory_sync_failure_keeps_ledger_for_retry(
    tmp_path, monkeypatch
) -> None:
    import ggTrader.lab.etf_capture as capture

    ledger = tmp_path / "observations.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(b'{"interrupted":')
    real_sync = capture._sync_directory
    interrupted = False

    def fail_first_parent_directory_sync(path):
        nonlocal interrupted
        if path == tmp_path and not interrupted:
            interrupted = True
            raise OSError("simulated parent directory fsync failure")
        real_sync(path)

    monkeypatch.setattr(capture, "_sync_directory", fail_first_parent_directory_sync)
    with pytest.raises(OSError, match="simulated parent directory fsync failure"):
        capture._recover_interrupted_append(tmp_path)
    assert ledger.read_bytes() == b'{"interrupted":'
    published = list((tmp_path / "recovery").glob("*.partial"))
    assert len(published) == 1
    assert published[0].read_bytes() == b'{"interrupted":'

    capture._recover_interrupted_append(tmp_path)
    assert ledger.read_bytes() == b""


def test_raw_blob_corruption_fails_verification(tmp_path) -> None:
    record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-1",
        observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        raw=b"immutable fixture bytes",
    )
    (tmp_path / record["raw_blob"]).write_bytes(b"modified fixture bytes")
    with pytest.raises(CaptureError, match="raw blob checksum mismatch"):
        verify_ledger(tmp_path, expected_pin=ledger_pin([record]))


def test_capture_rejects_changed_manifest(tmp_path) -> None:
    record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2026-12-01",
        observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        raw=b"immutable fixture bytes",
    )
    (tmp_path / "manifest.json").write_text('{"instruments":["SPY"]}\n')
    with pytest.raises(CaptureError, match="manifest identity"):
        verify_ledger(tmp_path, expected_pin=ledger_pin([record]))


def test_coverage_rejects_event_from_other_source(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["same-id"] if instrument == "SPY" and stream == "distribution" else [],
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    records.append(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="distribution",
            source="other provider",
            source_id="same-id",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
            ).encode(),
        )
    )
    with pytest.raises(CaptureError, match="missing action event"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_coverage_rejects_conflicting_claims(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["div-1"] if instrument == "SPY" and stream == "distribution" else [],
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    records.append(
        capture_raw(
            tmp_path,
            instrument="SPY",
            record_kind="distribution",
            source="fixture issuer archive",
            source_id="div-1",
            observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            raw=json.dumps(
                {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
            ).encode(),
        )
    )
    records.append(_capture_coverage(tmp_path, "SPY", "distribution"))
    with pytest.raises(CaptureError, match="conflicting action coverage"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_distinct_high_precision_action_values_conflict(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["event"] if instrument == "SPY" and stream == "distribution" else [],
            source="A",
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    records.append(_capture_coverage(tmp_path, "SPY", "distribution", events=["event"], source="B"))
    for source, amount in (("A", "1.00000000000000001"), ("B", "1.00000000000000002")):
        records.append(
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="distribution",
                source=source,
                source_id="event",
                observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
                raw=(
                    '{"effective_date":"2026-01-15","tax_character":"ordinary","amount":'
                    + amount
                    + "}"
                ).encode(),
            )
        )
    with pytest.raises(CaptureError, match="conflicting action coverage"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_duplicate_action_pins_earliest_observation(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["event"] if instrument == "SPY" and stream == "distribution" else [],
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    raw = b'{"effective_date":"2026-01-15","tax_character":"ordinary","amount":1}'
    for day in (10, 20):
        records.append(
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="distribution",
                source="fixture issuer archive",
                source_id="event",
                observed_at=datetime(2026, 1, day, tzinfo=timezone.utc),
                raw=raw,
            )
        )
    pin = ledger_pin(records)
    result = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )
    selected = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture issuer archive",
        source_id="event",
        record_kind="distribution",
        decision_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
        expected_pin=pin,
    )
    assert result["SPY:distribution"][0]["record_sha256"] == selected["record_sha256"]
    later = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture issuer archive",
        source_id="event",
        record_kind="distribution",
        decision_at=datetime(2026, 1, 25, tzinfo=timezone.utc),
        expected_pin=pin,
    )
    assert result["SPY:distribution"][0]["record_sha256"] == later["record_sha256"]


def test_identical_revisions_with_shared_publication_use_same_pin(tmp_path) -> None:
    records = [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=["event"] if instrument == "SPY" and stream == "distribution" else [],
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]
    raw = b'{"effective_date":"2026-01-15","tax_character":"ordinary","amount":1}'
    publication = PublishedRevision(
        published_at=datetime(2026, 1, 9, tzinfo=timezone.utc),
        raw_sha256=hashlib.sha256(raw).hexdigest(),
    )
    for day in (10, 20):
        records.append(
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="distribution",
                source="fixture issuer archive",
                source_id="event",
                observed_at=datetime(2026, 1, day, tzinfo=timezone.utc),
                publication=publication,
                raw=raw,
            )
        )
    pin = ledger_pin(records)
    result = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )
    selected = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture issuer archive",
        source_id="event",
        record_kind="distribution",
        decision_at=datetime(2026, 1, 15, tzinfo=timezone.utc),
        expected_pin=pin,
    )
    assert result["SPY:distribution"][0]["record_sha256"] == selected["record_sha256"]


def test_repeated_old_revision_does_not_override_new_revision(tmp_path) -> None:
    records = []
    for hour, raw in ((10, b"A"), (11, b"B"), (12, b"A")):
        records.append(
            capture_raw(
                tmp_path,
                instrument="SPY",
                record_kind="daily_bar",
                source="fixture",
                source_id="same-event",
                observed_at=datetime(2026, 1, 1, hour, tzinfo=timezone.utc),
                raw=raw,
            )
        )
    chosen = select_revision(
        tmp_path,
        instrument="SPY",
        source="fixture",
        source_id="same-event",
        record_kind="daily_bar",
        decision_at=datetime(2026, 1, 1, 13, tzinfo=timezone.utc),
        expected_pin=ledger_pin(records),
    )
    assert chosen["record_sha256"] == records[1]["record_sha256"]


def _cutoff_coverage(
    tmp_path: Path,
    *,
    spy_distribution_events: tuple[str, ...] = (),
    spy_distribution_at: datetime = DECISION_AT,
) -> list[dict[str, Any]]:
    """Capture each required stream with configurable SPY distribution evidence."""
    return [
        _capture_coverage(
            tmp_path,
            instrument,
            stream,
            events=spy_distribution_events
            if (instrument, stream) == ("SPY", "distribution")
            else (),
            observed_at=(
                spy_distribution_at
                if (instrument, stream) == ("SPY", "distribution")
                else DECISION_AT
            ),
        )
        for instrument in ("SPY", "SSO", "BIL")
        for stream in ("split", "distribution")
    ]


def _cutoff_distribution(
    tmp_path: Path, observed_at: datetime, *, amount: int = 1
) -> dict[str, Any]:
    """Capture a revision of one SPY distribution."""
    return capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="distribution",
        source="fixture issuer archive",
        source_id="div-1",
        observed_at=observed_at,
        raw=json.dumps(
            {"effective_date": "2026-01-15", "amount": amount, "tax_character": "ordinary"}
        ).encode(),
    )


def test_late_empty_claim_does_not_supply_earlier_coverage(tmp_path: Path) -> None:
    pin = ledger_pin(_cutoff_coverage(tmp_path, spy_distribution_at=LATER))
    with pytest.raises(CaptureError, match="missing dated action coverage: SPY:distribution"):
        require_action_coverage(
            tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
        )


def test_early_claim_cannot_resolve_late_event(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    records.append(_cutoff_distribution(tmp_path, LATER))
    with pytest.raises(CaptureError, match="missing action event div-1"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


@pytest.mark.parametrize("conflict", ["claim", "event"])
def test_future_conflict_rejected_only_once_available(tmp_path: Path, conflict: str) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    original = _cutoff_distribution(tmp_path, DECISION_AT)
    records.append(original)
    if conflict == "claim":
        records.append(_capture_coverage(tmp_path, "SPY", "distribution", observed_at=LATER))
        message = "conflicting action coverage"
    else:
        records.append(_cutoff_distribution(tmp_path, LATER, amount=2))
        message = "unresolved action revision conflict"
    pin = ledger_pin(records)

    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )
    assert actions["SPY:distribution"][0]["record_sha256"] == original["record_sha256"]
    with pytest.raises(CaptureError, match=message):
        require_action_coverage(tmp_path, start=START, end=END, decision_at=LATER, expected_pin=pin)


def test_action_coverage_accepts_claim_and_event_exactly_at_cutoff(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    event = _cutoff_distribution(tmp_path, DECISION_AT)
    records.append(event)
    actions = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=ledger_pin(records)
    )
    assert actions["SPY:distribution"][0]["record_sha256"] == event["record_sha256"]


def test_action_coverage_verifies_blob_for_future_record(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path)
    future = _cutoff_distribution(tmp_path, LATER)
    records.append(future)
    pin = ledger_pin(records)
    (tmp_path / future["raw_blob"]).write_bytes(b"corrupt")
    with pytest.raises(CaptureError, match="raw blob checksum mismatch"):
        require_action_coverage(
            tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
        )


def test_action_coverage_rejects_naive_cutoff(tmp_path: Path) -> None:
    with pytest.raises(CaptureError, match="timestamps must include a timezone"):
        require_action_coverage(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT.replace(tzinfo=None),
            expected_pin=ledger_pin(_cutoff_coverage(tmp_path)),
        )


def test_coverage_rejects_duplicate_event_ids(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1", "div-1"))
    records.append(_cutoff_distribution(tmp_path, DECISION_AT))
    with pytest.raises(CaptureError, match="incomplete action coverage"):
        read_action_coverage_v1(
            tmp_path,
            start=START,
            end=END,
            decision_at=DECISION_AT,
            expected_pin=ledger_pin(records),
        )


def test_coverage_rechecks_blob_after_ledger_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ggTrader.lab.etf_capture as capture

    records = _cutoff_coverage(tmp_path)
    pin = ledger_pin(records)
    verify = capture.verify_ledger

    def mutate_after_verify(root: Path, *, expected_pin: dict[str, Any]) -> list[dict[str, Any]]:
        verified = verify(root, expected_pin=expected_pin)
        (root / verified[0]["raw_blob"]).write_bytes(b"changed after verification")
        return verified

    monkeypatch.setattr(capture, "verify_ledger", mutate_after_verify)
    with pytest.raises(CaptureError, match="raw blob checksum mismatch"):
        read_action_coverage_v1(
            tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
        )


def test_agreeing_full_claims_keep_their_own_source_events(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    first_event = _cutoff_distribution(tmp_path, DECISION_AT)
    records.append(first_event)
    second_claim = _capture_coverage(
        tmp_path, "SPY", "distribution", events=("other-div",), source="other archive"
    )
    second_event = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="distribution",
        source="other archive",
        source_id="other-div",
        observed_at=DECISION_AT,
        raw=json.dumps(
            {"effective_date": "2026-01-15", "amount": 1, "tax_character": "ordinary"}
        ).encode(),
    )
    records.extend((second_claim, second_event))
    pin = ledger_pin(records)
    result = read_action_coverage_v1(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )
    stream = next(
        item
        for item in result.streams
        if item.coverage["instrument"] == "SPY" and item.stream == "distribution"
    )
    assert stream.coverage["record_sha256"] == records[1]["record_sha256"]
    assert stream.actions[0]["record_sha256"] == first_event["record_sha256"]
    legacy = require_action_coverage(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )
    assert legacy["SPY:distribution"][0]["record_sha256"] == second_event["record_sha256"]


def test_versioned_coverage_pins_selected_claim_and_actions(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    event = _cutoff_distribution(tmp_path, DECISION_AT)
    records.append(event)
    initial_pin = ledger_pin(records)
    baseline = read_action_coverage_v1(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=initial_pin
    )
    records.extend(
        [
            _capture_coverage(tmp_path, "SPY", "distribution", events=("div-1",)),
            _capture_coverage(
                tmp_path, "SPY", "distribution", start="2026-01-16", source="other archive"
            ),
            _capture_coverage(tmp_path, "BIL", "split", observed_at=LATER, source="late archive"),
        ]
    )
    pin = ledger_pin(records)
    result = read_action_coverage_v1(
        tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
    )

    assert (result.schema_version, result.start, result.end, result.decision_at) == (
        1,
        START,
        END,
        DECISION_AT,
    )
    assert result.streams == baseline.streams
    assert len(result.streams) == 6
    by_hash = {
        record["record_sha256"]: record for record in verify_ledger(tmp_path, expected_pin=pin)
    }
    for claim, stream in zip(records[:6], result.streams, strict=True):
        assert stream.coverage["record_sha256"] == claim["record_sha256"]
        expected_event_hashes = (event["record_sha256"],) if claim == records[1] else ()
        assert tuple(action["record_sha256"] for action in stream.actions) == expected_event_hashes
        for identity in (stream.coverage, *stream.actions):
            pinned = by_hash[identity["record_sha256"]]
            assert identity == {key: pinned[key] for key in identity}
            require_as_of(pinned, DECISION_AT)

    with pytest.raises(CaptureError, match="external ledger pin"):
        read_action_coverage_v1(
            tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=initial_pin
        )


def test_versioned_coverage_rejects_late_conflict_when_eligible(tmp_path: Path) -> None:
    records = _cutoff_coverage(tmp_path, spy_distribution_events=("div-1",))
    records.append(_cutoff_distribution(tmp_path, DECISION_AT))
    records.append(
        _capture_coverage(tmp_path, "SPY", "distribution", start="2026-01-15", observed_at=LATER)
    )
    pin = ledger_pin(records)
    assert (
        read_action_coverage_v1(
            tmp_path, start=START, end=END, decision_at=DECISION_AT, expected_pin=pin
        )
        .streams[1]
        .coverage["record_sha256"]
        == records[1]["record_sha256"]
    )
    with pytest.raises(CaptureError, match="conflicting action coverage"):
        read_action_coverage_v1(tmp_path, start=START, end=END, decision_at=LATER, expected_pin=pin)
