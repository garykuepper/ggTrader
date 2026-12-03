"""Synthetic acceptance fixtures for the isolated ETF capture contract."""

import hashlib
import json
from datetime import datetime, timezone

import pytest

from ggTrader.lab.etf_capture import (
    CaptureError,
    PublishedRevision,
    capture_raw,
    ledger_pin,
    order_quantity,
    require_action_coverage,
    require_as_of,
    split_position,
    total_return_from_adjusted,
    total_return_from_raw,
    verify_ledger,
)

START = "2026-01-01"
END = "2026-01-31"


def _capture_coverage(tmp_path, instrument, stream, *, events=(), start=START, end=END):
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
        source="fixture issuer archive",
        source_id=f"{instrument}-{stream}-coverage-{start}-{end}",
        observed_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        raw=json.dumps(evidence, sort_keys=True).encode(),
    )


def test_missing_split_and_distribution_fail_through_verified_read_path(tmp_path) -> None:
    records = [_capture_coverage(tmp_path, "SPY", "distribution")]
    with pytest.raises(CaptureError, match="SPY:split"):
        require_action_coverage(tmp_path, start=START, end=END, expected_pin=ledger_pin(records))

    records.append(_capture_coverage(tmp_path, "SPY", "split"))
    with pytest.raises(CaptureError, match="SSO:split"):
        require_action_coverage(tmp_path, start=START, end=END, expected_pin=ledger_pin(records))

    records.extend(
        _capture_coverage(tmp_path, instrument, stream)
        for instrument, stream in (
            ("SSO", "split"),
            ("SSO", "distribution"),
            ("BIL", "split"),
        )
    )
    with pytest.raises(CaptureError, match="BIL:distribution"):
        require_action_coverage(tmp_path, start=START, end=END, expected_pin=ledger_pin(records))


def test_explicit_no_action_interval_is_covered_by_same_read_path(tmp_path) -> None:
    records = []
    for instrument in ("SPY", "SSO", "BIL"):
        for stream in ("split", "distribution"):
            records.append(_capture_coverage(tmp_path, instrument, stream))

    actions = require_action_coverage(
        tmp_path, start=START, end=END, expected_pin=ledger_pin(records)
    )
    assert actions == {}


def test_action_coverage_requires_dated_interval_and_source_evidence(tmp_path) -> None:
    records = [_capture_coverage(tmp_path, "SPY", "split", start="2026-01-10", end=END)]
    with pytest.raises(CaptureError, match="SPY:split"):
        require_action_coverage(tmp_path, start=START, end=END, expected_pin=ledger_pin(records))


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


def test_quantity_uses_dated_reference_and_later_fills_only_change_cash_cost() -> None:
    reference_at = datetime(2026, 12, 10, 20, tzinfo=timezone.utc)
    decision_at = datetime(2026, 12, 10, 21, tzinfo=timezone.utc)
    reference_price = 100
    require_as_of(
        {"observed_at_utc": reference_at.isoformat(), "published_at_utc": None}, decision_at
    )
    quantity = order_quantity(2_000, reference_price, price_basis="raw")
    assert reference_at < decision_at
    assert quantity == 20
    assert [quantity * fill for fill in (90, 110)] == [1_800, 2_200]
    with pytest.raises(CaptureError, match="execution prices must be raw"):
        order_quantity(2_000, reference_price, price_basis="adjusted")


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
