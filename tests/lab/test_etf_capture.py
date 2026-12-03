"""Synthetic acceptance fixtures for the isolated ETF capture contract."""

from datetime import datetime, timezone

import pytest

from ggTrader.lab.etf_capture import (
    CaptureError,
    capture_raw,
    order_quantity,
    require_as_of,
    split_position,
    total_return_from_adjusted,
    total_return_from_raw,
    validate_action_coverage,
    verify_ledger,
)


def test_missing_distribution_is_not_a_verified_zero() -> None:
    with pytest.raises(CaptureError, match="missing required records"):
        validate_action_coverage(
            expected_instruments=("SPY",),
            covered_instruments={"SPY"},
            required_records={"SPY:distribution:2026-01-05"},
            present_records=set(),
        )

    # Complete interval coverage with no event is explicitly distinguishable from a missing feed.
    validate_action_coverage(
        expected_instruments=("SPY",),
        covered_instruments={"SPY"},
        required_records=set(),
        present_records=set(),
    )


def test_split_preserves_position_value_and_aggregate_basis() -> None:
    shares, price, basis = split_position(10, 80, 80, 2)
    assert (shares, price, basis) == (20, 40, 40)
    assert shares * price == 800
    assert shares * basis == 800


def test_raw_distribution_return_and_adjusted_return_are_single_counted() -> None:
    raw_return = total_return_from_raw(100, 99, 1)
    adjusted_close_return = total_return_from_adjusted(100, 100)
    double_counted_return = (99 + 1) / 99 - 1
    assert raw_return == pytest.approx(0)
    assert adjusted_close_return == pytest.approx(0)
    assert double_counted_return == pytest.approx(1 / 99)


def test_later_published_record_is_excluded_from_decision() -> None:
    record = {
        "observed_at_utc": "2026-12-10T21:05:00+00:00",
        "published_at_utc": "2026-12-10T21:05:00+00:00",
    }
    decision_at = datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc)
    with pytest.raises(CaptureError, match="not available"):
        require_as_of(record, decision_at)


def test_missing_publication_timestamp_uses_observation_time() -> None:
    record = {"observed_at_utc": "2026-12-10T21:05:00+00:00", "published_at_utc": None}
    decision_at = datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc)
    with pytest.raises(CaptureError, match="not available"):
        require_as_of(record, decision_at)


def test_quantity_is_fixed_without_future_fill_price() -> None:
    # A raw prior close is known at decision time; later fill prices are deliberately unused.
    decision_inputs = {"target_dollars": 2_000, "known_raw_reference_close": 100}
    future_fill_prices = (90, 110)
    submitted_quantities = [
        order_quantity(
            decision_inputs["target_dollars"], decision_inputs["known_raw_reference_close"]
        )
        for _fill_price in future_fill_prices
    ]
    assert submitted_quantities == [20, 20]


def test_capture_preserves_raw_bytes_and_verifiable_append_chain(tmp_path) -> None:
    record = capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="daily_bar",
        source="fixture",
        source_id="spy-2026-12-01",
        observed_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        raw=b"immutable fixture bytes",
    )
    assert record["published_at_utc"] is None
    assert record["manifest_sha256"]
    assert (tmp_path / record["raw_blob"]).read_bytes() == b"immutable fixture bytes"
    assert verify_ledger(tmp_path) == [record]


def test_capture_rejects_changed_manifest(tmp_path) -> None:
    capture_raw(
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
        verify_ledger(tmp_path)
