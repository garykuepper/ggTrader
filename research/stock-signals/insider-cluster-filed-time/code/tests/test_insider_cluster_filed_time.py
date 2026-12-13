"""Tests for information timing, input exclusions and the fixed entry schedule."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from insider_cluster_filed_time import Purchase, find_clusters, scheduled_opens, select_members
from insider_filing_inputs import FORM4_FIELDS, compare_headers, match_purchases, read_header_sample
from insider_price_coverage import _assign_slots, valid_price
from pandas_market_calendars import get_calendar

from ggTrader.data.bars import Bars
from ggTrader.utils.manifest import sha256_file

pytestmark = pytest.mark.study
ACCESSION = "000000012324000001"


def purchase(owner: int, traded: str, accepted: str, issuer: int = 1) -> Purchase:
    """Build a dated, identified Form 4 purchase for a small hand case."""
    clock = pd.Timestamp(accepted, tz="UTC")
    return Purchase(
        issuer,
        owner,
        "TEST",
        str(owner),
        date.fromisoformat(traded),
        clock.date(),
        clock,
        "matched",
        False,
    )


def test_late_filing_that_first_makes_three_owners_public_triggers() -> None:
    """A trade earlier than the other two can be the last one disclosed."""
    first = purchase(1, "2024-01-08", "2024-01-09 22:00")
    second = purchase(2, "2024-01-12", "2024-01-16 22:00")
    late = purchase(3, "2024-01-02", "2024-01-17 22:00")
    [event] = find_clusters([late, second, first, first])
    assert event.trigger == late
    assert {row.owner for row in event} == {1, 2, 3}
    assert event.day == date(2024, 1, 17)
    assert find_clusters([second, first, first]) == []


def test_exact_14_day_boundary_and_overlapping_fourth_owner() -> None:
    """Four owners in one episode give one event, and fifteen days are too many."""
    first = purchase(1, "2024-01-02", "2024-01-02 22:00")
    second = purchase(2, "2024-01-08", "2024-01-08 22:00")
    third = purchase(3, "2024-01-16", "2024-01-16 22:00")
    fourth = purchase(4, "2024-01-16", "2024-01-17 22:00")
    [event] = find_clusters([fourth, third, second, first])
    assert event.trigger == third
    too_late = purchase(3, "2024-01-17", "2024-01-17 22:00")
    assert find_clusters([first, second, too_late]) == []


def test_owner_identity_and_issuer_boundaries() -> None:
    """A repeated owner or purchase at a different issuer cannot complete the cluster."""
    rows = [
        purchase(1, "2024-01-02", "2024-01-02 22:00"),
        purchase(2, "2024-01-03", "2024-01-03 22:00"),
        purchase(2, "2024-01-04", "2024-01-04 22:00"),
        purchase(3, "2024-01-05", "2024-01-05 22:00", issuer=2),
    ]
    assert find_clusters(rows) == []


def test_membership_uses_acceptance_eastern_day() -> None:
    """A late filing uses the membership then in force, before UTC midnight shifts the date."""
    rows = [
        purchase(1, "2024-01-02", "2024-01-02 22:00"),
        purchase(2, "2024-01-03", "2024-01-03 22:00"),
        purchase(3, "2024-01-04", "2024-01-05 01:00"),
    ]

    class CheckDay:
        """Minimal membership reader for a hand case."""

        def members_asof(self, day: date) -> list[str]:
            """Return members only on the intended date."""
            return ["TEST"] if day == date(2024, 1, 4) else []

    events = find_clusters(rows)
    assert select_members(events, CheckDay(), date(2024, 1, 1), date(2024, 1, 31)) == events


def test_open_strictly_follows_acceptance_across_holiday() -> None:
    """A filing at the open waits for the next market day, skipping a holiday."""
    schedule = get_calendar("NYSE").schedule("2024-07-03", "2024-07-08")
    clocks = [
        pd.Timestamp(value)
        for value in (
            "2024-07-03T13:29:59Z",
            "2024-07-03T13:30:00Z",
            "2024-07-06T10:00:00Z",
            "2024-07-08T13:30:00Z",
        )
    ]
    assert scheduled_opens(schedule, clocks) == [
        pd.Timestamp("2024-07-03T13:30:00Z"),
        pd.Timestamp("2024-07-05T13:30:00Z"),
        pd.Timestamp("2024-07-08T13:30:00Z"),
        None,
    ]


@pytest.mark.parametrize(
    ("copies", "status"),
    [
        ([(1, "4", "2024-01-03T22:00:00Z"), (9, "4", "2024-01-03T22:00:00Z")], "matched"),
        ([(1, "4", "2024-01-03T22:00:00Z"), (9, "4", "2024-01-03T23:00:00Z")], "conflicting"),
        ([(9, "4", "2024-01-03T22:00:00Z")], "issuer_unconfirmed"),
        ([(1, "4", "2024-01-01T22:00:00Z")], "clock_before_trade"),
        ([], "missing"),
        ([(1, "4/A", "2024-01-03T22:00:00Z")], "amendment_only"),
    ],
)
def test_clock_join_preserves_exclusion_reasons(
    copies: list[tuple[int, str, str]], status: str
) -> None:
    """Duplicated copies agree, disparate clocks and identities remain distinguishable."""
    rows = pd.DataFrame(
        [
            (
                1,
                2,
                "TEST",
                "0000000123-24-000001",
                date(2024, 1, 2),
                date(2024, 1, 3),
                None,
                "A",
                10.0,
                20.0,
            )
        ],
        columns=FORM4_FIELDS,
    )
    purchases, stats = match_purchases(
        rows,
        {ACCESSION: [(cik, form, pd.Timestamp(clock)) for cik, form, clock in copies]},
    )
    assert stats["counts"][f"{status}_rows"] == 1
    if status != "amendment_only":
        assert purchases[0].clock_status == status
        assert purchases[0].plan is None
    else:
        assert purchases == []


def test_entry_open_requires_the_exact_session_and_a_finite_positive_price() -> None:
    """A stale or close-only price cannot stand in for the scheduled opening print."""
    index = pd.date_range("2024-01-02", periods=3, tz="UTC")
    frame = pd.DataFrame({"TEST": [2.0, float("nan"), float("inf")]}, index=index)
    assert valid_price(frame, index[0], "TEST")
    assert not valid_price(frame, index[1], "TEST")
    assert not valid_price(frame, index[2], "TEST")
    assert not valid_price(frame, index[-1] + pd.Timedelta(days=1), "TEST")
    assert not valid_price(frame, index[0], "ABSENT")


def test_header_crosscheck_preserves_raw_flag_and_detects_offset(tmp_path: Path) -> None:
    """A frozen SEC header retains its raw numeric checkbox and known clock offset."""
    filing = tmp_path / "0000000123-24-000001.txt"
    filing.write_text(
        "<ACCEPTANCE-DATETIME>20240703113000\n"
        "ACCESSION NUMBER:\t0000000123-24-000001\n<aff10b5One>0</aff10b5One>"
    )
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "source_id": "sample",
                    "path": str(filing),
                    "sha256": sha256_file(filing),
                    "url": "https://www.sec.gov/example",
                    "complete": True,
                    "http_status": 200,
                }
            ]
        )
    )
    sample = read_header_sample(manifest)
    [result] = compare_headers(
        sample,
        {ACCESSION: [(1, "4", pd.Timestamp("2024-07-03T16:30:00Z"))]},
    )
    assert result["checkbox_text"] == "0"
    assert result["bulk_minus_header_seconds"] == [3600]
    filing.write_text("changed")
    with pytest.raises(ValueError, match="filing hash differs"):
        read_header_sample(manifest)


def test_position_slots_remain_occupied_until_after_the_exit_close() -> None:
    """A close cannot make space for an entry at the earlier open of that session."""
    day = pd.Timestamp("2024-07-03", tz="UTC")
    frame = pd.DataFrame({"TEST": [1.0]}, index=[day])
    bars = Bars(frame, frame, frame, frame, frame, ("TEST",), (), pd.Series({"TEST": day}))
    event = {
        "symbol": "TEST",
        "entry_day": "2024-01-02",
        "scheduled_exit_day": "2024-07-03",
        "combined_has_close_series": True,
        "combined_entry_open": True,
        "ended_day_no_successor": None,
    }
    events = [
        *[{**event, "issuer_cik": issuer} for issuer in range(10)],
        {**event, "issuer_cik": 0},
        {**event, "issuer_cik": 10, "entry_day": "2024-07-03"},
        {**event, "issuer_cik": 10, "entry_day": "2024-07-05", "scheduled_exit_day": "2024-12-31"},
    ]
    _assign_slots(events, bars, "2024-12-31")
    assert [row["disposition"] for row in events] == [
        *(["admitted"] * 10),
        "issuer_already_held",
        "position_cap",
        "admitted",
    ]
