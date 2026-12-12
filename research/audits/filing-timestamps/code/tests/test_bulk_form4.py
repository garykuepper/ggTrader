"""Exercise the bulk submissions parser and exact accession matching."""

import json
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from bulk_form4 import (  # noqa: E402
    FORM4_FORMS,
    BulkCoverage,
    BulkSubmissions,
    filing_schema,
    match_accessions,
    read_member,
    summarize_matches,
)

pytestmark = pytest.mark.study


def member(*rows: tuple[str, str, str, str]) -> BytesIO:
    """Build a synthetic SEC columnar member."""
    columns = ("accessionNumber", "form", "filingDate", "acceptanceDateTime")
    return BytesIO(
        json.dumps({c: [row[i] for row in rows] for i, c in enumerate(columns)}).encode()
    )


def test_accepted_time_converted_from_utc_string_as_given() -> None:
    """Preserve the instant indicated by Z, including across midnight."""
    rows = read_member(
        member(("0000123456-25-000001", "4", "2025-02-04", "2025-02-05T04:31:18.000Z")),
        "CIK0000123456-submissions-001.json",
    )
    assert list(rows) == [
        (
            "0000123456",
            "0000123456-25-000001",
            "4",
            date(2025, 2, 4),
            datetime(2025, 2, 5, 4, 31, 18, tzinfo=UTC),
        )
    ]


def test_form4_only_filter_includes_4_and_4_slash_A() -> None:
    """Read a current member, retaining Form 4 and its amendments."""
    raw = member(
        *[
            (f"0000123456-25-{i:06d}", form, "2025-02-04", "2025-02-04T23:00:00Z")
            for i, form in enumerate(("3", "4", "4/A", "5", "144", "10-K"))
        ]
    )
    payload = {"cik": 123456, "filings": {"recent": json.load(raw)}}
    stream = BytesIO(json.dumps(payload).encode())
    rows = read_member(stream, "CIK0000123456.json", forms=FORM4_FORMS)
    assert [row.form for row in rows] == ["4", "4/A"]


def test_accession_join_is_exact() -> None:
    """Preserve exact normalized IDs and ignore shared ticker labels."""
    ids = ["0000123456-25-000001", "0000123456-25-000002", "0000123456-25-000003"]
    trades = pd.DataFrame(
        {
            "accession_number": ["12345625000001", ids[1], ids[2], None],
            "ticker": ["ABC"] * 4,
        },
        index=[7, 7, 8, 8],
    )
    submissions = pd.DataFrame(
        {
            "accession_number": [ids[0], ids[0], ids[1], ids[1], ids[2], None],
            "form": ["4", "4", "4/A", "4/A", "144", "4"],
            "accepted_at_utc": pd.to_datetime(
                [
                    "2025-01-01T22:00:00Z",
                    "2025-01-01T22:00:00Z",
                    "2025-01-02T22:00:00Z",
                    "2025-01-02T22:00:01Z",
                    "2025-01-03T22:00:00Z",
                    "2025-01-04T22:00:00Z",
                ]
            ),
            "ticker": ["XYZ", "XYZ", "ABC", "ABC", "ABC", "ABC"],
        }
    )
    result = match_accessions(trades, submissions)
    assert result.index.tolist() == trades.index.tolist()
    assert result["accession_found"].tolist() == [True, True, False, False]
    assert result["clock_conflict"].tolist() == [False, True, False, False]
    assert result["accepted_at_utc"].tolist() == [
        pd.Timestamp("2025-01-01T22:00:00Z"),
        pd.NaT,
        pd.NaT,
        pd.NaT,
    ]


def test_missing_or_unzoned_clock_keeps_form_metadata() -> None:
    """Keep the filing while leaving the unknown instant empty."""
    rows = read_member(
        member(("0000123456-25-000001", "144", "2025-02-04", "2025-02-04T18:31:18")),
        "CIK0000123456-submissions-001.json",
    )
    assert list(rows)[0].accepted_at_utc is None


def test_build_preserves_member_ciks_and_missing_clocks(tmp_path: Path) -> None:
    """Write one bounded table from recent and older files without replacing its output."""
    archive, dest = tmp_path / "source.zip", tmp_path / "filings.parquet"
    row = ("0000123456-25-000001", "4", "2025-02-04", "2025-02-04T23:31:18Z")
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(
            "CIK0000123456.json",
            json.dumps(
                {
                    "cik": "123456",
                    "filings": {
                        "recent": json.load(member(row, ("0000123456-25-000002", *row[1:])))
                    },
                }
            ),
        )
        zipped.writestr(
            "CIK0000654321-submissions-001.json",
            member(("0000654321-25-000001", "144/A", "2025-02-04", "")).getvalue(),
        )
    summary = BulkSubmissions(archive).build(dest)
    assert summary["rows_by_form"] == {"4": 2, "144/A": 1}
    assert summary["missing_clocks_by_form"] == {"144/A": 1}
    data = pq.read_table(dest).to_pylist()
    assert [row["cik"] for row in data] == ["0000123456", "0000123456", "0000654321"]
    clocks, notices = BulkCoverage._select_filings(dest, pd.Series(["12345625000001"]))
    assert clocks["accession_number"].tolist() == ["0000123456-25-000001"]
    assert notices["accession_number"].tolist() == ["0000654321-25-000001"]
    with pytest.raises(FileExistsError):
        BulkSubmissions(archive).build(dest)


def test_timing_uses_eastern_calendar_and_distinct_filings() -> None:
    """Keep negative lag visible and count each filing once for time-of-day shares."""
    ids = [f"0000123456-25-{i:06d}" for i in range(1, 5)]
    trades = pd.DataFrame(
        {
            "accession_number": [ids[0], ids[0], ids[1], ids[2], ids[3]],
            "transaction_date": [
                "2025-06-05",
                "2025-06-06",
                "2025-06-07",
                "2025-06-08",
                "2025-06-12",
            ],
        }
    )
    submissions = pd.DataFrame(
        {
            "accession_number": ids[:3],
            "form": ["4"] * 3,
            "accepted_at_utc": pd.to_datetime(
                [
                    "2025-06-07T00:01:00Z",
                    "2025-06-07T20:00:00Z",
                    "2025-06-07T20:00:01Z",
                ]
            ),
        }
    )
    result = summarize_matches(match_accessions(trades, submissions))
    assert result["matched_rows"] == 4
    assert result["unmatched_rows"] == 1
    assert result["accepted_before_transaction_rows"] == 1
    assert result["raw_calendar_day_lag"] == {
        "min": -1,
        "median": 0,
        "p90": pytest.approx(0.7),
        "max": 1,
    }
    assert result["raw_session"]["distinct_filings"] == 3
    assert result["raw_session"]["after_1600_filings"] == 2
    assert result["raw_session"]["weekend_filings"] == 2
    assert result["raw_session"]["after_1600_or_weekend_filings"] == 3


def test_retained_rows_without_accession_are_unmatched() -> None:
    """Keep each eligible row in the denominator when the file has no key."""
    trades = pd.DataFrame({"transaction_date": ["2024-01-01", "2025-05-06"]}, index=[3, 10])
    summary = summarize_matches(match_accessions(trades, pd.DataFrame()))
    assert summary["eligible_rows"] == 2
    assert summary["unmatched_rows"] == 2
    assert summary["raw_calendar_day_lag"] is None
    assert summary["raw_session"]["after_1600_share"] is None
    assert [row["unmatched_rows"] for row in summary["match_by_year"]] == [1, 1]


def test_retained_date_exclusions_use_trade_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count missing and out-of-window insider dates alongside a separate notice."""
    table = tmp_path / "filings.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "cik": "0000123456",
                    "accession_number": "0000123456-25-000001",
                    "form": "144",
                    "filing_date": date(2025, 2, 1),
                    "accepted_at_utc": datetime(2025, 2, 1, 18, 0, tzinfo=UTC),
                }
            ],
            schema=filing_schema(),
        ),
        table,
    )
    held = tmp_path / "insider.parquet"
    pq.write_table(pa.table({"date": ["2023-01-01", "2025-01-08", None]}), held)
    coverage = BulkCoverage("2025-01-01", "2025-12-31")

    def empty_live() -> tuple[dict, pd.DataFrame, dict[str, int]]:
        columns = ["accession_number", "transaction_date", "filing_date", "transaction_code"]
        return (
            {},
            pd.DataFrame(columns=columns),
            {
                "rows": 0,
                "missing_date_rows": 0,
                "outside_date_window_rows": 0,
                "transaction_after_filing": 0,
            },
        )

    monkeypatch.setattr(coverage, "_read_form4", empty_live)
    result = coverage.measure_bulk(table, held)
    assert result["insider_trades"]["missing_date_rows"] == 1
    assert result["insider_trades"]["outside_date_window_rows"] == 1
    assert result["insider_trades"]["eligible_rows"] == 1
    assert result["form144"]["144"]["distinct_accessions"] == 1
