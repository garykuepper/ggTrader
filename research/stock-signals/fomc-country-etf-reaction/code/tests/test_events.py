"""Check how the event table aligns statements, surprises and quote evidence."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from events import event_table

from tests.data.xlsx_builder import build_xlsx

pytestmark = pytest.mark.study


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Make a two-sheet workbook and an independently dated evidence calendar."""

    workbook = tmp_path / "USMPD.xlsx"
    calendar = tmp_path / "calendar.json"
    rows = [
        ["Date", "date_time", "MP1"],
        [44909, "44909.58333333334", 0.035],
        [45007, "45007.58333333334", -0.012],
        [45049, "45049.58333333334", 0.025],
        [45091, "45091.58333333334", 0.125],
    ]
    with ZipFile(BytesIO(build_xlsx(rows))) as source, ZipFile(workbook, "w") as book:
        for name in source.namelist():
            content = source.read(name)
            if name == "xl/workbook.xml":
                content = content.replace(b'name="other"', b'name="Statements"')
            if name == "xl/worksheets/sheet1.xml":
                content = source.read("xl/worksheets/sheet2.xml")
            if name == "xl/worksheets/sheet2.xml":
                content = source.read("xl/worksheets/sheet1.xml")
            book.writestr(name, content)
    statements = [
        ("2023-05-03", "2023-05-03T14:01:00-04:00"),
        ("2023-03-22", "2023-03-22T14:00:00-04:00"),
        ("2022-12-14", "2022-12-14T14:00:00-05:00"),
        ("2023-07-26", "2023-07-26T14:00:00-04:00"),
    ]
    calendar.write_text(
        json.dumps(
            {
                "statements": [
                    {"event_date": date, "statement_time_et": clock} for date, clock in statements
                ],
                "quote_windows": [
                    {
                        "event_date": "2023-03-22",
                        "etf_symbol": "EWJ",
                        "quote_window_start": "2023-03-22T17:59:00Z",
                        "quote_window_end": "2023-03-22T18:31:00Z",
                    },
                    {
                        "event_date": "2023-03-22",
                        "etf_symbol": "EWU",
                        "quote_window_start": "2023-03-22T18:00:00Z",
                        "quote_window_end": "2023-03-22T18:31:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return workbook, calendar


def test_event_dates_match_statement_clock(inputs: tuple[Path, Path]) -> None:
    """Retain the workbook inventory and withhold mismatched or absent clocks."""

    table = event_table(*inputs)
    assert table.columns.tolist() == [
        "event_date",
        "statement_time_et",
        "surprise",
        "etf_symbol",
        "quote_window_start",
        "quote_window_end",
        "coverage_ok",
    ]
    assert table["event_date"].dt.strftime("%Y-%m-%d").unique().tolist() == [
        "2022-12-14",
        "2023-03-22",
        "2023-05-03",
        "2023-06-14",
    ]
    unresolved = table[table.event_date >= "2023-05-03"]
    assert unresolved.statement_time_et.isna().all()
    assert unresolved.quote_window_start.isna().all()
    assert not unresolved.coverage_ok.any()


def test_surprise_joined_by_event_date_only(inputs: tuple[Path, Path]) -> None:
    """An out-of-order calendar and a clock mismatch cannot shift surprise values."""

    table = event_table(*inputs)
    assert table.groupby("event_date").surprise.unique().map(list).to_dict() == {
        pd.Timestamp("2022-12-14"): [0.035],
        pd.Timestamp("2023-03-22"): [-0.012],
        pd.Timestamp("2023-05-03"): [0.025],
        pd.Timestamp("2023-06-14"): [0.125],
    }


def test_missing_quote_window_marks_coverage_not_ok(inputs: tuple[Path, Path]) -> None:
    """A passing window applies only to the matching date and fund."""

    table = event_table(*inputs)
    assert table.loc[table.coverage_ok, ["event_date", "etf_symbol"]].values.tolist() == [
        [pd.Timestamp("2023-03-22"), "EWJ"]
    ]
    covered = table[table.coverage_ok].iloc[0]
    assert covered.quote_window_start == pd.Timestamp("2023-03-22T17:59:00Z")
    assert covered.quote_window_end == pd.Timestamp("2023-03-22T18:31:00Z")

    workbook, calendar = inputs
    evidence = json.loads(calendar.read_text(encoding="utf-8"))
    evidence["quote_windows"] = []
    calendar.write_text(json.dumps(evidence), encoding="utf-8")
    without_quotes = event_table(workbook, calendar)
    assert len(without_quotes) == len(table)
    assert not without_quotes.coverage_ok.any()


def test_statement_time_is_eastern_with_dst(inputs: tuple[Path, Path]) -> None:
    """The same 14:00 Eastern clock has different UTC offsets in winter and spring."""

    table = event_table(*inputs)
    clocks = table.statement_time_et.dropna().unique()
    assert str(clocks.tz) == "America/New_York"
    assert [clock.isoformat() for clock in clocks] == [
        "2022-12-14T14:00:00-05:00",
        "2023-03-22T14:00:00-04:00",
    ]
