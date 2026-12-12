"""Join Fed statement surprises and verified coverage by event date."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import pandas as pd

from ggTrader.utils.xlsx_min import read_sheet

ET = "America/New_York"
EXCEL_ORIGIN = "1899-12-30"
ETF_SYMBOLS = ("EWG", "EWJ", "EWU")
WINDOW_BEFORE = pd.Timedelta(minutes=1)
WINDOW_AFTER = pd.Timedelta(minutes=31)
EVENT_COLUMNS = [
    "event_date",
    "statement_time_et",
    "surprise",
    "etf_symbol",
    "quote_window_start",
    "quote_window_end",
    "coverage_ok",
]


class _Clock(TypedDict):
    """A Board publication time recorded with its Eastern offset."""

    event_date: str
    statement_time_et: str


class _Window(TypedDict):
    """A historical window that passed the market-data sample checks."""

    event_date: str
    etf_symbol: str
    quote_window_start: str
    quote_window_end: str


class _Calendar(TypedDict):
    """Verified statement clocks and confirmed market-data windows."""

    statements: list[_Clock]
    quote_windows: list[_Window]


class StatementInputs:
    """Build the event inventory from the workbook and the evidence calendar."""

    def __init__(self, workbook: Path, calendar: Path) -> None:
        """Keep the two source paths for an offline read."""
        self.workbook = workbook
        self.calendar = calendar

    @staticmethod
    def _excel_timestamps(values: pd.Series) -> pd.Series:
        """Decode the publisher's Excel serials, removing sub-second rounding noise."""
        serials = pd.to_numeric(values)
        return pd.to_datetime(serials, unit="D", origin=EXCEL_ORIGIN).dt.round("s")

    def _surprises(self) -> pd.DataFrame:
        """Read the named statement sheet and preserve its date and MP1 values."""
        rows = read_sheet(self.workbook.read_bytes(), sheet_name="Statements")
        required = ("Date", "date_time", "MP1")
        if not rows or not set(required).issubset(rows[0]):
            raise ValueError(f"{self.workbook}: Statements needs Date, date_time and MP1 columns")
        heading, *body = rows
        sheet = pd.DataFrame([row for row in body if any(row)]).reindex(
            columns=[heading.index(key) for key in required]
        )
        sheet.columns = list(required)
        dates = self._excel_timestamps(sheet["Date"])
        if (
            dates.isna().any()
            or dates.duplicated().any()
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise ValueError(f"{self.workbook}: Statements needs one midnight date per event")
        return pd.DataFrame(
            {
                "event_date": dates,
                "workbook_clock": self._excel_timestamps(sheet["date_time"]),
                "surprise": pd.to_numeric(sheet["MP1"].replace("", float("nan"))),
            }
        )

    @staticmethod
    def _timestamps(frame: pd.DataFrame, column: str) -> pd.Series:
        """Parse explicit offsets and reject implicit UTC for a naive source timestamp."""
        raw = frame[column].astype("string")
        if not raw.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$").fillna(False).all():
            raise ValueError(f"calendar {column} must supply an explicit UTC offset")
        return pd.to_datetime(raw, format="ISO8601", utc=True)

    @staticmethod
    def _dates(frame: pd.DataFrame) -> pd.Series:
        """Parse calendar day keys independently of any statement or quote time."""
        raw = frame["event_date"].astype("string")
        if not raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False).all():
            raise ValueError("calendar event_date must use YYYY-MM-DD")
        return pd.to_datetime(raw, format="%Y-%m-%d").astype("datetime64[ns]")

    def table(self) -> pd.DataFrame:
        """Align only matching dates, release clocks and certified quote windows."""
        evidence: _Calendar = json.loads(self.calendar.read_text(encoding="utf-8"))
        clocks = pd.DataFrame(evidence["statements"], columns=["event_date", "statement_time_et"])
        clocks["event_date"] = self._dates(clocks)
        clocks["statement_time_et"] = self._timestamps(clocks, "statement_time_et").dt.tz_convert(
            ET
        )
        events = self._surprises().merge(clocks, on="event_date", how="left", validate="one_to_one")
        board_local = events.statement_time_et.dt.tz_localize(None)
        matches = board_local.eq(events.workbook_clock) & board_local.dt.normalize().eq(
            events.event_date
        )
        events["statement_time_et"] = events.statement_time_et.where(matches)

        events = events.merge(pd.DataFrame({"etf_symbol": ETF_SYMBOLS}), how="cross")
        clock_utc = events.statement_time_et.dt.tz_convert("UTC")
        events["quote_window_start"] = clock_utc - WINDOW_BEFORE
        events["quote_window_end"] = clock_utc + WINDOW_AFTER
        windows = pd.DataFrame(
            evidence["quote_windows"],
            columns=["event_date", "etf_symbol", "quote_window_start", "quote_window_end"],
        )
        windows["event_date"] = self._dates(windows)
        for key in ("quote_window_start", "quote_window_end"):
            windows[key] = self._timestamps(windows, key)
        keys = ["event_date", "etf_symbol", "quote_window_start", "quote_window_end"]
        events = events.merge(
            windows.assign(covered=True), on=keys, how="left", validate="one_to_one"
        )
        events["coverage_ok"] = (
            events.statement_time_et.notna() & events.surprise.notna() & events.covered.eq(True)
        )
        return events.sort_values(["event_date", "etf_symbol"], ignore_index=True)[EVENT_COLUMNS]


def event_table(workbook: Path, calendar: Path) -> pd.DataFrame:
    """Return every workbook event and fixed ETF, retaining unavailable coverage as false."""
    return StatementInputs(workbook, calendar).table()
