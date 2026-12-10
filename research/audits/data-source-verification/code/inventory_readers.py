"""Read the local file formats and database inputs used by the source inventory."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zipfile import ZipFile

from inventory_specs import Input
from table_profile import (
    TableProfile,
    iso,
    latest_date,
    profile_csv,
    profile_dates,
    profile_parquet,
    profile_sql_table,
)


def _dated_profile(rows: Iterable[object], columns: tuple[str, ...], column: str) -> TableProfile:
    """Profile observation dates from formats with one supplied date per row."""
    count = 0

    def dates() -> Iterable[object]:
        nonlocal count
        for label in rows:
            count += 1
            yield label

    first, last, invalid, unparseable = profile_dates(dates(), latest_date())
    return TableProfile(count, columns, column, iso(first), iso(last), None, invalid, unparseable)


def _record_profile(records: Iterable[dict[str, Any]], date_column: str) -> TableProfile:
    columns: dict[str, None] = {}

    def dates() -> Iterable[object]:
        for record in records:
            columns.update(dict.fromkeys(record))
            yield record.get(date_column)

    profile = _dated_profile(dates(), (), date_column)
    return replace(profile, columns=tuple(columns))


def _french(path: Path) -> TableProfile:
    columns: dict[str, None] = {"period": None}

    def dates() -> Iterable[str]:
        in_table = False
        with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as member:
            for row in csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig")):
                if len(row) < 2:
                    in_table = False
                    continue
                label = row[0].strip()
                if not label and not in_table:
                    columns.update(
                        dict.fromkeys(value.strip() for value in row[1:] if value.strip())
                    )
                    in_table = True
                elif in_table:
                    yield f"{label}-01-01" if len(label) == 4 and label.isdecimal() else label

    profile = _dated_profile(dates(), (), "period")
    return replace(profile, columns=tuple(columns))


def _shiller(path: Path) -> TableProfile:
    import xlrd

    book = xlrd.open_workbook(path, on_demand=True)
    try:
        sheet = book.sheet_by_name("Data")
        columns = tuple(str(value).strip() for value in sheet.row_values(7) if value)

        def dates() -> Iterable[object]:
            for index in range(8, sheet.nrows):
                label, *values = sheet.row_values(index)
                if isinstance(label, (int, float)):
                    yield f"{label:.2f}".replace(".", "-")
                elif any(isinstance(value, (int, float)) for value in values):
                    # A numerical observation can survive a missing date. The footnotes are text.
                    yield label

        return _dated_profile(dates(), columns, "Date")
    finally:
        book.release_resources()


def _distributions(path: Path) -> TableProfile:
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        shared = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = [
            "".join(text.text or "" for text in item.findall(".//x:t", namespace))
            for item in shared
        ]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    def cells(row: ElementTree.Element) -> dict[str, str]:
        values = {}
        for cell in row:
            value = cell.findtext("x:v", namespaces=namespace)
            if value is not None:
                label = cell.attrib["r"].rstrip("0123456789")
                values[label] = strings[int(value)] if cell.get("t") == "s" else value
        return values

    rows = iter(sheet.findall("x:sheetData/x:row", namespace))
    heading = {value: key for key, value in cells(next(rows)).items()}
    ticker = heading["TICKER"]
    day = heading["EX-DATE"]
    return _dated_profile(
        (record.get(day, "") for row in rows if (record := cells(row)).get(ticker)),
        tuple(heading),
        "EX-DATE",
    )


def _holdings(path: Path) -> TableProfile:
    profile = profile_csv(path)
    first, _, impossible, unparseable = profile_dates([f"{path.stem}-01-01"], latest_date())
    year = path.stem if first is not None else None
    return replace(
        profile,
        date_column="file year",
        date_min=year,
        date_max=year,
        impossible_dates=profile.rows * impossible,
        unparseable_dates=profile.rows * unparseable,
    )


def matching_files(pattern: Path) -> list[Path]:
    """Return matched source files in stable path order."""
    pattern = pattern.absolute()
    anchor = Path(pattern.anchor)
    return sorted(path for path in anchor.glob(str(pattern.relative_to(anchor))) if path.is_file())


def measure(conn: Any, source: Input, data: Path) -> TableProfile | None:
    """Read and combine the files or relation that make up one inventory input."""
    if source.reader == "catalog":
        return None
    if source.reader == "sql":
        return profile_sql_table(
            conn, str(source.location), date_column=source.date_column, where=source.where
        )
    pattern = data / Path(source.location)
    paths = matching_files(pattern)
    if not paths:
        raise FileNotFoundError(f"No held source files matched {pattern}")
    if source.reader == "massive":
        records = (json.loads(path.read_bytes()) for path in paths)
        bars = (record for record in records if "price_basis" in record)
        profile = _record_profile(bars, "session_date")
        if not profile.rows:
            raise ValueError(f"No saved price observations matched {pattern}")
        return profile

    def profiles() -> Iterable[TableProfile]:
        for path in paths:
            match source.reader:
                case "csv":
                    yield profile_csv(path, date_column=source.date_column)
                case "parquet":
                    yield profile_parquet(path, date_column=source.date_column)
                case "holdings":
                    yield _holdings(path)
                case "french":
                    yield _french(path)
                case "shiller":
                    yield _shiller(path)
                case "bars":
                    records = json.loads(path.read_bytes())["records"]
                    if records:
                        yield _record_profile(records, "t")
                case "distributions":
                    yield _distributions(path)
                case _:
                    raise ValueError(f"Unknown inventory reader {source.reader!r}")

    measured = combine_profiles(profiles())
    if measured is None:
        raise ValueError(f"No readable observations matched {pattern}")
    return measured


def combine_profiles(profiles: Iterable[TableProfile]) -> TableProfile | None:
    """Combine observations while preserving date bounds and their excluded counts."""
    total = invalid = unparseable = unreadable_inputs = 0
    columns: dict[str, None] = {}
    labels: dict[str, None] = {}
    first = last = None
    measured = False
    for profile in profiles:
        measured = True
        total += profile.rows
        invalid += profile.impossible_dates
        unparseable += profile.unparseable_dates
        if profile.unreadable_date_inputs:
            unreadable_inputs += profile.unreadable_date_inputs
        elif profile.date_column and profile.rows and profile.rows == profile.unparseable_dates:
            unreadable_inputs += 1
        columns.update(dict.fromkeys(profile.columns))
        if profile.date_column:
            labels[profile.date_column] = None
        if profile.date_min and (first is None or profile.date_min < first):
            first = profile.date_min
        if profile.date_max and (last is None or profile.date_max > last):
            last = profile.date_max
    if not measured:
        return None
    return TableProfile(
        total,
        tuple(columns),
        ", ".join(labels) or None,
        first,
        last,
        None,
        invalid,
        unparseable,
        unreadable_inputs,
    )
