"""Measure rows, field names, date bounds and repeated keys without modifying a source."""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

MIN_DATE = date(1900, 1, 1)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TableProfile:
    """Describe a table and the observed range of its valid dates."""

    rows: int
    columns: tuple[str, ...]
    date_column: str | None
    date_min: str | None
    date_max: str | None
    duplicate_keys: int | None
    impossible_dates: int
    unparseable_dates: int = 0
    unreadable_date_inputs: int = 0


def latest_date() -> date:
    """Return the upper date bound for the audit in UTC."""
    return datetime.now(UTC).date() + timedelta(days=1)


def _parse_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return _parse_label(value) if isinstance(value, str) and value else None


@lru_cache(maxsize=16_384)
def _parse_label(value: str) -> date | None:
    label = value.strip().split("T", 1)[0].split(" ", 1)[0]
    if len(label) == 7 and label[4] == "-":
        label += "-01"
    elif len(label) == 6 and label.isascii() and label.isdecimal():
        label = f"{label[:4]}-{label[4:]}-01"
    try:
        return date.fromisoformat(label)
    except ValueError:
        if "/" in label:
            try:
                return datetime.strptime(label, "%m/%d/%Y").date()
            except ValueError:
                pass
        return None


def profile_dates(
    dates: Iterable[object], latest: date
) -> tuple[date | None, date | None, int, int]:
    """Return valid date bounds and counts of out-of-range and unreadable dates."""
    first = last = None
    impossible = unparseable = 0
    for value in dates:
        day = _parse_date(value)
        if day is None:
            unparseable += 1
            continue
        if not MIN_DATE <= day <= latest:
            impossible += 1
            continue
        if first is None or day < first:
            first = day
        if last is None or day > last:
            last = day
    return first, last, impossible, unparseable


def profile_parquet(
    path: Path, *, date_column: str | None = None, key_columns: Sequence[str] = ()
) -> TableProfile:
    """Count rows from the footer and scan only requested date and key fields."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as parquet:
        columns = tuple(parquet.schema_arrow.names)
        requested = tuple(dict.fromkeys((*key_columns, *((date_column,) if date_column else ()))))
        missing = set(requested).difference(columns)
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        first = last = None
        impossible = unparseable = 0
        keys = set()
        latest = latest_date()
        if requested:
            for batch in parquet.iter_batches(columns=list(requested)):
                if key_columns:
                    keys.update(
                        zip(*(batch[name].to_pylist() for name in key_columns), strict=True)
                    )
                if date_column:
                    values = batch[date_column]
                    if pa.types.is_date(values.type) or pa.types.is_timestamp(values.type):
                        days = pc.cast(values, pa.date32(), safe=False)
                        valid = pc.and_(
                            pc.greater_equal(days, MIN_DATE), pc.less_equal(days, latest)
                        )
                        bounds = pc.min_max(pc.filter(days, valid)).as_py()
                        low, high = bounds["min"], bounds["max"]
                        unreadable = days.null_count
                        excluded = len(days) - unreadable - (pc.sum(valid).as_py() or 0)
                    else:
                        low, high, excluded, unreadable = profile_dates(values.to_pylist(), latest)
                    if low is not None and (first is None or low < first):
                        first = low
                    if high is not None and (last is None or high > last):
                        last = high
                    impossible += excluded
                    unparseable += unreadable
        rows = parquet.metadata.num_rows
    return TableProfile(
        rows,
        columns,
        date_column,
        iso(first),
        iso(last),
        rows - len(keys) if key_columns else None,
        impossible,
        unparseable,
    )


def iso(value: date | None) -> str | None:
    """Format a date bound and preserve missing values."""
    return value.isoformat() if value is not None else None


def profile_csv(
    path: Path,
    *,
    date_column: str | None = None,
    key_columns: Sequence[str] = (),
    delimiter: str = ",",
) -> TableProfile:
    """Stream a headered CSV and count extra occurrences of each requested key."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        columns = tuple(next((row for row in reader if row), ()))
        if not columns:
            LOG.info("No CSV header or records in %s", path)
            return TableProfile(0, (), date_column, None, None, 0 if key_columns else None, 0)
        try:
            date_index = columns.index(date_column) if date_column else None
            key_indexes = tuple(columns.index(name) for name in key_columns)
        except ValueError as exc:
            raise ValueError(f"Requested column missing in {path}: {exc}") from exc
        rows = counted_keys = 0
        keys = set()
        last_key_index = max(key_indexes, default=-1)

        def dates() -> Iterable[str | None]:
            nonlocal rows, counted_keys
            for row in reader:
                if not row:
                    continue
                rows += 1
                if key_indexes and last_key_index < len(row):
                    keys.add(tuple(row[index] for index in key_indexes))
                    counted_keys += 1
                if date_index is not None:
                    yield row[date_index] if date_index < len(row) else None

        first, last, impossible, unparseable = profile_dates(dates(), latest_date())
    return TableProfile(
        rows,
        columns,
        date_column,
        iso(first),
        iso(last),
        counted_keys - len(keys) if key_columns else None,
        impossible,
        unparseable,
    )


def _sql_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"Invalid SQL identifier: {value!r}")
    return f'"{value}"'


def profile_sql_table(
    conn: Any, table: str, *, date_column: str | None = None, where: str = ""
) -> TableProfile:
    """Read the schema and exact totals, including rows in compressed Timescale chunks.

    The optional where clause is a trusted study-authored predicate. Aggregating the
    parent relation lets Timescale include compressed and uncompressed chunks and
    apply the source filter at the row level.
    """
    schema, separator, name = table.rpartition(".")
    schema = schema if separator else "public"
    relation = f"{_sql_identifier(schema)}.{_sql_identifier(name)}"
    if ";" in where:
        raise ValueError("Expected one SQL filter expression")
    clause = f" WHERE ({where})" if where else ""
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
            (schema, name),
        )
        columns = tuple(row[0] for row in cursor.fetchall())
        if not columns:
            raise ValueError(f"No visible columns in database relation {table}")
        if date_column is None:
            cursor.execute(f"SELECT count(*) FROM {relation}{clause}")
            return TableProfile(cursor.fetchone()[0], columns, None, None, None, None, 0)
        if date_column not in columns:
            raise ValueError(f"{table} has no date column {date_column!r}")
        column = _sql_identifier(date_column)
        day = f"{column}::date"
        valid = f"{day} BETWEEN %s AND %s"
        cutoff = (MIN_DATE, latest_date())
        cursor.execute(
            f"SELECT count(*), min({day}) FILTER (WHERE {valid}), "
            f"max({day}) FILTER (WHERE {valid}), "
            f"count(*) FILTER (WHERE NOT ({valid})), "
            f"count(*) FILTER (WHERE {column} IS NULL) FROM {relation}{clause}",
            cutoff * 3,
        )
        rows, first, last, impossible, unparseable = cursor.fetchone()
    return TableProfile(
        rows, columns, date_column, iso(first), iso(last), None, impossible, unparseable
    )
