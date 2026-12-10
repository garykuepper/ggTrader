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


def _latest_date() -> date:
    return datetime.now(UTC).date() + timedelta(days=1)


def _parse_date(value: str | date | None) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return _parse_label(value) if value else None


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


def _profile_dates(
    dates: Iterable[str | date | None], latest: date
) -> tuple[date | None, date | None, int]:
    first = last = None
    impossible = 0
    for value in dates:
        day = _parse_date(value)
        if day is None:
            continue
        if not MIN_DATE <= day <= latest:
            impossible += 1
            continue
        if first is None or day < first:
            first = day
        if last is None or day > last:
            last = day
    return first, last, impossible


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
        impossible = 0
        keys = set()
        latest = _latest_date()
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
                        excluded = len(days) - days.null_count - (pc.sum(valid).as_py() or 0)
                    else:
                        low, high, excluded = _profile_dates(values.to_pylist(), latest)
                    if low is not None and (first is None or low < first):
                        first = low
                    if high is not None and (last is None or high > last):
                        last = high
                    impossible += excluded
        rows = parquet.metadata.num_rows
    return TableProfile(
        rows,
        columns,
        date_column,
        _iso(first),
        _iso(last),
        rows - len(keys) if key_columns else None,
        impossible,
    )


def _iso(value: date | None) -> str | None:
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
        rows = 0
        keys = set()

        def dates() -> Iterable[str | None]:
            nonlocal rows
            for row in reader:
                if not row:
                    continue
                rows += 1
                if key_indexes:
                    keys.add(tuple(row[index] for index in key_indexes))
                if date_index is not None:
                    yield row[date_index]

        first, last, impossible = _profile_dates(dates(), _latest_date())
    return TableProfile(
        rows,
        columns,
        date_column,
        _iso(first),
        _iso(last),
        rows - len(keys) if key_columns else None,
        impossible,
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
        day = f"{_sql_identifier(date_column)}::date"
        valid = f"{day} BETWEEN %s AND %s"
        cutoff = (MIN_DATE, _latest_date())
        cursor.execute(
            f"SELECT count(*), min({day}) FILTER (WHERE {valid}), "
            f"max({day}) FILTER (WHERE {valid}), "
            f"count(*) FILTER (WHERE NOT ({valid})) FROM {relation}{clause}",
            cutoff * 3,
        )
        rows, first, last, impossible = cursor.fetchone()
    return TableProfile(rows, columns, date_column, _iso(first), _iso(last), None, impossible)
