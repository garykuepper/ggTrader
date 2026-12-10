"""Exercise source profiles with local files and a recording SQL connection."""

from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytestmark = pytest.mark.study


def test_profile_parquet_counts_rows_and_dates(tmp_path: Path) -> None:
    from table_profile import profile_parquet

    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"date": [date(2020, 1, 4), date(2020, 1, 2)], "close": [3, 4]}), path)

    result = profile_parquet(path, date_column="date")

    assert result.rows == 2
    assert result.columns == ("date", "close")
    assert result.date_column == "date"
    assert (result.date_min, result.date_max) == ("2020-01-02", "2020-01-04")
    assert result.duplicate_keys is None


def test_profile_csv_counts_duplicates_on_keys(tmp_path: Path) -> None:
    from table_profile import profile_csv

    path = tmp_path / "sample.csv"
    path.write_text("id;date;value\na;2020-01-02;1\na;2020-01-02;2\nb;2020-01-02;3\n")

    result = profile_csv(path, date_column="date", key_columns=("id", "date"), delimiter=";")

    assert result.rows == 3
    assert result.duplicate_keys == 1


def test_profile_counts_impossible_dates_separately(tmp_path: Path) -> None:
    from table_profile import profile_csv, profile_parquet

    dates = ["1000-01-01", "2001-01-02", "2020-01-01", "2999-01-02"]
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("date\n" + "\n".join(dates) + "\n")
    parquet_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"date": [date.fromisoformat(value) for value in dates]}), parquet_path)

    for result in (
        profile_csv(csv_path, date_column="date"),
        profile_parquet(parquet_path, date_column="date"),
    ):
        assert result.rows == 4
        assert result.impossible_dates == 2
        assert (result.date_min, result.date_max) == ("2001-01-02", "2020-01-01")


def test_profile_sql_table_issues_only_select() -> None:
    from table_profile import profile_sql_table

    class RecordingCursor:
        def __init__(self) -> None:
            self.statements: list[str] = []

        def __enter__(self) -> "RecordingCursor":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def execute(self, statement: str, params: Any = None) -> None:
            self.statements.append(statement)

        def fetchall(self) -> list[tuple[str]]:
            return [("id",), ("day",)]

        def fetchone(self) -> tuple[int, date, date, int, int]:
            return 5, date(2020, 1, 2), date(2020, 1, 3), 1, 2

    class Connection:
        def cursor(self) -> RecordingCursor:
            return cursor

    cursor = RecordingCursor()

    result = profile_sql_table(Connection(), "public.sample", date_column="day", where="id = 1")

    assert result.rows == 5
    assert result.columns == ("id", "day")
    assert result.unparseable_dates == 2
    assert '"day" IS NULL' in cursor.statements[-1]
    assert result.impossible_dates == 1
    assert (result.date_min, result.date_max) == ("2020-01-02", "2020-01-03")
    assert cursor.statements
    assert all(statement.startswith("SELECT") for statement in cursor.statements)
    assert "id = 1" in cursor.statements[-1]


def test_profile_csv_empty_file_counts_zero_rows(tmp_path: Path) -> None:
    from table_profile import profile_csv

    path = tmp_path / "empty.csv"
    path.touch()

    result = profile_csv(path, date_column="date", key_columns=("id",))

    assert result.rows == result.duplicate_keys == result.impossible_dates == 0
    assert result.columns == ()
    assert (result.date_min, result.date_max) == (None, None)


def test_profile_csv_counts_rows_with_missing_dates(tmp_path: Path) -> None:
    from table_profile import profile_csv

    path = tmp_path / "missing-date.csv"
    path.write_text("id,date\na,\nb,2020-01-02\n")

    result = profile_csv(path, date_column="date")

    assert result.rows == 2
    assert result.impossible_dates == 0
    assert (result.date_min, result.date_max) == ("2020-01-02", "2020-01-02")


def test_csv_counts_blank_unparseable_and_short_rows(tmp_path: Path) -> None:
    from table_profile import profile_csv

    path = tmp_path / "dates.csv"
    path.write_text("id,date,key\na,2020-01-02,k\nb,,m\nc,unknown,n\nd\ne,2999-01-01,p\n")

    result = profile_csv(path, date_column="date", key_columns=("key",))

    assert result.rows == 5
    assert result.unparseable_dates == 3
    assert result.impossible_dates == 1
    assert result.duplicate_keys == 0
    assert (result.date_min, result.date_max) == ("2020-01-02", "2020-01-02")


@pytest.mark.parametrize(
    "dates",
    [
        pa.array([None, "2020-01-02", "unknown"], type=pa.string()),
        pa.array([None, date(2020, 1, 2), None], type=pa.date32()),
    ],
)
def test_parquet_counts_unreadable_dates_in_text_and_date_columns(
    tmp_path: Path, dates: pa.Array
) -> None:
    from table_profile import profile_parquet

    path = tmp_path / "dates.parquet"
    pq.write_table(pa.table({"date": dates}), path)

    result = profile_parquet(path, date_column="date")

    assert result.rows == 3
    assert result.unparseable_dates == 2
    assert result.impossible_dates == 0
    assert (result.date_min, result.date_max) == ("2020-01-02", "2020-01-02")
