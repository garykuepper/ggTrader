"""Exercise the held-source checks with local fixtures and read-only query doubles."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.study


class FakeConnection:
    """Return canned rows while recording SELECTs and their parameters."""

    def __init__(self, results: list[list[tuple[Any, ...]]]) -> None:
        self.results = iter(results)
        self.queries: list[tuple[str, tuple[Any, ...] | None]] = []
        self.rows: list[tuple[Any, ...]] = []

    @contextmanager
    def cursor(self) -> Iterator["FakeConnection"]:
        """Yield a cursor backed by the next canned result."""
        yield self

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        """Reject writes and record the query."""
        assert sql.lstrip().upper().startswith(("SELECT ", "WITH "))
        self.queries.append((sql, params))
        self.rows = next(self.results)

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return all rows for the current query."""
        return self.rows

    def fetchone(self) -> tuple[Any, ...]:
        """Return the first row for the current query."""
        return self.rows[0]


def test_expected_trading_days_skips_weekends_and_holidays() -> None:
    from check_held_other import expected_trading_days

    assert expected_trading_days(date(2026, 11, 25), date(2026, 11, 30), [date(2026, 11, 26)]) == [
        date(2026, 11, 25),
        date(2026, 11, 27),
        date(2026, 11, 30),
    ]


def test_forward_report_lists_missed_days() -> None:
    from check_held_other import forward_collection_report

    wed, fri = date(2026, 11, 25), date(2026, 11, 27)
    conn = FakeConnection(
        [
            [
                (wed, "nasdaq+alpaca-sip", 1, datetime(2026, 11, 25, 22, tzinfo=UTC)),
                (fri, "yahoo-shares", 2, datetime(2026, 11, 27, tzinfo=UTC)),
            ],
            [(wed, 10)],
            [(wed, 9)],
            [(wed, 1)],
            [(fri, 20)],
            [(wed, 3)],
        ]
    )
    result = forward_collection_report(conn, wed, as_of=datetime(2026, 11, 28, hour=2, tzinfo=UTC))
    assert result["missed_expected_days"] == [fri.isoformat()]
    assert result["days_collected"] == [wed.isoformat()]
    assert result["per_day"][wed.isoformat()]["daily_bars"] == 9
    assert result["per_day"][fri.isoformat()]["shares_outstanding"] == 20
    assert result["runs"] == 3
    assert result["first_daily_capture_by_day"] == {
        wed.isoformat(): datetime(2026, 11, 25, 22, tzinfo=UTC),
    }
    assert conn.queries[0][1] == (wed, fri)


def test_spread_first_year_reads_min_date(tmp_path: Path) -> None:
    from check_held_other import spread_first_year

    path = tmp_path / "data.csv"
    path.write_text("key,yyyymm,spread\na,200002,0.2\nb,195812,0.3\n", encoding="utf-8")
    assert spread_first_year(path) == 1958


def test_not_loaded_profiles_flags_impossible_dates(tmp_path: Path) -> None:
    from check_held_other import not_loaded_profiles

    path = tmp_path / "insiders.csv"
    path.write_text(
        "date,symbol\n0015-03-01,A\n2024-12-02,A\n2024-12-02,A\n3031-01-01,B\n?,C\n",
        encoding="utf-8",
    )
    profile = not_loaded_profiles({"insider-trades": path})["insider-trades"]
    assert (profile.rows, profile.date_min, profile.date_max) == (5, "2024-12-02", "2024-12-02")
    assert (profile.impossible_dates, profile.unparseable_dates) == (2, 1)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (date(2026, 11, 27), date(2026, 11, 27), [date(2026, 11, 27)]),
        (date(2026, 11, 29), date(2026, 11, 29), []),
        (date(2026, 11, 30), date(2026, 11, 29), []),
    ],
)
def test_expected_trading_days_boundaries(start: date, end: date, expected: list[date]) -> None:
    from check_held_other import expected_trading_days

    assert expected_trading_days(start, end, []) == expected


def test_forward_counts_early_close_and_excludes_unsettled_day() -> None:
    from check_held_other import forward_collection_report

    friday = date(2026, 11, 27)
    empty = FakeConnection([])
    assert (
        forward_collection_report(empty, friday, as_of=datetime(2026, 11, 27, 18, 14, tzinfo=UTC))[
            "expected_days"
        ]
        == []
    )
    assert not empty.queries

    settled = FakeConnection([[], [], [], [], [], []])
    result = forward_collection_report(
        settled, friday, as_of=datetime(2026, 11, 27, 18, 15, tzinfo=UTC)
    )
    assert result["missed_expected_days"] == [friday.isoformat()]
    assert all(count == 0 for count in result["per_day"][friday.isoformat()].values())


def test_forward_report_separates_catchup_from_same_day_capture() -> None:
    from check_held_other import forward_collection_report

    day = date(2026, 11, 30)
    conn = FakeConnection(
        [
            [
                (
                    day,
                    "nasdaq+alpaca-sip:catchup-from:2026-11-27",
                    1,
                    datetime(2026, 12, 1, tzinfo=UTC),
                )
            ],
            [],
            [],
            [],
            [],
            [],
        ]
    )
    result = forward_collection_report(conn, day, as_of=datetime(2026, 12, 1, tzinfo=UTC))
    assert result["catchup_days"] == [day.isoformat()]
    assert result["same_day_listing_days"] == []
    assert result["days_with_bars"] == []
    assert result["missed_expected_days"] == []


def test_spread_empty_and_invalid_months_have_no_first_year(tmp_path: Path) -> None:
    from check_held_other import spread_first_year

    path = tmp_path / "data.csv"
    path.write_text("YYYYMM\n000101\n202413\n\n", encoding="utf-8")
    assert spread_first_year(path) is None


def test_not_loaded_profiles_reads_parquet_dates(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from check_held_other import not_loaded_profiles

    path = tmp_path / "insider.parquet"
    pq.write_table(pa.table({"date": [date(2031, 1, 1), date(2024, 1, 3), None]}), path)
    profile = not_loaded_profiles({"insider-trades": path})["insider-trades"]
    assert (profile.date_min, profile.date_max) == ("2024-01-03", "2024-01-03")
    assert (profile.impossible_dates, profile.unparseable_dates) == (1, 1)


def test_not_loaded_profiles_rejects_an_unknown_format(tmp_path: Path) -> None:
    from check_held_other import not_loaded_profiles

    with pytest.raises(ValueError, match="Unsupported"):
        not_loaded_profiles({"insider-trades": tmp_path / "data.bin"})


def test_coverage_keeps_source_years_without_reference_and_zero_matches() -> None:
    from check_held_other import coverage_ratio_by_year

    conn = FakeConnection([[(1967, 5, 5, 0, 0, None), (1968, 11, 10, 20, 0, 0.0)]])
    result = coverage_ratio_by_year(conn, "market.spread_monthly", "kaggle_crsp.daily")
    assert result["matched_stock_months"].tolist() == [0, 0]
    assert result["coverage_ratio"].isna().tolist() == [True, False]
    assert result["coverage_ratio"].iloc[1] == 0
    assert "count(DISTINCT" not in conn.queries[0][0]  # Count once after deduplicating keys.
    assert "shrcd IN (10, 11)" in conn.queries[0][0]


def test_coverage_rejects_unregistered_relations_without_querying() -> None:
    from check_held_other import coverage_ratio_by_year

    with pytest.raises(ValueError, match="Unsupported"):
        coverage_ratio_by_year(
            FakeConnection([]), "market.spread_monthly; DROP", "kaggle_crsp.daily"
        )


def test_validate_live_schema_records_columns_and_hypertable_size() -> None:
    from held_other_sql import validate_live_schema

    conn = FakeConnection([[("forward", "loads", "day", "date")], [("forward", "loads", 4096)]])
    assert validate_live_schema(conn, {"forward.loads": ("day",)}) == {
        "forward.loads": {"columns": {"day": "date"}, "hypertable_bytes": 4096}
    }
    assert "hypertable_size" in conn.queries[-1][0]


def test_validate_live_schema_rejects_missing_columns_before_table_reads() -> None:
    from held_other_sql import validate_live_schema

    conn = FakeConnection([[("forward", "loads", "source", "text")]])
    with pytest.raises(ValueError, match=r"forward.loads.*day"):
        validate_live_schema(conn, {"forward.loads": ("day",)})
    assert len(conn.queries) == 1


def test_forward_yahoo_continues_after_error_and_stops_on_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd
    import yfinance as yf
    from held_other_forward import yahoo_comparison

    day = date(2026, 12, 1)
    conn = FakeConnection([[(day, symbol, 98.0, 101.0, 97.0, 100.0, 53, 4) for symbol in "ABCDE"]])
    called = []

    class Ticker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            called.append(symbol)

        def history(self, **kwargs: Any) -> pd.DataFrame:
            assert kwargs["start"] == day
            assert kwargs["end"] == date(2026, 12, 2)
            assert kwargs["auto_adjust"] is False
            assert kwargs["raise_errors"] is True
            if self.symbol == "A":
                raise LookupError
            if self.symbol == "C":
                return pd.DataFrame()
            if self.symbol == "D":
                raise RuntimeError("Too many requests")
            return pd.DataFrame(
                {"Open": [96], "High": [101], "Low": [97], "Close": [98], "Volume": [55]},
                index=pd.to_datetime([day]),
            )

    monkeypatch.setattr(yf, "Ticker", Ticker)
    result = yahoo_comparison(conn, [day])
    assert called == ["A", "B", "C", "D"]
    assert result["rate_limited"] is True
    assert result["unattempted_symbols"] == ["E"]
    assert [row["error"] for row in result["failures"]] == [
        "LookupError",
        "missing session",
        "RuntimeError",
    ]
    assert result["observations"][0]["close_difference_pct"] == pytest.approx(2 / 98 * 100)
    assert result["summary"]["compared"] == 1


def test_empty_yahoo_selection_returns_without_a_query() -> None:
    from check_held_other import forward_vs_yahoo

    assert forward_vs_yahoo(FakeConnection([]), []) == {}


def test_cli_dispatches_other_without_running_live(monkeypatch: pytest.MonkeyPatch) -> None:
    import check_held_other
    from run import main

    paths = []

    def capture(destination: Path) -> None:
        paths.append(destination)

    monkeypatch.setattr(check_held_other, "run_other", capture)
    assert main(["--phase", "2", "--only", "other"]) == 0
    assert paths[0].name == "data-source-verification"


def test_forward_rejects_naive_clock_and_handles_future_start() -> None:
    from check_held_other import forward_collection_report

    conn = FakeConnection([])
    with pytest.raises(ValueError, match="timezone"):
        forward_collection_report(conn, date(2026, 12, 1), as_of=datetime(2026, 12, 2))
    result = forward_collection_report(
        conn, date(2026, 12, 2), as_of=datetime(2026, 12, 1, tzinfo=UTC)
    )
    assert result["expected_days"] == []


def test_schema_marks_ordinary_tables_without_a_size() -> None:
    from held_other_sql import validate_live_schema

    conn = FakeConnection([[("forward", "loads", "day", "date")], []])
    assert (
        validate_live_schema(conn, {"forward.loads": ("day",)})["forward.loads"]["hypertable_bytes"]
        is None
    )


def test_missing_spread_header_fails_clearly(tmp_path: Path) -> None:
    from check_held_other import spread_first_year

    path = tmp_path / "data.csv"
    path.write_text("date\n202312\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YYYYMM"):
        spread_first_year(path)


def test_file_scanner_counts_duplicates_resumes_and_detects_changed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import held_other_files as files
    from inventory_specs import FILES, HeldSpec, Input

    data = tmp_path / "wiki.csv"
    data.write_text("ticker,date\nA,2000-01-01\nA,2000-01-01\n", encoding="utf-8")
    spec = HeldSpec("quandl-wiki", "equity", FILES, "ticker", (Input(data, "date", reader="csv"),))
    catalog = HeldSpec(
        "catalog", "equity", FILES, "none", (Input("https://example.com", reader="catalog"),)
    )
    monkeypatch.setattr(files, "HELD_SOURCE_SPECS", (spec, catalog))
    inventory = tmp_path / "inventory.csv"
    inventory.write_text(
        "source_id,status,location\n"
        f"quandl-wiki,held-not-loaded,{data}\n"
        "catalog,held-not-loaded,https://example.com\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint.json"
    first = files.HeldFileScan(checkpoint, {"code": "a"}).run(inventory)
    assert first["quandl-wiki"][0]["profile"]["duplicate_keys"] == 1
    assert first["catalog"][0]["status"] == "no retained file"

    def bad_profile(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("must only reach this when rescanning")

    monkeypatch.setattr(files, "profile_csv", bad_profile)
    assert files.HeldFileScan(checkpoint, {"code": "a"}).run(inventory) == first
    changed_code = files.HeldFileScan(checkpoint, {"code": "b"}).run(inventory)
    assert changed_code["quandl-wiki"][0]["status"] == "unreadable"
    data.write_text("ticker,date\nA,2000-01-01\n", encoding="utf-8")
    changed = files.HeldFileScan(checkpoint, {"code": "a"}).run(inventory)
    assert changed["quandl-wiki"][0]["status"] == "unreadable"
    data.unlink()
    missing = files.HeldFileScan(checkpoint, {"code": "a"}).run(inventory)
    assert missing["quandl-wiki"][0]["status"] == "missing files"
    inventory.write_text("source_id,status,location\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        files.HeldFileScan(checkpoint, {"code": "a"}).run(inventory)


def test_facts_measurement_counts_exact_duplicate_rows_in_batch(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from held_other_files import _profile
    from inventory_specs import FILES, HeldSpec, Input

    path = tmp_path / "facts.parquet"
    day = date(2025, 1, 1)
    pq.write_table(pa.table({"end": [day, day, day], "value": [1, 1, 2]}), path)
    source = Input(path, "end", reader="parquet")
    spec = HeldSpec("sec-company-facts", "filings", FILES, "none", (source,))
    profile, scope, keys = _profile(spec, source, path)
    assert profile is not None
    assert profile.duplicate_keys == 1
    assert "lower bound" in scope
    assert keys == ("end", "value")


def test_monthly_details_checks_scope_and_preserves_null_size_port() -> None:
    from held_other_sql import monthly_details

    with pytest.raises(ValueError, match="incomplete"):
        monthly_details(FakeConnection([[(2, "large_stocks_only")]]))
    day = date(2000, 1, 31)
    result = monthly_details(
        FakeConnection(
            [
                [
                    (1, "includes_dead_stocks"),
                    (2, "large_stocks_only"),
                    (10, "unaudited_sample"),
                    (12, "unaudited_sample"),
                ],
                [(11, 4, day, day)],
                [("large", 9), (None, 2)],
                [(day, 1, 20, 4)],
                [(30, 12, 4, 2, day, day, 10)],
                [(31, 5, day, day, 8)],
            ]
        )
    )
    assert result["mcgill"]["size_port_rows"][-1] == {"label": None, "rows": 2}
    assert result["mcgill"]["size_check"][0]["mcgill"] == 4
    assert result["spread"]["linked_rows"] == 12
    assert result["osap"]["labels_after_audit_day"] == 8


def test_sec_profiles_filter_each_trade_and_filing_extremum() -> None:
    from held_other_sql import SEC_LOADS, sec_profiles

    day = date(2004, 1, 2)
    columns = [column for _, column in SEC_LOADS.values()]
    columns += ["transaction_date", "filing_date", "transaction_date"]
    conn = FakeConnection(
        [result for column in columns for result in [[(column,)], [(5, day, day, 2, 0)]]]
    )
    records = sec_profiles(conn)
    assert records["form4-transactions"].impossible_dates == 2
    assert records["form4-filing-dates"].date_min == day.isoformat()
    assert records["house-ptr-transactions"].date_max == day.isoformat()
    for sql, params in conn.queries[-6:][1::2]:
        assert sql.count("FILTER") == 4
        assert params is not None and params[0] == date(1900, 1, 1)


def test_yahoo_rejects_nonfinite_bar_without_misreporting_a_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pandas as pd
    import yfinance as yf
    from held_other_forward import yahoo_comparison

    day = date(2026, 12, 1)

    class Ticker:
        def __init__(self, symbol: str) -> None:
            assert symbol == "BRK-B"

        def history(self, **kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame(
                {"Open": [1], "High": [1], "Low": [1], "Close": [float("nan")], "Volume": [0]},
                index=pd.to_datetime([day]),
            )

    monkeypatch.setattr(yf, "Ticker", Ticker)
    conn = FakeConnection([[(day, "BRK.B", 1, 1, 1, 1, 0, 4)]])
    result = yahoo_comparison(conn, [day])
    assert result["summary"] == {}
    assert result["failures"] == [{"symbol": "BRK.B", "days": [day], "error": "invalid bar"}]
