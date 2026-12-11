"""Exercise the held-source checks with local fixtures and read-only query doubles."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from ggTrader.utils.study import load_driver, study_dir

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
        forward_collection_report(empty, friday, as_of=datetime(2026, 11, 27, 22, 30, tzinfo=UTC))[
            "expected_days"
        ]
        == []
    )
    assert not empty.queries

    settled = FakeConnection([[], [], [], [], [], []])
    result = forward_collection_report(
        settled, friday, as_of=datetime(2026, 11, 27, 22, 31, tzinfo=UTC)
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


@pytest.mark.parametrize("replace_result", [False, True])
def test_cli_dispatches_other_without_running_live(
    monkeypatch: pytest.MonkeyPatch, replace_result: bool
) -> None:
    import check_held_other

    driver = load_driver(study_dir(__file__) / "code/run.py")

    paths = []

    def capture(destination: Path, *, replace_existing: bool) -> None:
        paths.append((destination, replace_existing))

    monkeypatch.setattr(check_held_other, "run_other", capture)
    args = ["--phase", "2", "--only", "other"]
    if replace_result:
        args.append("--replace-held-other-result")
    assert driver.main(args) == 0
    assert [(path.name, replace) for path, replace in paths] == [
        ("data-source-verification", replace_result)
    ]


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


def test_facts_measurement_counts_identical_row_fingerprints(tmp_path: Path) -> None:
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
    assert "row fingerprints" in scope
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


def test_bar_profiles_count_repeated_minutes_and_identical_pilot_observations(
    tmp_path: Path,
) -> None:
    import json

    from inventory_readers import measure
    from inventory_specs import Input

    day = "2026-01-02"
    bars = tmp_path / "minute.json"
    bars.write_text(
        json.dumps({"records": [{"t": day, "o": 1}, {"t": day, "o": 2}]}),
        encoding="utf-8",
    )
    intraday = measure(None, Input(bars, "t", reader="bars"), tmp_path, count_duplicates=True)
    assert intraday is not None and intraday.duplicate_keys == 1

    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for index in range(3):
        row = {"session_date": day, "price_basis": "raw", "c": 3 if index > 1 else 2}
        (pilot / str(index)).write_text(json.dumps(row), encoding="utf-8")
    massive = measure(
        None,
        Input(pilot / "*", "session_date", reader="massive"),
        tmp_path,
        count_duplicates=True,
    )
    assert massive is not None and massive.duplicate_keys == 1


def test_fama_french_duplicate_scope_keeps_portfolio_tables_separate(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from inventory_readers import measure
    from inventory_specs import Input

    archive = tmp_path / "french.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr(
            "first.csv",
            "Title\n,Small\n202401,1\n202401,2\n\n,Large\n202401,3\n",
        )
        handle.writestr("second.csv", "Title\n,Small\n202401,1\n")
    profile = measure(
        None, Input(archive, "period", reader="french"), tmp_path, count_duplicates=True
    )
    assert profile is not None
    assert profile.rows == 4
    assert profile.duplicate_keys == 1


def test_facts_detects_repeats_across_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import held_other_files as files
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(files, "FACTS_BATCH_SIZE", 2)
    path = tmp_path / "facts.parquet"
    pq.write_table(pa.table({"end": [date(2025, 1, 1)] * 4, "value": [1, 2, 1, 3]}), path)
    assert files._facts(path, "end").duplicate_keys == 1


@pytest.mark.parametrize("attempts", [1, 2])
def test_driver_retains_schema_failure_as_separate_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: int,
) -> None:
    import json
    from contextlib import nullcontext

    import check_held_other

    (tmp_path / "inventory.csv").write_text("source_id,status,location\n", encoding="utf-8")

    def invalid_schema(connection: Any, required: Any) -> dict[str, Any]:
        raise ValueError("Missing audit columns: {'forward.loads': ['day']}")

    class FixedDatetime:
        @staticmethod
        def now(tz: Any) -> datetime:
            return datetime(2026, 12, 10, tzinfo=tz)

    monkeypatch.setattr(check_held_other, "datetime", FixedDatetime)
    monkeypatch.setattr(check_held_other, "connect_readonly", lambda: object())
    monkeypatch.setattr(check_held_other, "closing", nullcontext)
    monkeypatch.setattr(check_held_other, "validate_live_schema", invalid_schema)
    for _ in range(attempts):
        with pytest.raises(RuntimeError, match="live schema"):
            check_held_other.run_other(tmp_path)
    records = list(tmp_path.glob("_held_other_failure_*.json"))
    assert len(records) == attempts
    for record in records:
        payload = json.loads(record.read_text(encoding="utf-8"))
        assert payload["failure"]["step"] == "live schema"
        assert payload["provenance"]["git_sha"]
        assert payload["elapsed_s"] >= 0
    assert not (tmp_path / "_held_other_check.json").exists()


@pytest.mark.parametrize("event_file", [True, False])
def test_membership_feature_files_use_the_stock_or_event_key(
    tmp_path: Path, event_file: bool
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from held_other_files import _profile
    from inventory_specs import FILES, HeldSpec, Input

    day = date(2025, 1, 1)
    path = tmp_path / "membership.parquet"
    fields = (
        {"Removed Ticker": ["A", "A", "B"], "Added Ticker": ["C", "C", "D"]}
        if event_file
        else {"Ticker": ["A", "A", "B"]}
    )
    pq.write_table(pa.table({"Date": [day] * 3, **fields}), path)
    source = Input(path, "Date", reader="parquet")
    spec = HeldSpec("sp500-membership-features", "membership", FILES, "ticker", (source,))
    profile, _, key = _profile(spec, source, path)
    assert profile is not None
    assert profile.duplicate_keys == 1
    assert set(key) == {"Date", *fields}


def test_clean_retry_reuses_only_unchanged_file_profile_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import held_other_files as files
    from inventory_specs import FILES, HeldSpec, Input

    sources = []
    for name in ("first", "second"):
        data = tmp_path / f"{name}.csv"
        data.write_text("date\n2026-01-02\n", encoding="utf-8")
        sources.append(
            HeldSpec(name, "equity", FILES, "none", (Input(data, "date", reader="csv"),))
        )
    inventory = tmp_path / "inventory.csv"
    inventory.write_text(
        "source_id,status,location\n"
        + "".join(f"{spec.source_id},{FILES},{spec.inputs[0].location}\n" for spec in sources),
        encoding="utf-8",
    )
    monkeypatch.setattr(files, "HELD_SOURCE_SPECS", tuple(sources))
    checkpoint = tmp_path / "checkpoint.json"
    old_code = {"git_sha": "first", "git_dirty": False}
    new_code = {"git_sha": "second", "git_dirty": False}
    shared = {"inventory_sha256": "same", "date": "2026-01-02"}
    original = files.HeldFileScan(checkpoint, {"code": old_code, **shared}).run(inventory)

    monkeypatch.setattr(files, "FILE_PROFILE_VERSION", {"second": 2})
    retried = files.HeldFileScan(checkpoint, {"code": new_code, **shared})
    assert retried.run(inventory) == original
    assert retried.reused == {"first": old_code}

    dirty = files.HeldFileScan(checkpoint, {"code": {**old_code, "git_dirty": True}, **shared})
    assert dirty.run(inventory) == original
    assert dirty.reused == {}


def test_forward_full_deadline_respects_pacific_daylight_time() -> None:
    from check_held_other import forward_collection_report

    day = date(2026, 7, 6)
    still_running = forward_collection_report(
        FakeConnection([]), day, as_of=datetime(2026, 7, 6, 21, 30, tzinfo=UTC)
    )
    assert still_running["expected_days"] == []
    eligible = forward_collection_report(
        FakeConnection([[], [], [], [], [], []]),
        day,
        as_of=datetime(2026, 7, 6, 21, 31, tzinfo=UTC),
    )
    assert eligible["missed_expected_days"] == [day.isoformat()]


def test_changed_file_during_profile_is_reported_without_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import held_other_files as files
    from inventory_specs import FILES, HeldSpec, Input

    path = tmp_path / "moving.csv"
    path.write_text("date\n2026-01-02\n", encoding="utf-8")
    source = Input(path, "date", reader="csv")
    spec = HeldSpec("moving", "equity", FILES, "none", (source,))
    registry = tmp_path / "inventory.csv"
    registry.write_text(f"source_id,status,location\nmoving,{FILES},{path}\n", encoding="utf-8")
    monkeypatch.setattr(files, "HELD_SOURCE_SPECS", (spec,))
    profile_csv = files.profile_csv

    def change(path: Path, **kwargs: Any) -> Any:
        profile = profile_csv(path, **kwargs)
        with path.open("a", encoding="utf-8") as stream:
            stream.write("2026-01-03\n")
        return profile

    monkeypatch.setattr(files, "profile_csv", change)
    checkpoint = tmp_path / "checkpoint.json"
    result = files.HeldFileScan(checkpoint, {}).run(registry)
    assert result["moving"][0]["status"] == "files changed during profile"
    assert not checkpoint.exists()


def test_other_run_refuses_existing_result_before_reading_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import check_held_other

    result = tmp_path / "_held_other_check.json"
    result.write_text("original", encoding="utf-8")

    def unexpected_connection() -> None:
        pytest.fail("The existing result must be rejected before opening the database")

    monkeypatch.setattr(check_held_other, "connect_readonly", unexpected_connection)
    with pytest.raises(FileExistsError, match="--replace-held-other-result"):
        check_held_other.run_other(tmp_path)
    assert result.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [result]


def test_held_result_writer_requires_explicit_replacement(tmp_path: Path) -> None:
    import json

    from check_held_other import write_held_result

    result = tmp_path / "_held_other_check.json"
    metadata = {"started_utc": "2026-12-10T00:00:00Z", "elapsed_s": 1, "peak_rss_kib": 10}
    metadata["git_sha"] = "capture-sha"
    write_held_result(result, {"rows": 1}, metadata)
    original = result.read_bytes()
    with pytest.raises(FileExistsError, match="--replace-held-other-result"):
        write_held_result(result, {"rows": 2}, metadata)
    assert result.read_bytes() == original

    write_held_result(result, {"rows": 3}, metadata, replace_existing=True)
    payload = json.loads(result.read_text())
    assert payload["rows"] == 3
    assert payload["provenance"] == {"git_sha": "capture-sha"}


def test_other_replacement_flag_is_scoped_to_other(capsys: pytest.CaptureFixture[str]) -> None:
    driver = load_driver(study_dir(__file__) / "code/run.py")

    with pytest.raises(SystemExit) as exc:
        driver.main(["--phase", "2", "--only", "eps", "--replace-held-other-result"])
    assert exc.value.code == 2
    assert "requires --phase 2 --only other" in capsys.readouterr().err
