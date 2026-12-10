"""Check CRSP file integrity and monthly return calculations on small fixtures."""

from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

pytestmark = pytest.mark.study


@pytest.fixture
def crsp_file(tmp_path: Path) -> tuple[Path, Path]:
    """Write a manifest and a price file with one repeated stock-day."""
    path = tmp_path / "prices.parquet"
    frame = pd.DataFrame(
        {
            "permno": [10001, 10001, 10001, 10002],
            "date": pd.to_datetime(["2000-01-03", "2000-01-03", "2001-01-02", "2001-01-02"]),
            "prc": [-10.0, -10.0, 12.0, 24.0],
            "ret": [0.02, 0.02, None, 0.04],
            "shrcd": [10.0, 10.0, 11.0, None],
        }
    )
    frame.to_parquet(path, row_group_size=1)
    sums_path = tmp_path / "SHA256SUMS.txt"
    checksum = sha256(path.read_bytes()).hexdigest()
    sums_path.write_text(f"{checksum}  {path.name}\n", encoding="utf-8")
    return path, sums_path


def test_integrity_flags_duplicate_permno_date(crsp_file: tuple[Path, Path]) -> None:
    """Count repeated keys across row groups without treating same-day stocks as repeats."""
    from check_crsp import crsp_integrity

    result = crsp_integrity(*crsp_file)
    assert result["duplicate_keys"] == 1
    assert result["sha256_matches"] is True
    assert result["rows"] == 4
    assert result["distinct_permnos"] == 2
    assert (result["date_min"], result["date_max"]) == ("2000-01-03", "2001-01-02")
    assert result["years_under_240_dates"] == {2000: 1, 2001: 1}
    assert result["negative_price_share"] == 0.5
    assert result["share_code_counts"] == {"10": 2, "11": 1, "null": 1}
    assert result["null_returns"] == 1


def test_integrity_reports_missing_delisting_column(crsp_file: tuple[Path, Path]) -> None:
    """Report that the ordinary return field gives no delisting return."""
    from check_crsp import crsp_integrity

    assert crsp_integrity(*crsp_file)["delisting_return_columns"] == []


def test_integrity_rejects_permno_that_overflows_packed_key(crsp_file: tuple[Path, Path]) -> None:
    """Refuse an identifier that would set the sign bit of a packed key."""
    from check_crsp import crsp_integrity

    path, sums_path = crsp_file
    frame = pd.read_parquet(path)
    frame.loc[0, "permno"] = 2**31
    frame.to_parquet(path)

    with pytest.raises(ValueError, match="31-bit"):
        crsp_integrity(path, sums_path)


def test_sample_permnos_is_deterministic_for_seed() -> None:
    """Draw a repeatable sample of distinct stocks independent of input ordering."""
    from check_crsp import sample_permnos

    candidates = [10001, 10002, 10003, 10004, 10005, 10006]
    sampled = sample_permnos(candidates, 3, 42)
    assert sampled == sample_permnos(candidates[::-1] + [10003], 3, 42)
    assert len(set(sampled)) == 3
    assert set(sampled) <= set(candidates)


def test_negative_price_uses_absolute_value() -> None:
    """Treat a negative quote as a positive price even when signs change between months."""
    from check_crsp import monthly_returns_from_daily

    dates = pd.to_datetime(["1999-12-31", "2000-01-31", "2000-02-29", "2000-04-28"])
    frame = pd.DataFrame({"date": dates, "prc": [-10.0, -11.0, 12.1, 18.15]})

    returns = monthly_returns_from_daily(frame)
    assert returns.loc["2000-01-31"] == pytest.approx(0.10)
    assert returns.loc["2000-02-29"] == pytest.approx(0.10)
    assert pd.isna(returns.loc["2000-04-30"])


def test_matched_months_compounds_total_return_across_reverse_split() -> None:
    """Compare a split month using each day's return and both shared closing dates."""
    from check_crsp import _matched_months

    dates = pd.to_datetime(["1999-12-31", "2000-01-03", "2000-01-04", "2000-01-31"])
    crsp = pd.DataFrame(
        {"date": dates, "prc": [10.0, 60.0, 62.4, 61.776], "ret": [0.25, 0.0, 0.04, -0.01]}
    )
    yahoo = pd.Series([10.0, 10.0, 10.4, 10.296], index=dates)

    paired = _matched_months(crsp, yahoo)

    assert paired.index.tolist() == [pd.Timestamp("2000-01-31")]
    assert paired["crsp_price_only"].iloc[0] == pytest.approx(5.1776)
    assert paired["crsp_total_return"].iloc[0] == pytest.approx(0.0296)
    assert paired["yahoo_return"].iloc[0] == pytest.approx(0.0296)


def test_matched_months_omits_invalid_return_and_different_closing_date() -> None:
    """Use the same months for both measures when a return or endpoint is unavailable."""
    from check_crsp import _matched_months

    dates = pd.to_datetime(
        ["1999-12-31", "2000-01-03", "2000-01-31", "2000-02-28", "2000-03-31", "2000-04-28"]
    )
    crsp = pd.DataFrame(
        {"date": dates, "prc": [10, 10, 11, 11, 11, 11], "ret": [0.0, float("nan"), 0.1, 0, 0, 0]}
    )
    yahoo_dates = dates.where(dates != pd.Timestamp("2000-02-28"), pd.Timestamp("2000-02-29"))
    yahoo = pd.Series([10, 10, 11, 11, 11, 11], index=yahoo_dates)

    paired = _matched_months(crsp, yahoo)

    assert paired.index.tolist() == [pd.Timestamp("2000-04-30")]
    assert paired["crsp_total_return"].iloc[0] == 0


def test_compare_with_yahoo_honors_published_first_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use the published symbol and omit the return starting before its first Yahoo date."""
    import check_crsp

    dates = pd.to_datetime(["1999-12-31", "2000-01-31", "2000-02-29"])
    path = tmp_path / "sample.parquet"
    pd.DataFrame(
        {"permno": [101] * 3, "date": dates, "prc": [100.0, 120.0, 132.0], "ret": [0, 0.20, 0.10]}
    ).to_parquet(path)
    closes = pd.DataFrame({"EXM": [100.0, 120.0, 126.0]}, index=dates.tz_localize("UTC"))
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [(77, 101, "EXM", date(2000, 1, 15))]
    monkeypatch.setattr(check_crsp, "CRSP_PATH", path)

    def read_bars(symbols: list[str], start: str, end: str) -> SimpleNamespace:
        return SimpleNamespace(close=closes[symbols].loc[start:end], provenance={})

    monkeypatch.setattr(check_crsp, "load_bars", read_bars)

    result = check_crsp.compare_with_yahoo(conn, [101])

    query = cursor.execute.call_args.args[0]
    assert query.lstrip().startswith("SELECT")
    assert "ref.splice_links" in query and "status = 'published'" in query
    assert result["release_id"] == 77
    assert result["samples"] == [{"permno": 101, "symbol": "EXM", "paired_months": 1}]
    assert result["total_return"]["largest_differences"][0]["month"] == "2000-02"
    assert result["total_return"]["max_abs_pts"] == pytest.approx(5)


def test_compare_with_yahoo_requires_published_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail before reading prices when no published link exists for the stock."""
    import check_crsp

    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchall.return_value = []
    read_bars = MagicMock(side_effect=AssertionError("Price read without a published link"))
    monkeypatch.setattr(check_crsp, "load_bars", read_bars)

    with pytest.raises(ValueError, match=r"no published link for \[101\]"):
        check_crsp.compare_with_yahoo(conn, [101])


def test_summarize_differences_values() -> None:
    """Use percentage points and measure the magnitudes of positive and negative differences."""
    from check_crsp import summarize_differences

    result = summarize_differences(pd.Series([0.0, -0.0004, 0.002, -0.04, float("nan")]))

    assert result == pytest.approx(
        {
            "n": 4,
            "median_abs_pts": 0.12,
            "p95_abs_pts": 3.43,
            "max_abs_pts": 4.0,
            "share_within_0_05pts": 0.5,
        }
    )


def test_sha_mismatch_reported_not_raised(crsp_file: tuple[Path, Path]) -> None:
    """Keep integrity findings when the retained manifest disagrees with the file."""
    from check_crsp import crsp_integrity

    path, sums_path = crsp_file
    expected = "0" * 64
    sums_path.write_text(f"{expected}  {path.name}\n", encoding="utf-8")

    result = crsp_integrity(path, sums_path)
    assert result["sha256_expected"] == expected
    assert result["sha256_actual"] != expected
    assert result["sha256_matches"] is False
    assert result["rows"] == 4
