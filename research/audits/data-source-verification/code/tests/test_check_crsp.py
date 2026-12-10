"""Check CRSP file integrity and monthly return calculations on small fixtures."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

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
