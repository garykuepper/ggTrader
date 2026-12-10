"""Test security and security-month overlap on local Parquet fixtures."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import osap_overlap as oo  # noqa: E402

pytestmark = pytest.mark.study


def test_compute_osap_crsp_overlap_measures_denominators_and_tail_rows(tmp_path: Path) -> None:
    crsp_path = tmp_path / "crsp.parquet"
    osap_path = tmp_path / "osap.parquet"
    pq.write_table(
        pa.table(
            {
                "permno": [10001, 10001, 10002],
                "year": [2024, 2024, 2024],
                "month": [11, 12, 12],
            }
        ),
        crsp_path,
    )
    pq.write_table(
        pa.table(
            {
                "permno": [10001, 10003, 10001, None],
                "yyyymm": [202412, 202412, 202601, 202412],
                "BM": [0.5, 0.7, 0.5, 0.1],
            }
        ),
        osap_path,
    )
    res = oo.compute_osap_crsp_overlap(osap_path, crsp_path)
    assert res.matched_sec_months == 1
    assert res.crsp_sec_months == 3
    assert res.osap_sec_months == 3
    assert res.osap_post_2024_rows == 1
    assert res.osap_post_2025_rows == 1
    assert res.osap_max_yyyymm == 202601
    assert res.osap_predictor_count == 1


def test_overlap_counts_tail_rows_before_deduplication(tmp_path: Path) -> None:
    """Count valid rows in the tails and distinct keys in the overlap."""
    crsp_path = tmp_path / "crsp.parquet"
    osap_path = tmp_path / "osap.parquet"
    pq.write_table(
        pa.table(
            {
                "permno": ["10001", "10001", "10001", "10002", "10003"],
                "year": [2024, 2024, 2024, 2024, None],
                "month": [12, 12, 112, 12, 12],
            }
        ),
        crsp_path,
    )
    pq.write_table(
        pa.table(
            {
                "permno": [10001.0, 10001.0, 10001.0, 10001.0, None, 10003.0, 10004.0],
                "yyyymm": [202412, 202512, 202601, 202601, 202710, None, 202613],
                "BM": [0.5] * 7,
            }
        ),
        osap_path,
    )

    result = oo.compute_osap_crsp_overlap(osap_path, crsp_path)

    assert result.crsp_rows == 5
    assert result.osap_rows == 7
    assert result.crsp_permnos == 2
    assert result.osap_permnos == result.matched_permnos == 1
    assert result.crsp_sec_months == 2
    assert result.osap_sec_months == 3
    assert result.matched_sec_months == 1
    assert result.crsp_sec_month_pct == 50.0
    assert result.osap_sec_month_pct == pytest.approx(100.0 / 3)
    assert result.osap_post_2024_rows == 3
    assert result.osap_post_2025_rows == 2
    assert result.osap_max_yyyymm == 202601
    assert result.sample_columns == ["permno", "yyyymm", "BM"]


def test_overlap_handles_empty_and_null_keys(tmp_path: Path) -> None:
    """Keep source row counts and return zero for empty overlap denominators."""
    crsp_path = tmp_path / "crsp.parquet"
    osap_path = tmp_path / "osap.parquet"
    pq.write_table(pa.table({"permno": [], "year": [], "month": []}), crsp_path)
    pq.write_table(pa.table({"permno": [None], "yyyymm": [202601]}), osap_path)

    result = oo.compute_osap_crsp_overlap(osap_path, crsp_path)

    assert result.crsp_rows == 0
    assert result.osap_rows == 1
    assert result.crsp_sec_month_pct == result.osap_sec_month_pct == 0.0
    assert result.osap_post_2024_rows == result.osap_post_2025_rows == result.osap_max_yyyymm == 0
    assert result.osap_predictor_count == 0
