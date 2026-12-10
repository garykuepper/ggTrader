"""Measure security and security-month overlap in local OSAP and CRSP Parquet files."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CRSP_KEY_COLUMNS = ("permno", "year", "month")
OSAP_KEY_COLUMNS = ("permno", "yyyymm")
END_2024 = 202412
END_2025 = 202512
KEY_BATCH_SIZE = 65_536
SAMPLE_COLUMN_LIMIT = 12


@dataclass
class OverlapSummary:
    """Record source row counts, valid key overlap, and OSAP schema and tail counts."""

    crsp_rows: int
    osap_rows: int
    crsp_permnos: int
    osap_permnos: int
    matched_permnos: int
    crsp_sec_months: int
    osap_sec_months: int
    matched_sec_months: int
    crsp_sec_month_pct: float
    osap_sec_month_pct: float
    osap_post_2024_rows: int
    osap_post_2025_rows: int
    osap_max_yyyymm: int
    osap_predictor_count: int
    sample_columns: list[str]


def _integer_rows(table: pa.Table) -> Iterator[tuple[int, ...]]:
    """Yield complete keys as integers, rejecting lossy or invalid casts."""
    schema = pa.schema((name, pa.int64()) for name in table.column_names)
    valid_keys = table.drop_null().cast(schema, safe=True)
    for batch in valid_keys.to_batches(max_chunksize=KEY_BATCH_SIZE):
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def _read_crsp_pairs(crsp_path: Path) -> tuple[int, set[tuple[int, int]]]:
    """Collapse daily keys in Arrow before converting CRSP rows to Python."""
    key_columns = list(CRSP_KEY_COLUMNS)
    table = pq.read_table(crsp_path, columns=key_columns)
    row_count = table.num_rows
    distinct = table.group_by(key_columns, use_threads=False).aggregate([])
    del table

    pairs = {
        (permno, year * 100 + month)
        for permno, year, month in _integer_rows(distinct)
        if permno > 0 and 1000 <= year <= 9999 and 1 <= month <= 12
    }
    return row_count, pairs


def compute_osap_crsp_overlap(osap_path: Path, crsp_path: Path) -> OverlapSummary:
    """Compare valid PERMNO and calendar-month keys across the held files.

    Args:
        osap_path: Path to OSAP predictors with PERMNO and YYYYMM columns.
        crsp_path: Path to daily CRSP data with PERMNO, year, and month columns.

    Returns:
        The overlap as a percentage of each source's distinct security-months,
        with raw source row counts and tail counts over valid OSAP rows.
    """
    crsp_rows, crsp_pairs = _read_crsp_pairs(crsp_path)
    osap_table = pq.read_table(osap_path, columns=list(OSAP_KEY_COLUMNS))
    column_names = pq.read_schema(osap_path).names

    osap_pairs: set[tuple[int, int]] = set()
    post_2024 = post_2025 = max_yyyymm = 0
    for permno, yyyymm in _integer_rows(osap_table):
        year, month = divmod(yyyymm, 100)
        if permno <= 0 or not (1000 <= year <= 9999 and 1 <= month <= 12):
            continue
        osap_pairs.add((permno, yyyymm))
        post_2024 += yyyymm > END_2024
        post_2025 += yyyymm > END_2025
        max_yyyymm = max(max_yyyymm, yyyymm)

    crsp_permnos = {permno for permno, _ in crsp_pairs}
    osap_permnos = {permno for permno, _ in osap_pairs}
    matched_pairs = sum(pair in osap_pairs for pair in crsp_pairs)
    return OverlapSummary(
        crsp_rows=crsp_rows,
        osap_rows=osap_table.num_rows,
        crsp_permnos=len(crsp_permnos),
        osap_permnos=len(osap_permnos),
        matched_permnos=len(crsp_permnos & osap_permnos),
        crsp_sec_months=len(crsp_pairs),
        osap_sec_months=len(osap_pairs),
        matched_sec_months=matched_pairs,
        crsp_sec_month_pct=100.0 * matched_pairs / len(crsp_pairs) if crsp_pairs else 0.0,
        osap_sec_month_pct=100.0 * matched_pairs / len(osap_pairs) if osap_pairs else 0.0,
        osap_post_2024_rows=post_2024,
        osap_post_2025_rows=post_2025,
        osap_max_yyyymm=max_yyyymm,
        osap_predictor_count=sum(name not in OSAP_KEY_COLUMNS for name in column_names),
        sample_columns=column_names[:SAMPLE_COLUMN_LIMIT],
    )
