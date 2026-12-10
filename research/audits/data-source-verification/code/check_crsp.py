"""Audit the held CRSP daily price file and compare its closes with Yahoo."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyarrow.parquet import ParquetFile

from ggTrader.data.bars import connect_readonly, load_bars, tape_sha256_of
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from gap_diagnostics import measure_daily_gap
from runmeta import RunMeta
from table_profile import MIN_DATE, TableProfile, latest_date, profile_parquet

LOG = logging.getLogger(__name__)
CRSP_DIRECTORY = Path("/media/thesix/ggTrader-data/market-data/crsp-kaggle")
CRSP_PATH = CRSP_DIRECTORY / "cleaned/crsp_1968_2024_daily_cleaned.parquet"
SUMS_PATH = CRSP_DIRECTORY / "SHA256SUMS.txt"
EVAL_START = "2000-01-01"
EVAL_END = "2024-12-31"
PRICE_START = "1999-12-01"
SAMPLE_SIZE = 200
SAMPLE_SEED = 42
LARGEST_GAPS = 10
PERMNO_LIMIT = 1 << 31
DAY_MASK = (1 << 32) - 1
EPOCH = date(1970, 1, 1)
DELISTING_COLUMNS = {
    "dlret",
    "dlretx",
    "delistret",
    "delist_return",
    "delist_returns",
    "delisting_return",
    "delisting_returns",
}
LINK_SQL = """
    SELECT link.release_id, link.permno, link.symbol, link.first_yf_date
    FROM ref.splice_links AS link
    WHERE link.release_id = (
        SELECT max(release_id) FROM ref.releases WHERE status = 'published'
    )
    ORDER BY link.permno
"""


def _manifest_sha(path: Path, sums_path: Path) -> str | None:
    """Find the expected fingerprint by path relative to the manifest."""
    target = path.resolve()
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and (sums_path.parent / parts[1].lstrip("*")).resolve() == target:
            return parts[0].lower()
    return None


def _key_counts(parquet: ParquetFile, rows: int) -> tuple[int, int, dict[int, int]]:
    """Count security keys, repeated rows and trading dates with projected batches."""
    keys = np.empty(rows, dtype=np.int64)
    permnos: set[int] = set()
    days: set[int] = set()
    offset = 0
    for batch in parquet.iter_batches(columns=["permno", "date"]):
        day = pc.cast(batch["date"], pa.date32(), safe=False)
        if batch["permno"].null_count or day.null_count:
            raise ValueError("CRSP permno and date must be present to count duplicate keys")
        identifiers = np.asarray(batch["permno"], dtype=np.int64)
        if ((identifiers < 0) | (identifiers >= PERMNO_LIMIT)).any():
            raise ValueError("CRSP permno is outside the 31-bit range used to pack duplicate keys")
        date_numbers = np.asarray(pc.cast(day, pa.int32()), dtype=np.int64)
        # One packed integer per pair bounds memory while catching repeats across row groups.
        keys[offset : offset + len(batch)] = (identifiers << 32) | (date_numbers & DAY_MASK)
        offset += len(batch)
        permnos.update(np.unique(identifiers).tolist())
        days.update(np.unique(date_numbers).tolist())
    keys.sort()
    duplicates = int(np.count_nonzero(keys[1:] == keys[:-1]))
    dates = (EPOCH + timedelta(days=day) for day in days)
    latest = latest_date()
    totals = Counter(day.year for day in dates if MIN_DATE <= day <= latest)
    return len(permnos), duplicates, dict(sorted(totals.items()))


def _field_counts(parquet: ParquetFile) -> tuple[int, int, int, dict[str, int]]:
    """Count negative and missing prices, missing returns and observed share codes."""
    negative_prices = null_prices = null_returns = 0
    share_codes: Counter[str] = Counter()
    for batch in parquet.iter_batches(columns=["prc"]):
        prices = batch["prc"]
        negative_prices += pc.sum(pc.less(prices, 0)).as_py() or 0
        null_prices += prices.null_count
    for batch in parquet.iter_batches(columns=["ret"]):
        null_returns += batch["ret"].null_count
    for batch in parquet.iter_batches(columns=["shrcd"]):
        for item in pc.value_counts(batch["shrcd"]).to_pylist():
            code = item["values"]
            share_codes["null" if code is None else f"{code:g}"] += item["counts"]
    return negative_prices, null_prices, null_returns, dict(sorted(share_codes.items()))


def crsp_integrity(path: Path, sums_path: Path) -> dict[str, Any]:
    """Measure daily file coverage and record whether its stored fingerprint matches."""
    expected = _manifest_sha(path, sums_path)
    actual = sha256_file(path)
    profile: TableProfile = profile_parquet(path, date_column="date")
    with ParquetFile(path) as parquet:
        distinct, duplicates, dates_by_year = _key_counts(parquet, profile.rows)
        negative, missing_prices, missing_returns, share_codes = _field_counts(parquet)
    if dates_by_year:
        dates_by_year = {
            year: dates_by_year.get(year, 0)
            for year in range(min(dates_by_year), max(dates_by_year) + 1)
        }
    return {
        **asdict(profile),
        "path": str(path),
        "bytes": path.stat().st_size,
        "sums_path": str(sums_path),
        "sha256_expected": expected,
        "sha256_actual": actual,
        "sha256_matches": actual == expected,
        "distinct_permnos": distinct,
        "duplicate_keys": duplicates,
        "distinct_dates_by_year": dates_by_year,
        "years_under_240_dates": {year: n for year, n in dates_by_year.items() if n < 240},
        "negative_prices": negative,
        "negative_price_share": negative / profile.rows if profile.rows else None,
        "null_prices": missing_prices,
        "share_code_counts": share_codes,
        "delisting_return_columns": [
            column for column in profile.columns if column.casefold() in DELISTING_COLUMNS
        ],
        "null_returns": missing_returns,
    }


def sample_permnos(permnos: Sequence[int], n: int, seed: int) -> list[int]:
    """Sample distinct CRSP identifiers reproducibly without replacement."""
    return Random(seed).sample(sorted(set(permnos)), n)


def _monthly_return_details(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the last valid close date and price change from the previous month."""
    prices = frame["prc"].abs()
    valid = np.isfinite(prices) & prices.gt(0)
    days = pd.to_datetime(frame.loc[valid, "date"])
    daily = pd.DataFrame({"last_day": days, "price": prices[valid]})
    monthly = daily.set_index("last_day", drop=False).sort_index().resample("ME").last()
    monthly["return"] = monthly["price"].pct_change(fill_method=None)
    return monthly[["last_day", "return"]]


def monthly_returns_from_daily(frame: pd.DataFrame) -> pd.Series:
    """Return consecutive month-end price changes using absolute CRSP quotes."""
    return _monthly_return_details(frame)["return"]


def summarize_differences(diff: pd.Series) -> dict[str, float]:
    """Summarize decimal return differences in percentage points."""
    points = diff.dropna().abs() * 100
    return {
        "n": float(len(points)),
        "median_abs_pts": float(points.median()),
        "p95_abs_pts": float(points.quantile(0.95)),
        "max_abs_pts": float(points.max()),
        "share_within_0_05pts": float(points.le(0.05).mean()),
    }


def _published_links(conn: Any) -> list[tuple[int, int, str, date]]:
    """Read the latest published links behind the combined stock spans."""
    with conn.cursor() as cursor:
        cursor.execute(LINK_SQL)
        return cursor.fetchall()


def _sample_closes(permnos: Sequence[int]) -> pd.DataFrame:
    """Read dates, identifiers, prices and total returns for the sampled window."""
    tape = ds.dataset(CRSP_PATH, format="parquet")
    selection = (
        ds.field("permno").isin(permnos)
        & (ds.field("date") >= pd.Timestamp(PRICE_START))
        & (ds.field("date") <= pd.Timestamp(EVAL_END))
    )
    return tape.to_table(columns=["permno", "date", "prc", "ret"], filter=selection).to_pandas()


def _compound_returns_to_month_ends(frame: pd.DataFrame, month_ends: pd.Series) -> pd.Series:
    """Compound observed daily returns between consecutive closing dates."""
    endpoints = month_ends.dropna()
    daily = frame["ret"]
    factors = daily.where(np.isfinite(daily) & daily.ge(-1)).add(1)
    # The return on a closing date belongs to the interval ending that day.
    groups = factors.groupby(endpoints.searchsorted(pd.to_datetime(frame["date"])))
    compounded = (groups.prod(min_count=1) - 1).where(groups.count().eq(groups.size()))
    return compounded.reindex(range(len(endpoints))).set_axis(endpoints.index)


def _matched_months(crsp_prices: pd.DataFrame, yahoo_prices: pd.Series) -> pd.DataFrame:
    """Match both return measures on the same pair of month-end closing dates."""
    yahoo = yahoo_prices.rename("prc").rename_axis("date").reset_index()
    crsp_months = _monthly_return_details(crsp_prices).add_prefix("crsp_")
    yahoo_months = _monthly_return_details(yahoo).add_prefix("yahoo_")
    paired = crsp_months.rename(columns={"crsp_return": "crsp_price_only"}).join(yahoo_months)
    same_day = paired["crsp_last_day"].eq(paired["yahoo_last_day"])
    paired["previous_day"] = paired["crsp_last_day"].shift()
    paired["crsp_total_return"] = _compound_returns_to_month_ends(
        crsp_prices, paired["crsp_last_day"]
    )
    valid_returns = np.isfinite(paired["crsp_total_return"])
    matched = same_day & same_day.shift(fill_value=False) & valid_returns
    return paired.loc[matched].loc[EVAL_START:EVAL_END]


def compare_with_yahoo(conn: Any, permnos: Sequence[int]) -> dict[str, Any]:
    """Compare sampled stocks and retain daily evidence for the largest gaps."""
    links = _published_links(conn)
    by_permno = {permno: (symbol, first_yf) for _, permno, symbol, first_yf in links}
    missing_links = set(permnos).difference(by_permno)
    if not links or missing_links:
        raise ValueError(f"CRSP sample has no published link for {sorted(missing_links)}")
    symbols = [by_permno[permno][0] for permno in permnos]
    yahoo = load_bars(symbols, start=PRICE_START, end=EVAL_END)
    closes = yahoo.close.tz_localize(None)
    raw = _sample_closes(permnos)
    by_stock = dict(iter(raw.groupby("permno", sort=False)))
    matches = []
    stock_results = []
    for permno in permnos:
        symbol, first_yf = by_permno[permno]
        months = 0
        if permno in by_stock and symbol in closes:
            yahoo_prices = closes[symbol].loc[pd.Timestamp(first_yf) :]
            paired = _matched_months(by_stock[permno], yahoo_prices)
            months = len(paired)
            if months:
                month = paired.index.strftime("%Y-%m")
                matches.append(paired.assign(permno=permno, symbol=symbol, month=month))
        stock_results.append({"permno": permno, "symbol": symbol, "paired_months": months})
    all_pairs = pd.concat(matches, ignore_index=True) if matches else pd.DataFrame()
    empty = pd.Series(dtype="float64")
    yahoo_returns = all_pairs.get("yahoo_return", empty)
    price_only = all_pairs.get("crsp_price_only", empty) - yahoo_returns
    total_return = all_pairs.get("crsp_total_return", empty) - yahoo_returns
    all_pairs = all_pairs.assign(
        price_only_difference=price_only, total_return_difference=total_return
    )
    price_worst = all_pairs.loc[price_only.abs().idxmax()].to_dict() if len(price_only) else None
    top_total = all_pairs.loc[total_return.abs().nlargest(LARGEST_GAPS).index].to_dict("records")

    def daily_gap(gap: dict[str, Any]) -> dict[str, Any]:
        return measure_daily_gap(gap, by_stock[gap["permno"]], closes[gap["symbol"]])

    return {
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "price_read_start": PRICE_START,
        "release_id": links[0][0],
        "eligible_permnos": len(by_permno),
        "sample_size": len(permnos),
        "stocks_with_paired_months": len(matches),
        "yahoo_bars_sha256": tape_sha256_of(yahoo),
        "samples": stock_results,
        "price_only": {
            **summarize_differences(price_only),
            "largest_difference": price_worst,
        },
        "total_return": {
            **summarize_differences(total_return),
            "largest_differences": top_total,
        },
        "gap_diagnostics": {
            "largest_price_only_gap": daily_gap(price_worst) if price_worst is not None else None,
            "total_return_gaps": [daily_gap(gap) for gap in top_total],
        },
    }


def run_crsp(destination: Path) -> None:
    """Run the read-only file and price checks and publish their measurements."""
    with RunMeta() as metadata:
        LOG.info("Checking the retained CRSP file")
        integrity = crsp_integrity(CRSP_PATH, SUMS_PATH)
        LOG.info("Comparing monthly closes for %d sampled stocks", SAMPLE_SIZE)
        with closing(connect_readonly()) as conn:
            conn.set_session(isolation_level="REPEATABLE READ", readonly=True, autocommit=False)
            candidates = [row[1] for row in _published_links(conn)]
            sample = sample_permnos(candidates, SAMPLE_SIZE, SAMPLE_SEED)
            comparison = compare_with_yahoo(conn, sample)

    run_meta = metadata.as_dict()
    measurements = {
        "started_utc": run_meta.pop("started_utc"),
        "elapsed_s": run_meta.pop("elapsed_s"),
        "peak_rss_kib": run_meta.pop("peak_rss_kib"),
        "provenance": run_meta,
    }
    diagnostics = comparison.pop("gap_diagnostics")
    result = {
        **measurements,
        "integrity": integrity,
        "yahoo_comparison": {"seed": SAMPLE_SEED, **comparison},
    }
    gap_result = {
        **measurements,
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "crsp_sha256": integrity["sha256_actual"],
        "yahoo_bars_sha256": comparison["yahoo_bars_sha256"],
        "release_id": comparison["release_id"],
        **diagnostics,
    }
    path = write_json(destination / "_crsp_check.json", result)
    LOG.info("Wrote %s", path)
    path = write_json(destination / "_crsp_gap_diagnostics.json", gap_result)
    LOG.info("Wrote %s", path)
