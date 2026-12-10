"""Measure the held Open Source Asset Pricing predictors and compare matched stock-months."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from psycopg2 import sql
from pyarrow.parquet import ParquetFile

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from runmeta import RunMeta

LOG = logging.getLogger(__name__)
OSAP_PATH = Path("/media/thesix/ggTrader-data/open-source-asset-pricing/Predictors.parquet")
KEYS = ["permno", "yyyymm"]
AS_OF_YYYYMM = 202612
EVAL_START = date(2000, 1, 1)
EVAL_END = date(2023, 12, 31)
MCGILL_LOAD_ID = 2
OSAP_LOAD_ID = 12
LAG_COLUMNS = ["predictor", "documented_lag_months", "source_locator", "lag_class"]
LAG_CLASSES = {"documented", "assumed", "undocumented"}
COVERAGE_COLUMNS = [
    "predictor",
    "first_yyyymm",
    "last_yyyymm",
    "nonnull_rows",
    "nonnull_share",
    "future_nonnull_rows",
]
YEAR_COLUMNS = ["predictor", "year", "total_rows", "nonnull_rows", "nonnull_share"]
FUTURE_COMPARISONS = (
    "same_as_last_historical_month",
    "different_from_last_historical_month",
    "no_value_in_last_historical_month",
)
PAIR_RULE = (
    "Compare BM and BMdec with be_me. Then take the first shared predictor alphabetically "
    "after lowercasing and removing underscores from each name. Decide from schemas alone."
)


@dataclass(frozen=True)
class PredictorScan:
    """Coverage counts and a check for repetition in the future-labeled values."""

    coverage: pd.DataFrame
    annual: pd.DataFrame
    future_values: dict[str, int]


def _predictors(parquet: ParquetFile) -> list[str]:
    return [name for name in parquet.schema_arrow.names if name not in KEYS]


def predictor_names(path: Path) -> list[str]:
    """Read the schema and return all columns other than the stock and month keys."""
    with ParquetFile(path) as parquet:
        return _predictors(parquet)


def _key_months(keys: pd.DataFrame) -> pd.Series:
    # A month label and a positive stock identifier are needed to locate a value in time.
    month = keys["yyyymm"]
    valid = keys["permno"].gt(0) & month.between(100001, 999912) & month.mod(100).between(1, 12)
    return month.loc[valid].astype("int32")


def _month_span(months: pd.Series) -> tuple[int | None, int | None]:
    if months.empty:
        return None, None
    return int(months.min()), int(months.max())


def _future_values(
    tail: pd.DataFrame, predictor: str, anchor: int | None, as_of: int
) -> dict[str, int]:
    reference = tail.loc[tail["yyyymm"].eq(anchor), ["permno", predictor]]
    future = tail.loc[tail["yyyymm"].gt(as_of) & tail[predictor].notna()]
    matched = future.merge(reference, on="permno", suffixes=("", "_anchor"), validate="m:1")
    old = matched[f"{predictor}_anchor"]
    return dict(
        zip(
            FUTURE_COMPARISONS,
            (
                int(matched[predictor].eq(old).sum()),
                int((matched[predictor].ne(old) & old.notna()).sum()),
                len(future) - int(old.count()),
            ),
            strict=True,
        )
    )


def scan_predictors(
    path: Path, as_of_yyyymm: int, predictors: Sequence[str] | None = None
) -> PredictorScan:
    """Measure before the cutoff and compare future values with the last historical month."""
    coverage, annual = [], []
    future_values = dict.fromkeys(FUTURE_COMPARISONS, 0)
    with ParquetFile(path) as parquet:
        months = _key_months(parquet.read(columns=KEYS).to_pandas())
        historical = months.loc[months.le(as_of_yyyymm)]
        _, anchor = _month_span(historical)
        future_index = months.index[months.gt(as_of_yyyymm)]
        tail_index = months.index[months.ge(anchor)] if anchor is not None else future_index
        years = historical // 100
        totals = years.value_counts(sort=False).sort_index()
        for name in _predictors(parquet) if predictors is None else predictors:
            # Read only the keys and one predictor so memory does not scale with column count.
            frame = parquet.read(columns=[*KEYS, name]).to_pandas()
            available = frame.loc[historical.index, name].notna()
            populated = historical.loc[available]
            first, last = _month_span(populated)
            future_count = int(frame.loc[future_index, name].count())
            coverage.append((name, first, last, len(populated), available.mean(), future_count))
            counts = years.loc[available].value_counts(sort=False)
            for year, total in totals.items():
                count = counts.get(year, 0)
                annual.append((name, year, total, count, count / total))
            if future_count:
                counts = _future_values(frame.loc[tail_index], name, anchor, as_of_yyyymm)
                for key, count in counts.items():
                    future_values[key] += count

    by_predictor = pd.DataFrame(coverage, columns=COVERAGE_COLUMNS).astype(
        {"first_yyyymm": "Int64", "last_yyyymm": "Int64"}
    )
    return PredictorScan(by_predictor, pd.DataFrame(annual, columns=YEAR_COLUMNS), future_values)


def predictor_coverage(path: Path, as_of_yyyymm: int) -> pd.DataFrame:
    """Report populated months and coverage with future-labeled rows counted separately."""
    return scan_predictors(path, as_of_yyyymm).coverage


def coverage_by_year(
    path: Path, predictors: Sequence[str], *, as_of_yyyymm: int = AS_OF_YYYYMM
) -> pd.DataFrame:
    """Report each predictor's share of valid stock-months populated in each year."""
    return scan_predictors(path, as_of_yyyymm, predictors).annual


def future_rows_summary(path: Path, as_of_yyyymm: int) -> dict[str, Any]:
    """Count valid stock-month rows by cutoff and list dates beyond it."""
    with ParquetFile(path) as parquet:
        keys = parquet.read(columns=KEYS).to_pandas()
    months = _key_months(keys)
    future = months.loc[months.gt(as_of_yyyymm)]
    first, last = _month_span(months)
    first_future, last_future = _month_span(future)
    _, last_historical = _month_span(months.loc[months.le(as_of_yyyymm)])
    return {
        "file_rows": len(keys),
        "invalid_key_rows": len(keys) - len(months),
        "historical_rows": len(months) - len(future),
        "future_rows": len(future),
        "first_yyyymm": first,
        "last_yyyymm": last,
        "last_historical_yyyymm": last_historical,
        "first_future_yyyymm": first_future,
        "last_future_yyyymm": last_future,
        "future_rows_by_month": {
            int(month): int(count) for month, count in future.value_counts().sort_index().items()
        },
    }


def load_lag_table(path: Path) -> pd.DataFrame:
    """Read the predictor timing table with blank lags preserved as missing values."""
    table = pd.read_csv(
        path,
        usecols=LAG_COLUMNS,
        dtype={"documented_lag_months": "Int64"},
        keep_default_na=False,
        na_values={"documented_lag_months": [""]},
    )
    _validate_lag_classes(table)
    return table


def _validate_lag_classes(table: pd.DataFrame) -> None:
    classes = table["lag_class"]
    invalid = ~classes.isin(LAG_CLASSES)
    if invalid.any():
        names = table.loc[invalid, "predictor"].tolist()
        raise ValueError(f"Invalid lag_class for {names}. Expected one of {sorted(LAG_CLASSES)}")
    assumed = classes.eq("assumed")
    locators = table.loc[assumed, "source_locator"].astype("string")
    if not locators.str.contains(r"\b(?:assumed|assumption)\b", case=False, na=False).all():
        raise ValueError("Each assumed lag must identify the assumption in source_locator")


def validate_lag_coverage(table: pd.DataFrame, predictors: Sequence[str]) -> None:
    """Require every predictor exactly once with a valid lag class and source."""
    _validate_lag_classes(table)
    recorded = table["predictor"]
    missing = set(predictors) - set(recorded)
    extra = set(recorded) - set(predictors)
    duplicates = recorded.loc[recorded.duplicated()].tolist()
    if missing or extra or duplicates:
        raise ValueError(
            f"Lag table missing {sorted(missing)}, extra {sorted(extra)}, duplicates {duplicates}"
        )
    lag = table["documented_lag_months"]
    has_lag = lag.notna()
    locators = table.loc[has_lag, "source_locator"].astype("string").fillna("")
    if (
        not has_lag.eq(table["lag_class"].ne("undocumented")).all()
        or lag.lt(0).any()
        or locators.str.strip().eq("").any()
    ):
        raise ValueError(
            "Each documented or assumed lag needs a nonnegative month count and source"
        )


def earliest_usable_yyyymm(yyyymm: int, lag_months: int) -> int:
    """Add a documented lag to an input month before it has been lagged."""
    year, month = divmod(yyyymm, 100)
    if year < 1 or not 1 <= month <= 12 or lag_months < 0:
        raise ValueError("Expected a valid year and month and a nonnegative lag")
    offset, month_index = divmod(month - 1 + lag_months, 12)
    return (year + offset) * 100 + month_index + 1


def choose_comparison_pairs(
    predictors: Sequence[str], mcgill_columns: Sequence[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Choose book-to-market and the first normalized name match before reading values."""
    mcgill_names = {name.replace("_", "").lower(): name for name in mcgill_columns}
    overlap = {
        name: mcgill_names[name.replace("_", "").lower()]
        for name in sorted(predictors, key=lambda name: name.replace("_", "").lower())
        if name.replace("_", "").lower() in mcgill_names
    }
    pairs = {"BM": "be_me", "BMdec": "be_me"}
    if not pairs.keys() <= set(predictors) or "be_me" not in mcgill_columns:
        raise ValueError("Expected BM and BMdec in OSAP and be_me in McGill")
    for name, mcgill_name in overlap.items():
        if name not in pairs:
            pairs[name] = mcgill_name
            return pairs, overlap
    raise ValueError("No additional shared predictor name in OSAP and McGill")


def compare_with_mcgill(
    osap: pd.DataFrame, mcgill: pd.DataFrame, pairs: Mapping[str, str]
) -> pd.DataFrame:
    """Report Pearson correlations on paired finite observations at the same keys."""
    results = []
    for left, right in pairs.items():
        paired = (
            osap[[*KEYS, left]]
            .rename(columns={left: "osap"})
            .merge(
                mcgill[[*KEYS, right]].rename(columns={right: "mcgill"}),
                on=KEYS,
                validate="1:1",
            )[["osap", "mcgill"]]
        )
        finite = paired.loc[np.isfinite(paired).all(axis=1)]
        correlation = finite["osap"].corr(finite["mcgill"]) if len(finite) >= 2 else np.nan
        results.append((left, right, len(finite), correlation))
    return pd.DataFrame(
        results, columns=["osap_predictor", "mcgill_predictor", "shared_rows", "correlation"]
    )


def _read_comparisons(path: Path, names: list[str], file_rows: int) -> dict[str, Any]:
    with closing(connect_readonly()) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM kaggle_chars.oap_predictors WHERE load_id = %s LIMIT 0", (OSAP_LOAD_ID,)
        )
        db_columns = {column.name for column in cur.description}
        db_predictors = db_columns - {*KEYS, "month_end", "load_id"}
        cur.execute(
            "SELECT count(*) FROM kaggle_chars.oap_predictors WHERE load_id = %s", (OSAP_LOAD_ID,)
        )
        db_rows = cur.fetchone()[0]

        cur.execute("SELECT * FROM kaggle_chars.mcgill_of(%s) LIMIT 0", (MCGILL_LOAD_ID,))
        pairs, overlap = choose_comparison_pairs(names, [column.name for column in cur.description])
        fields = sql.SQL(", ").join(sql.Identifier(name) for name in sorted(set(pairs.values())))
        cur.execute(
            sql.SQL(
                "SELECT permno, extract(year FROM date)::int * 100 + extract(month FROM date)::int"
                " AS yyyymm, {} FROM kaggle_chars.mcgill_of(%s) WHERE date BETWEEN %s AND %s"
            ).format(fields),
            (MCGILL_LOAD_ID, EVAL_START, EVAL_END),
        )
        mcgill = pd.DataFrame.from_records(
            cur.fetchall(), columns=[c.name for c in cur.description]
        )

    start = EVAL_START.year * 100 + EVAL_START.month
    end = EVAL_END.year * 100 + EVAL_END.month
    with ParquetFile(path) as parquet:
        parts = []
        for name in pairs:
            frame = parquet.read(columns=[*KEYS, name]).to_pandas()
            months = _key_months(frame)
            parts.append(frame.loc[months.index[months.between(start, end)]].set_index(KEYS))
        osap = pd.concat(parts, axis=1).reset_index()
    comparison = compare_with_mcgill(osap, mcgill, pairs)
    all_matching_keys = len(osap[KEYS].merge(mcgill[KEYS], on=KEYS, validate="1:1"))
    names_match = {name.lower() for name in names} == db_predictors
    return {
        "loaded_copy": {
            "table": "kaggle_chars.oap_predictors",
            "load_id": OSAP_LOAD_ID,
            "rows": db_rows,
            "predictor_columns": len(db_predictors),
            "row_count_matches": db_rows == file_rows,
            "predictor_count_matches": len(db_predictors) == len(names),
            "predictor_names_match_ignoring_case": names_match,
        },
        "mcgill_comparison": {
            "load_id": MCGILL_LOAD_ID,
            "eval_start": EVAL_START.isoformat(),
            "eval_end": EVAL_END.isoformat(),
            "selection_rule": PAIR_RULE,
            "name_overlap": overlap,
            "size_pair_available": False,
            "pairs": pairs,
            "osap_rows": len(osap),
            "mcgill_rows": len(mcgill),
            "all_matching_keys": all_matching_keys,
            "results": json.loads(comparison.to_json(orient="records", double_precision=15)),
        },
    }


def _held_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.with_name("MANIFEST.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest["files"] if item["name"] == path.name)
    actual = sha256_file(path)
    sha_matches = actual == entry["sha256"]
    if not sha_matches:
        LOG.warning("Held OSAP fingerprint differs from its manifest")
    revision = re.search(r"/resolve/([0-9a-f]{40})/", urlsplit(entry["url"]).path)
    return {
        "path": str(path),
        "manifest_revision": revision.group(1) if revision else None,
        "sha256_expected": entry["sha256"],
        "sha256_actual": actual,
        "sha256_matches": sha_matches,
    }


def summarize_lags(table: pd.DataFrame, coverage: pd.DataFrame) -> dict[str, Any]:
    """Report documented input waits without adding them to already-lagged row labels."""
    availability = table.merge(coverage, on="predictor", validate="1:1")
    classes = {}
    for name, group in availability.groupby("lag_class"):
        labels = group.dropna(subset=["first_yyyymm"]).set_index("predictor")["first_yyyymm"]
        first_by_predictor = {predictor: int(month) for predictor, month in labels.items()}
        classes[name] = {
            "predictors": len(group),
            "documented_lags_months": sorted(
                map(int, group["documented_lag_months"].dropna().unique())
            ),
            "first_labeled_yyyymm": min(first_by_predictor.values(), default=None),
            "first_label_by_predictor": first_by_predictor,
            "earliest_verified_usable_yyyymm": None,
        }
    return {
        "undocumented_predictors": int(table["documented_lag_months"].isna().sum()),
        "classes": classes,
        "availability_basis": "The held file has month labels but no underlying publication dates.",
    }


def run_osap(destination: Path) -> None:
    """Run the held-file audit, then write the coverage and provenance artifacts."""
    with RunMeta() as metadata:
        held = _held_manifest(OSAP_PATH)
        rows = future_rows_summary(OSAP_PATH, AS_OF_YYYYMM)
        names = predictor_names(OSAP_PATH)
        lag_path = destination / "osap_lag_table.csv"
        lags = load_lag_table(lag_path)
        validate_lag_coverage(lags, names)
        LOG.info("Checking %d OSAP predictors one column at a time", len(names))
        scan = scan_predictors(OSAP_PATH, AS_OF_YYYYMM)
        LOG.info("Comparing OSAP with McGill")
        comparisons = _read_comparisons(OSAP_PATH, names, rows["file_rows"])
        totals = scan.coverage["future_nonnull_rows"]
        future = {
            **scan.future_values,
            "nonnull_values": int(totals.sum()),
            "predictors_with_nonnull_values": int(totals.gt(0).sum()),
        }
        lag_summary = summarize_lags(lags, scan.coverage)
    # These generated CSVs would otherwise change the Git state recorded by RunMeta.
    run_meta = metadata.as_dict()
    scan.coverage.to_csv(destination / "osap_coverage_by_predictor.csv", index=False)
    scan.annual.to_csv(destination / "osap_coverage_by_year.csv", index=False)
    result = {
        "started_utc": run_meta.pop("started_utc"),
        "elapsed_s": run_meta.pop("elapsed_s"),
        "peak_rss_kib": run_meta.pop("peak_rss_kib"),
        "provenance": run_meta,
        "as_of_yyyymm": AS_OF_YYYYMM,
        "held_file": held,
        "predictor_columns": len(names),
        "populated_predictors": int(scan.coverage["nonnull_rows"].gt(0).sum()),
        "key_rows": rows,
        "future_predictor_values": future,
        "lag_table_sha256": sha256_file(lag_path),
        "lag_summary": lag_summary,
        **comparisons,
    }
    LOG.info("Wrote %s", write_json(destination / "_osap_check.json", result, strict=True))
