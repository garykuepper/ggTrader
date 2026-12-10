"""Inspect public earnings-estimate files and compare current Yahoo estimates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from shutil import disk_usage
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from download import (
    NEUTRAL_USER_AGENT,
    DownloadRecord,
    download_file,
    new_download_dir,
    write_manifest,
)
from runmeta import RunMeta
from table_profile import profile_parquet

DATA_ROOT = Path("/media/thesix/ggTrader-data")
REPOS = {
    "jwigginton-sp500-eps": "jwigginton/earnings-estimate-sp500",
    "chuyin-eps": "chuyin0321/earnings-estimate-stocks",
}


@dataclass(frozen=True)
class EpsProfile:
    """Summarize a file's symbol and date coverage."""

    rows: int
    symbols: int
    date_min: str | None
    date_max: str | None
    duplicate_symbol_dates: int
    median_gap_days: float | None


def _gaps(frame: pd.DataFrame) -> pd.Series:
    values = frame[["symbol", "date"]].dropna().copy()
    values["date"] = pd.to_datetime(values["date"], errors="coerce")
    values = values.dropna().drop_duplicates().sort_values(["symbol", "date"])
    return values.groupby("symbol")["date"].diff().dt.days.dropna()


def profile_eps(path: Path) -> EpsProfile:
    """Measure dates, symbols, duplicates and gaps from a Parquet file."""
    profile = profile_parquet(path, date_column="date", key_columns=("symbol", "date"))
    frame = pd.read_parquet(path, columns=["symbol", "date"])
    gaps = _gaps(frame)
    return EpsProfile(
        profile.rows,
        int(frame["symbol"].nunique()),
        profile.date_min,
        profile.date_max,
        profile.duplicate_keys or 0,
        float(gaps.median()) if not gaps.empty else None,
    )


def classify_date_meaning(frame: pd.DataFrame) -> str:
    """Classify observed date patterns; this cannot prove a date's meaning."""
    clean = frame[["symbol", "date"]].dropna().drop_duplicates()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean = clean.dropna()
    if clean["date"].nunique() == 1:
        return "single_snapshot"
    counts = clean.groupby("symbol")["date"].nunique()
    gaps = _gaps(clean)
    if not counts.empty and counts.min() >= 20 and not gaps.empty and gaps.median() <= 31:
        return "snapshot_series"
    return "event_dates"


def revision_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Count symbol-quarter groups with changed estimates on different dates."""
    values = frame[["symbol", "current_qtr", "date", "avg_estimate_current_qtr"]].dropna()
    groups = values.groupby(["symbol", "current_qtr"])
    changed = 0
    eligible = 0
    for _, group in groups:
        if group["date"].nunique() > 1:
            eligible += 1
            if group["avg_estimate_current_qtr"].nunique() > 1:
                changed += 1
    return {
        "symbol_period_pairs": int(groups.ngroups),
        "pairs_with_multiple_dates": eligible,
        "changed_pairs": changed,
    }


def compare_with_yfinance(frame: pd.DataFrame, symbols: Sequence[str]) -> dict[str, Any]:
    """Compare file values with today's Yahoo estimates, without historical claims."""
    import math

    import yfinance as yf

    dates = pd.to_datetime(frame["date"], errors="coerce")
    latest = frame.loc[dates == dates.max()]
    observations: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    rate_limited = False
    for symbol in symbols:
        rows = latest.loc[latest["symbol"] == symbol]
        try:
            estimates = yf.Ticker(symbol).earnings_estimate
            yahoo = float(estimates.loc["0q", "avg"])
            value = float(rows.iloc[0]["avg_estimate_current_qtr"])
            if not math.isfinite(value) or not math.isfinite(yahoo):
                raise ValueError("non-finite estimate")
            ratio = value / yahoo if yahoo else None
            included = yahoo >= 0.01 and value >= 0
            observations.append(
                {
                    "symbol": symbol,
                    "file": value,
                    "yahoo": yahoo,
                    "ratio": ratio,
                    "included_in_spread": included,
                }
            )
        except Exception as exc:
            failures.append({"symbol": symbol, "error": type(exc).__name__})
            message = str(exc).lower()
            rate_limited = (
                getattr(exc, "code", None) == 429
                or getattr(getattr(exc, "response", None), "status_code", None) == 429
                or "ratelimit" in type(exc).__name__.lower()
                or "rate limit" in message
                or "too many requests" in message
            )
            if rate_limited:
                break
    ratios = [row["ratio"] for row in observations if row["included_in_spread"]]
    return {
        "attempted": len(observations) + len(failures),
        "selected": len(symbols),
        "observations": observations,
        "failures": failures,
        "rate_limited": rate_limited,
        "excluded_from_spread": len(observations) - len(ratios),
        "ratio_min": min(ratios) if ratios else None,
        "ratio_max": max(ratios) if ratios else None,
    }


def run_eps(
    destination: Path,
    *,
    audit_date: date | None = None,
    slug: str = "eps-estimates-retry2",
    sample_size: int = 20,
) -> None:
    """List repositories, save downloads and record provenance and measurements."""
    result: dict[str, Any] = {
        "datasets": {},
        "first_attempt": "_eps_first_attempt.json",
        "previous_retry": "_eps_check_retry1.json",
        "sample_size": sample_size,
    }
    records: list[DownloadRecord] = []
    directory: Path | None = None
    yahoo_rate_limited = False
    with RunMeta() as meta:
        if disk_usage(DATA_ROOT).free < 10_000_000:
            raise OSError("Insufficient free space for EPS files")
        for source, repo in REPOS.items():
            tree_url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
            metadata_url = f"https://huggingface.co/api/datasets/{repo}"
            entry: dict[str, Any] = {"tree_url": tree_url, "metadata_url": metadata_url}
            result["datasets"][source] = entry
            for field, url in (("files", tree_url), ("metadata", metadata_url)):
                try:
                    request = Request(url, headers={"User-Agent": NEUTRAL_USER_AGENT})
                    with urlopen(request, timeout=60) as response:
                        value = json.load(response)
                    if field == "metadata":
                        if not value.get("sha"):
                            raise ValueError("missing repository revision")
                        entry[field] = {"sha": value["sha"]}
                    else:
                        entry[field] = value
                except (HTTPError, URLError, ValueError, KeyError, OSError) as exc:
                    entry[field + "_error"] = (
                        f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                    )
                    break
            if "files" not in entry or "metadata" not in entry:
                continue
            files = [item for item in entry["files"] if item.get("path", "").endswith(".parquet")]
            if len(files) != 1:
                entry["error"] = f"expected one parquet file, found {len(files)}"
                continue
            revision = entry["metadata"]["sha"]
            entry["revision"] = revision
            if directory is None:
                directory = new_download_dir(
                    DATA_ROOT, slug, audit_date or datetime.now(UTC).date()
                )
            name = files[0]["path"]
            file_url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(name)}"
            record = download_file(file_url, directory / f"{source}.parquet", source_id=source)
            records.append(record)
            entry["download"] = asdict(record)
            if not record.complete:
                continue
            path = Path(record.path)
            frame = pd.read_parquet(path)
            dates = pd.to_datetime(frame["date"], errors="coerce")
            by_symbol = frame.groupby("symbol").agg(
                date_count=("date", "nunique"), quarter_count=("current_qtr", "nunique")
            )
            entry.update(
                profile=asdict(profile_eps(path)),
                date_pattern=classify_date_meaning(frame),
                revisions=revision_counts(frame),
                date_counts={str(k.date()): int(v) for k, v in dates.value_counts().items()},
                symbols_by_date_count={
                    str(k): int(v) for k, v in by_symbol["date_count"].value_counts().items()
                },
                symbols_with_quarter_roll=int(
                    ((by_symbol["date_count"] > 1) & (by_symbol["quarter_count"] > 1)).sum()
                ),
            )
            symbols = sorted(frame.loc[dates == dates.max(), "symbol"].dropna().unique())[
                :sample_size
            ]
            if yahoo_rate_limited:
                entry["yahoo"] = {"skipped": "previous Yahoo call was rate limited"}
            else:
                entry["yahoo"] = compare_with_yfinance(frame, symbols)
                yahoo_rate_limited = bool(entry["yahoo"]["rate_limited"])
        result["manifest"] = str(write_manifest(directory, records)) if directory else None
    result["provenance"] = meta.as_dict()
    write_json(destination / "_eps_check.json", result, strict=True)
