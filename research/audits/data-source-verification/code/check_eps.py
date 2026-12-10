"""Inspect public earnings-estimate files and compare current Yahoo estimates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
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

from download import NEUTRAL_USER_AGENT, download_file, new_download_dir, write_manifest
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
            by_date = group.groupby("date")["avg_estimate_current_qtr"].apply(set)
            if any(left != right for left in by_date for right in by_date):
                changed += 1
    return {
        "symbol_period_pairs": int(groups.ngroups),
        "pairs_with_multiple_dates": eligible,
        "changed_pairs": changed,
    }


def compare_with_yfinance(frame: pd.DataFrame, symbols: Sequence[str]) -> dict[str, Any]:
    """Compare file values with today's Yahoo estimates, without historical claims."""
    import yfinance as yf

    dates = pd.to_datetime(frame["date"], errors="coerce")
    latest = frame.loc[dates == dates.max()]
    observations = []
    failures = []
    for symbol in symbols:
        rows = latest.loc[latest["symbol"] == symbol]
        try:
            estimates = yf.Ticker(symbol).earnings_estimate
            yahoo = float(estimates.loc["0q", "avg"])
            value = float(rows.iloc[0]["avg_estimate_current_qtr"])
            if not pd.notna(value) or not pd.notna(yahoo) or yahoo == 0:
                raise ValueError("missing or zero estimate")
            observations.append(
                {"symbol": symbol, "file": value, "yahoo": yahoo, "ratio": value / yahoo}
            )
        except Exception as exc:
            failures.append({"symbol": symbol, "error": type(exc).__name__})
            break
    ratios = [row["ratio"] for row in observations]
    return {
        "attempted": len(symbols),
        "observations": observations,
        "failures": failures,
        "ratio_min": min(ratios) if ratios else None,
        "ratio_max": max(ratios) if ratios else None,
    }


def run_eps(destination: Path) -> None:
    """Download the listed files and save provenance and measurements."""
    result: dict[str, Any] = {"datasets": {}}
    records = []
    with RunMeta() as meta:
        if disk_usage(DATA_ROOT).free < 10_000_000:
            raise OSError("Insufficient free space for EPS files")
        directory = new_download_dir(DATA_ROOT, "eps-estimates", date(2026, 12, 10))
        for source, repo in REPOS.items():
            url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
            entry: dict[str, Any] = {"tree_url": url}
            result["datasets"][source] = entry
            try:
                request = Request(url, headers={"User-Agent": NEUTRAL_USER_AGENT})
                with urlopen(request, timeout=60) as response:
                    listing = json.load(response)
                    revision = response.headers.get("x-repo-commit")
                entry.update(revision=revision, files=listing)
                if not revision:
                    entry["error"] = "tree response did not supply repository revision"
                    continue
                files = [item for item in listing if item.get("path", "").endswith(".parquet")]
                if len(files) != 1:
                    entry["error"] = f"expected one parquet file, found {len(files)}"
                    continue
                name = files[0]["path"]
                file_url = (
                    f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(name)}"
                )
                record = download_file(file_url, directory / f"{source}.parquet", source_id=source)
                records.append(record)
                entry["download"] = asdict(record)
                if record.complete:
                    path = Path(record.path)
                    frame = pd.read_parquet(path)
                    entry.update(
                        profile=asdict(profile_eps(path)),
                        date_pattern=classify_date_meaning(frame),
                        revisions=revision_counts(frame),
                    )
                    dates = pd.to_datetime(frame["date"], errors="coerce")
                    symbols = sorted(frame.loc[dates == dates.max(), "symbol"].dropna().unique())[
                        :20
                    ]
                    entry["yahoo"] = compare_with_yfinance(frame, symbols)
            except HTTPError as exc:
                entry["error"] = f"HTTP {exc.code}"
            except (URLError, ValueError, KeyError, OSError) as exc:
                entry["error"] = type(exc).__name__
        result["manifest"] = str(write_manifest(directory, records))
    result["provenance"] = meta.as_dict()
    write_json(destination / "_eps_check.json", result, strict=True)
