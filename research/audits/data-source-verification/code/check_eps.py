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
        "attempted": len(observations) + len(failures),
        "selected": len(symbols),
        "observations": observations,
        "failures": failures,
        "ratio_min": min(ratios) if ratios else None,
        "ratio_max": max(ratios) if ratios else None,
    }


def run_eps(destination: Path) -> None:
    """List repositories, save downloads and record provenance and measurements."""
    result: dict[str, Any] = {"datasets": {}, "first_attempt": "_eps_first_attempt.json"}
    records: list[DownloadRecord] = []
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
                    entry[field] = value if field == "files" else {"sha": value.get("sha")}
                    if field == "metadata" and not value.get("sha"):
                        raise ValueError("missing repository revision")
                except (HTTPError, URLError, ValueError, KeyError, OSError) as exc:
                    error = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                    entry[field + "_error"] = error
                    if field == "metadata":
                        records.append(
                            DownloadRecord(
                                source_id=source + "-revision",
                                url=url,
                                path="",
                                sha256="",
                                bytes=0,
                                expected_bytes=None,
                                http_status=exc.code if isinstance(exc, HTTPError) else None,
                                content_type="",
                                complete=False,
                                error=error,
                            )
                        )
        directory = new_download_dir(DATA_ROOT, "eps-estimates-retry1", date(2026, 12, 10))
        yahoo_failed = False
        for source, repo in REPOS.items():
            entry = result["datasets"][source]
            files = [
                item for item in entry.get("files", []) if item.get("path", "").endswith(".parquet")
            ]
            if len(files) != 1:
                entry["error"] = f"expected one parquet file, found {len(files)}"
                continue
            revision = entry.get("metadata", {}).get("sha")
            entry["revision"] = revision
            name = files[0]["path"]
            file_url = (
                f"https://huggingface.co/datasets/{repo}/resolve/{revision or 'main'}/{quote(name)}"
            )
            record = download_file(file_url, directory / f"{source}.parquet", source_id=source)
            records.append(record)
            entry["download"] = asdict(record)
            if not record.complete:
                continue
            path = Path(record.path)
            frame = pd.read_parquet(path)
            entry.update(
                profile=asdict(profile_eps(path)),
                date_pattern=classify_date_meaning(frame),
                revisions=revision_counts(frame),
            )
            dates = pd.to_datetime(frame["date"], errors="coerce")
            symbols = sorted(frame.loc[dates == dates.max(), "symbol"].dropna().unique())[:20]
            if yahoo_failed:
                entry["yahoo"] = {"skipped": "previous Yahoo call failed"}
            else:
                entry["yahoo"] = compare_with_yfinance(frame, symbols)
                yahoo_failed = bool(entry["yahoo"]["failures"])
        result["manifest"] = str(write_manifest(directory, records))
    result["provenance"] = meta.as_dict()
    write_json(destination / "_eps_check.json", result, strict=True)
