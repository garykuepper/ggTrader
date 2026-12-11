"""Cross-check the retained factor file and selected historical stock archives."""

from __future__ import annotations

import csv
import io
import json
import logging
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from crosscheck import DEAD_STOCK_PROBES, DeadStockProbe, compare_series, probe_presence
from download import download_file, new_download_dir, write_manifest
from runmeta import RunMeta

LOG = logging.getLogger(__name__)
DATA = Path("/media/thesix/ggTrader-data")
FACTOR_FILE = "F-F_Research_Data_Factors_CSV.zip"
FACTOR_URL = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{FACTOR_FILE}"
FACTORS = ("Mkt-RF", "SMB", "HML", "RF")


def french_monthly(path: Path) -> pd.DataFrame:
    """Read the monthly U.S. three-factor table, in percentage points."""
    values = {}
    header_seen = False
    with ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(member) as source:
            for row in csv.reader(io.TextIOWrapper(source, encoding="utf-8-sig")):
                if tuple(value.strip() for value in row) == ("", *FACTORS):
                    header_seen = True
                    continue
                if not header_seen:
                    continue
                label = row[0].strip() if row else ""
                if len(label) != 6 or not label.isdecimal():
                    if values:
                        break
                    continue
                month = f"{label[:4]}-{label[4:]}"
                if month in values or len(row) != len(FACTORS) + 1:
                    raise ValueError(f"Invalid monthly factor row: {month}")
                values[month] = [float(value) for value in row[1:]]
    if not values:
        raise ValueError("Monthly factor table is missing")
    return pd.DataFrame.from_dict(values, orient="index", columns=FACTORS).replace(
        [-99.99, -999.0], float("nan")
    )


def _compare_factors(held: Path, fresh: Path) -> dict[str, object]:
    ours = french_monthly(held)
    other = french_monthly(fresh)
    return {
        "comparison": "retained copy against current publisher copy of the same series",
        "held_sha256": sha256_file(held),
        "fresh_sha256": sha256_file(fresh),
        "tolerance_percentage_points": 0,
        "factor_results": {
            factor: compare_series(ours[factor], other[factor], tolerance=0) for factor in FACTORS
        },
        "held_months": len(ours),
        "publisher_months": len(other),
    }


def _stock_dates(path: Path, ticker_column: str, date_column: str) -> dict[str, tuple[str, str]]:
    """Read the last observed date for each probe ticker in the retained file."""
    wanted = {ticker for probe in DEAD_STOCK_PROBES for ticker in probe.tickers}
    latest: dict[str, str] = {}
    for frame in pd.read_csv(
        path, usecols=[ticker_column, date_column], dtype=str, chunksize=250_000
    ):
        candidates = frame.loc[frame[ticker_column].isin(wanted)].dropna()
        for ticker, label in candidates.groupby(ticker_column)[date_column].max().items():
            latest[ticker] = max(latest.get(ticker, ""), label)
    return {ticker: ("", label) for ticker, label in latest.items()}


def _probe_status(symbols: dict[str, tuple[str, str]], probe: DeadStockProbe) -> str:
    if probe_presence(symbols, probe):
        return "identifier and exit year agree"
    if any(symbol in symbols for symbol in probe.tickers):
        return "ticker only; identity or exit coverage unverified"
    return "no observed probe ticker"


def _stock_probes(locations: dict[str, str]) -> dict[str, object]:
    summary = DATA / "market-data/stooq/2026-11-22/us_file_summary.json"
    stooq = {}
    for item in json.loads(summary.read_text(encoding="utf-8")):
        if item.get("ticker") and item.get("last"):
            ticker = item["ticker"]
            observed = datetime.strptime(item["last"], "%Y%m%d").date().isoformat()
            stooq[ticker] = ("", max(observed, stooq.get(ticker, ("", ""))[1]))
    finz_paths = locations["finzdata"].split("; ")
    series = {
        "finzdata-prices": _stock_dates(Path(finz_paths[0]), "symbol", "date"),
        "finzdata-company-list": _stock_dates(Path(finz_paths[1]), "ticker", "last_trading_date"),
        "quandl-wiki": _stock_dates(Path(locations["quandl-wiki"]), "ticker", "date"),
        "stooq-us-file-index": stooq,
    }
    wanted = {ticker for probe in DEAD_STOCK_PROBES for ticker in probe.tickers}
    return {
        name: {
            "probe_status": {
                probe.name: _probe_status(symbols, probe) for probe in DEAD_STOCK_PROBES
            },
            "observed_probe_tickers": {
                ticker: label for ticker, (_, label) in sorted(symbols.items()) if ticker in wanted
            },
        }
        for name, symbols in series.items()
    }


def run_held_crosschecks(destination: Path, download_root: Path = DATA) -> None:
    """Compare the retained files and record evidence without updating them."""
    with (destination / "inventory.csv").open(encoding="utf-8", newline="") as inventory:
        locations = {row["source_id"]: row["location"] for row in csv.DictReader(inventory)}
    today = datetime.now(UTC).date()
    stamp = datetime.now(UTC).strftime("%H%M%S")
    free_bytes = shutil.disk_usage(download_root).free
    out = new_download_dir(download_root, f"data-source-crosscheck-{stamp}", today)
    with RunMeta() as metadata:
        fresh = out / FACTOR_FILE
        LOG.info("Downloading the current Fama–French monthly factors")
        downloaded = download_file(FACTOR_URL, fresh, source_id="fama-french")
        manifest = write_manifest(out, [downloaded])
        if fresh.is_file():
            held = Path(locations["fama-french"]).parent / FACTOR_FILE
            try:
                factors = _compare_factors(held, fresh)
            except (BadZipFile, OSError, ValueError) as exc:
                LOG.warning("Could not compare factor files: %s", type(exc).__name__)
                factors = {"comparison": "unreadable factor file", "error": type(exc).__name__}
        else:
            factors = {"comparison": "current publisher copy unavailable"}
        LOG.info("Checking stock identifiers in the retained archives")
        probes = _stock_probes(locations)
    timing = metadata.as_dict()
    provenance = {
        name: timing.pop(name)
        for name in ("git_sha", "git_dirty", "diff_sha256", "lock_sha256", "python")
    }
    write_json(
        destination / "_phase5_held_crosschecks.json",
        {
            **timing,
            "provenance": provenance,
            "free_bytes_at_start": free_bytes,
            "manifest": str(manifest),
            "download": asdict(downloaded),
            "fama_french": factors,
            "dead_stock_probes": probes,
            "osap_size": {
                "status": "missing field in the held release",
                "evidence": "_osap_check.json",
            },
        },
        strict=True,
    )
