"""Check early archived NFCI releases against the current series."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from download import download_file, new_download_dir, write_manifest
from runmeta import RunMeta

DATA = Path("/media/thesix/ggTrader-data")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
OBSERVATION_START = "2011-04-01"
OBSERVATION_END = "2011-06-30"
VINTAGE_DATES = (
    "2011-05-24",  # Before the first published official vintage.
    "2011-05-25",
    "2011-06-01",
    "2011-06-08",
    "2011-06-15",
    "2011-06-22",
)


def read_nfci(path: Path, column: str) -> pd.Series:
    """Read a date-keyed NFCI column with the exact expected release label."""
    frame = pd.read_csv(path, dtype={"observation_date": str}, na_values=["."])
    if {"observation_date", column} - set(frame):
        raise ValueError(f"Expected observation_date and {column}")
    dates = frame["observation_date"]
    if not dates.is_unique or dates.isna().any():
        raise ValueError("NFCI observation dates must be present and unique")
    output = frame.set_index("observation_date")[column]
    return pd.to_numeric(output, errors="raise").dropna().sort_index()


def run_nfci_vintages(destination: Path, download_root: Path = DATA) -> None:
    """Keep dated release files and compare a bounded sample with current values."""
    now = datetime.now(UTC)
    free_bytes = shutil.disk_usage(download_root).free
    folder = new_download_dir(download_root, f"data-source-nfci-{now:%H%M%S}", now.date())
    window = {"id": "NFCI", "cosd": OBSERVATION_START, "coed": OBSERVATION_END}
    with RunMeta() as metadata:
        current = folder / "fred-nfci.csv"
        current_url = f"{FRED}?{urlencode(window)}"
        records = [download_file(current_url, current, source_id="fred-nfci", timeout=20)]
        parse_failures = {}
        current_series = pd.Series(dtype=float)
        if records[0].complete:
            try:
                current_series = read_nfci(current, "NFCI")
            except ValueError as exc:
                parse_failures["current"] = type(exc).__name__
        events = []
        for vintage in VINTAGE_DATES:
            target = folder / f"alfred-nfci-{vintage}.csv"
            url = f"{ALFRED}?{urlencode({**window, 'vintage_date': vintage})}"
            record = download_file(url, target, source_id="alfred-nfci", timeout=20)
            records.append(record)
            if not record.complete:
                continue
            try:
                values = read_nfci(target, f"NFCI_{vintage.replace('-', '')}")
            except ValueError as exc:
                parse_failures[vintage] = type(exc).__name__
                continue
            values = values.loc[values.index <= vintage]
            if values.empty:
                continue
            observation = values.index[-1]
            archived = float(values.iloc[-1])
            latest = current_series.get(observation)
            events.append(
                {
                    "source_id": "chicagofed-nfci",
                    "event_date": vintage,
                    "observation_date": observation,
                    "archived_value": archived,
                    "current_value": float(latest) if latest is not None else None,
                    "matches": ("yes" if archived == latest else "no")
                    if latest is not None
                    else "",
                    "evidence": url,
                }
            )
        manifest = write_manifest(folder, records)
    timing = metadata.as_dict()
    provenance = {
        key: timing.pop(key)
        for key in ("git_sha", "git_dirty", "diff_sha256", "lock_sha256", "python")
    }
    write_json(
        destination / "_phase5_nfci_vintages.json",
        {
            **timing,
            "provenance": provenance,
            "free_bytes_at_start": free_bytes,
            "manifest": str(manifest),
            "records": [asdict(record) for record in records],
            "parse_failures": parse_failures,
            "events": events,
        },
        strict=True,
    )
