"""Read dated NFCI releases without using later revisions."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_RELEASE = date(2011, 5, 25)
RELEASE_FILE_PREFIX = "alfred-nfci-"
COLUMNS = ["release_date", "observation_week", "nfci"]


def api_vintage_table(observations_path: Path, dates_path: Path) -> pd.DataFrame:
    """Convert complete FRED snapshots into dated rows, excluding synthetic cutoffs."""
    raw = json.loads(observations_path.read_text(encoding="utf-8"))
    dates = json.loads(dates_path.read_text(encoding="utf-8"))
    observations = raw["observations"]
    if raw["output_type"] != 2 or raw["offset"] != 0 or raw["count"] != len(observations):
        raise ValueError("expected a complete output_type=2 observations response")
    vintages = dates["vintage_dates"]
    if (
        dates["offset"] != 0
        or dates["count"] != len(vintages)
        or len(set(vintages)) != len(vintages)
    ):
        raise ValueError("expected a complete, unique vintage-date response")
    wide = pd.DataFrame(observations).set_index("date")
    expected = {"NFCI_" + item.replace("-", ""): item for item in vintages}
    if not set(expected).issubset(wide.columns) or not wide.index.is_unique:
        raise ValueError("observations do not contain each vintage and a unique week")
    wide = wide[list(expected)].rename(columns=expected).rename_axis("observation_week")
    table = wide.stack().rename("nfci").reset_index()
    table.columns = ["observation_week", "release_date", "nfci"]
    table = table.loc[table["nfci"].notna() & table["nfci"].ne(".")].copy()
    table["nfci"] = pd.to_numeric(table["nfci"], errors="raise")
    for column in COLUMNS[:2]:
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    if (
        table["observation_week"].dt.day_of_week.ne(4).any()
        or table["observation_week"].gt(table["release_date"]).any()
        or not np.isfinite(table["nfci"]).all()
    ):
        raise ValueError("invalid observation date or value")
    return table[COLUMNS].sort_values(COLUMNS[:2], ignore_index=True)


def _read_release(path: Path) -> pd.DataFrame:
    """Read an ALFRED snapshot and require its header to match its file date."""
    release_date = date.fromisoformat(path.stem.removeprefix(RELEASE_FILE_PREFIX))
    if release_date < FIRST_RELEASE:
        raise ValueError(f"NFCI release {release_date} precedes the official archive")

    value_column = f"NFCI_{release_date:%Y%m%d}"
    raw = pd.read_csv(path, dtype={"observation_date": str}, na_values=["."])
    if not {"observation_date", value_column}.issubset(raw.columns):
        raise ValueError(f"expected observation_date and {value_column}")

    weeks = pd.to_datetime(raw["observation_date"], format="%Y-%m-%d")
    if weeks.isna().any() or not weeks.is_unique or not weeks.dt.day_of_week.eq(4).all():
        raise ValueError("expected a unique Friday date for each observation week")

    values = pd.to_numeric(raw[value_column], errors="raise").astype(float)
    frame = pd.DataFrame({"observation_week": weeks, "nfci": values}).dropna(subset=["nfci"])
    frame["release_date"] = pd.Timestamp(release_date).as_unit("us")
    if frame.empty or not np.isfinite(frame["nfci"]).all():
        raise ValueError("expected at least one numeric reading and all readings must be finite")
    if frame["observation_week"].gt(frame["release_date"]).any():
        raise ValueError("contains an NFCI reading for a week after its release date")
    return frame[COLUMNS]


def weekly_vintage_table(archive_dir: Path) -> pd.DataFrame:
    """Read one row per release date and observation week from ALFRED snapshot CSVs."""
    if not archive_dir.is_dir():
        raise FileNotFoundError(f"NFCI archive directory does not exist: {archive_dir}")

    releases = []
    for path in sorted(archive_dir.glob(f"{RELEASE_FILE_PREFIX}????-??-??.csv")):
        try:
            releases.append(_read_release(path))
        except ValueError as exc:
            raise ValueError(f"Invalid NFCI archive file {path}: {exc}") from exc
    if not releases:
        return pd.DataFrame(
            {column: pd.Series(dtype="datetime64[us]") for column in COLUMNS[:2]}
        ).assign(nfci=pd.Series(dtype=float))
    return pd.concat(releases, ignore_index=True).sort_values(COLUMNS[:2], ignore_index=True)


def value_known_on(table: pd.DataFrame, decision_date: pd.Timestamp) -> float | None:
    """Return the newest observation in the latest release on or before the date.

    The decision date is a calendar cutoff. Use the preceding day as the cutoff
    if the release time on the same day has yet to pass.
    """
    if pd.isna(decision_date):
        raise ValueError("NFCI decision date is missing")
    cutoff = decision_date.tz_localize(None).normalize()
    known = table.loc[table["release_date"].le(cutoff)]
    if known.empty:
        return None
    current = known.loc[known["release_date"].eq(known["release_date"].max())]
    latest_week = current["observation_week"].max()
    return float(current.loc[current["observation_week"].eq(latest_week), "nfci"].iloc[0])
