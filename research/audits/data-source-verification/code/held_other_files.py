"""Profile held files from the pinned inventory without changing the originals."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from inventory_readers import combine_profiles, matching_files, measure
from inventory_specs import FILES, HELD_SOURCE_SPECS, HeldSpec, Input
from table_profile import TableProfile, profile_csv, profile_parquet

from ggTrader.utils.io import write_json
from ggTrader.utils.json_safe import json_safe

LOG = logging.getLogger(__name__)
SPREAD_FILE = Path("/media/thesix/ggTrader-data/spread/data.csv")
FACTS_BATCH_SIZE = 131_072
MEMBERSHIP_EVENT_KEY = ("Date", "Removed Ticker", "Added Ticker", "CIK", "Event Type")
SPECIAL_DUPLICATES = {
    "french": ("within the same return table and archive member", ("period",)),
    "shiller": ("within workbook", ("Date",)),
    "distributions": ("matching exported row values within workbook", ()),
    "bars": ("within minute-bar chunk", ("t",)),
}
# Bump an entry when its file-profile fields or key rules change.
FILE_PROFILE_VERSION = dict.fromkeys(
    (
        "sec-company-facts",
        "sp500-membership-features",
        "fama-french",
        "shiller",
        "alpaca-spy-minute-bars",
        "massive",
        "state-street",
    ),
    2,
)
KEY_COLUMNS = {
    "gu-kelly-xiu": ("permno", "DATE"),
    "insider-trades": ("date", "action", "shares", "price", "company", "ticker", "name", "title"),
    "sec-company-submissions": ("adsh",),
    "spy-holdings": ("Ticker",),
    "quandl-wiki": ("ticker", "date"),
    "stooq": ("<TICKER>", "<PER>", "<DATE>", "<TIME>"),
    "arandkei": ("TICKER", "DATE"),
    "sp500-membership-features": ("Ticker", "Date"),
    "prices_2008_2009.csv": ("symbol", "date"),
    "companies.csv": ("ticker",),
    "survivorship_case_results.csv": ("strategy", "rebalance", "start", "end"),
}


def spread_file_profile(path: Path) -> TableProfile:
    """Scan the held CSV using its case-insensitive YYYYMM header."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    column = next((field for field in header if field.casefold() == "yyyymm"), None)
    if column is None:
        raise ValueError("Spread CSV lacks a YYYYMM column")
    return profile_csv(path, date_column=column)


def spread_first_year(path: Path) -> int | None:
    """Return the earliest valid calendar year in the held spread file."""
    first = spread_file_profile(path).date_min
    return int(first[:4]) if first else None


def not_loaded_profiles(paths: Mapping[str, Path]) -> dict[str, TableProfile]:
    """Profile date fields from one CSV or Parquet file per inventory source ID."""
    dates = {
        spec.source_id: spec.inputs[0].date_column
        for spec in HELD_SOURCE_SPECS
        if spec.status == FILES
    }
    result = {}
    for source_id, path in paths.items():
        column = dates[source_id]
        if path.suffix.lower() == ".parquet":
            result[source_id] = profile_parquet(path, date_column=column)
        elif path.suffix.lower() in {".csv", ".txt"}:
            result[source_id] = profile_csv(path, date_column=column)
        else:
            raise ValueError(f"Unsupported held file format: {path.suffix}")
    return result


def _facts(path: Path, column: str) -> TableProfile:
    from pyarrow.parquet import ParquetFile

    profile = profile_parquet(path, date_column=column)
    fingerprints = np.empty((2, profile.rows), dtype=np.uint64)
    offset = 0
    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=FACTS_BATCH_SIZE):
            frame = batch.to_pandas()
            following = offset + len(frame)
            for lane, key in enumerate(("held-source-key1", "held-source-key2")):
                fingerprints[lane, offset:following] = pd.util.hash_pandas_object(
                    frame, index=False, hash_key=key
                ).to_numpy()
            offset = following
    if offset != profile.rows:
        raise ValueError("Fact rows changed during fingerprint scan")
    order = np.lexsort((fingerprints[1], fingerprints[0]))
    duplicates = 0
    for start in range(0, profile.rows - 1, FACTS_BATCH_SIZE):
        end = min(start + FACTS_BATCH_SIZE + 1, profile.rows)
        batch_fingerprints = fingerprints[:, order[start:end]]
        duplicates += np.count_nonzero(
            np.all(batch_fingerprints[:, 1:] == batch_fingerprints[:, :-1], axis=0)
        )
    return replace(profile, duplicate_keys=int(duplicates))


def _profile(
    spec: HeldSpec, source: Input, path: Path
) -> tuple[TableProfile | None, str, tuple[str, ...]]:
    keys = KEY_COLUMNS.get(spec.source_id, KEY_COLUMNS.get(path.name, ()))
    scope = "within file" if keys else "unmeasured"
    if spec.source_id == "sec-company-facts" and source.date_column:
        profile = _facts(path, source.date_column)
        return profile, "matching two 64-bit row fingerprints within file", profile.columns
    if source.reader == "csv":
        return profile_csv(path, date_column=source.date_column, key_columns=keys), scope, keys
    if source.reader == "parquet":
        if spec.source_id == "sp500-membership-features":
            from pyarrow.parquet import read_schema

            columns = tuple(read_schema(path).names)
            if "Ticker" not in columns:
                event_keys = tuple(name for name in MEMBERSHIP_EVENT_KEY if name in columns)
                keys = event_keys if len(event_keys) > 1 else columns
        return profile_parquet(path, date_column=source.date_column, key_columns=keys), scope, keys
    if source.reader == "holdings":
        profile = measure(None, replace(source, location=path), path.parent)
        counts = profile_csv(path, key_columns=keys)
        if profile is not None:
            profile = replace(profile, duplicate_keys=counts.duplicate_keys)
        return profile, scope, keys
    measured = measure(None, replace(source, location=path), path.parent, count_duplicates=True)
    scope, keys = SPECIAL_DUPLICATES.get(source.reader, (scope, keys))
    if measured is not None and source.reader == "distributions":
        keys = measured.columns
    return measured, scope, keys


def _fingerprints(paths: list[Path]) -> list[list[str | int]]:
    result = []
    for path in paths:
        stat = path.stat()
        result.append([str(path), stat.st_size, stat.st_mtime_ns])
    return result


def _input_profile(spec: HeldSpec, source: Input, pattern: str) -> dict[str, Any]:
    if source.reader == "catalog":
        return {"catalog": pattern, "status": "no retained file"}
    paths = matching_files(Path(pattern))
    if not paths:
        return {"pattern": pattern, "status": "missing files"}
    before = _fingerprints(paths)
    parts = []
    if source.reader == "massive":
        measured = measure(
            None, replace(source, location=pattern), Path("/"), count_duplicates=True
        )
        if measured is not None:
            parts.append((measured, "matching price rows within pilot", measured.columns))
    else:
        parts = [_profile(spec, source, path) for path in paths]
    if before != _fingerprints(paths):
        return {"pattern": pattern, "status": "files changed during profile"}
    profiles = [profile for profile, _, _ in parts if profile is not None]
    combined = combine_profiles(profiles)
    if combined is None:
        return {"pattern": pattern, "status": "no readable observations"}
    duplicates = [profile.duplicate_keys for profile in profiles]
    measured_duplicates = (
        sum(count for count in duplicates if count is not None)
        if all(count is not None for count in duplicates)
        else None
    )
    scopes = sorted({scope for _, scope, _ in parts})
    key_fields = sorted({column for _, _, columns in parts for column in columns})
    return {
        "pattern": pattern,
        "status": "measured",
        "files": len(paths),
        "bytes": sum(row[1] for row in before if isinstance(row[1], int)),
        "duplicate_scope": scopes,
        "duplicate_key_columns": key_fields,
        "profile": json_safe(asdict(replace(combined, duplicate_keys=measured_duplicates))),
    }


def _inventory_file_specs(inventory: Path) -> list[tuple[HeldSpec, list[str]]]:
    with inventory.open(encoding="utf-8", newline="") as stream:
        rows = {
            row["source_id"]: row["location"].split("; ")
            for row in csv.DictReader(stream)
            if row["status"] == FILES
        }
    specs = {spec.source_id: spec for spec in HELD_SOURCE_SPECS if spec.status == FILES}
    if rows.keys() != specs.keys():
        raise ValueError("Held-file inventory disagrees with the source registry")
    return [(specs[name], locations) for name, locations in rows.items()]


class HeldFileScan:
    """Checkpoint completed source groups so an interrupted capped scan can resume."""

    def __init__(self, checkpoint: Path, identity: dict[str, Any]) -> None:
        self.checkpoint = checkpoint
        self.identity = identity
        self.completed: dict[str, Any] = {}
        self.reused: dict[str, Any] = {}
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            origin = saved["identity"]
            code = identity.get("code")
            previous_code = origin.get("code")
            same_clean_inventory = (
                isinstance(code, dict)
                and isinstance(previous_code, dict)
                and code.get("git_dirty") is False
                and previous_code.get("git_dirty") is False
                and identity.get("inventory_sha256") is not None
                and identity["inventory_sha256"] == origin.get("inventory_sha256")
                and identity.get("date") == origin.get("date")
            )
            if origin == identity or same_clean_inventory:
                self.completed = saved["completed"]
                for entry in self.completed.values():
                    entry.setdefault("code", previous_code)

    def run(self, inventory: Path) -> dict[str, Any]:
        """Profile every file row and retain the error type for unreadable inputs."""
        result = {}
        for spec, locations in _inventory_file_specs(inventory):
            joined = list(zip(spec.inputs, locations, strict=True))
            signatures = [
                _fingerprints(matching_files(Path(location))) if source.reader != "catalog" else []
                for source, location in joined
            ]
            name = spec.source_id
            saved = self.completed.get(name)
            version = FILE_PROFILE_VERSION.get(name, 1)
            if (
                saved
                and saved["fingerprints"] == signatures
                and saved.get("profile_version", 1) == version
            ):
                LOG.info("Resuming held file source %s", name)
                result[name] = saved["measurement"]
                self.reused[name] = saved["code"]
                continue
            LOG.info("Profiling held file source %s", name)
            inputs = []
            for source, location in joined:
                try:
                    inputs.append(_input_profile(spec, source, location))
                except (OSError, ValueError) as exc:
                    LOG.warning("Held file source %s failed: %s", name, type(exc).__name__)
                    inputs.append(
                        {"pattern": location, "status": "unreadable", "error": type(exc).__name__}
                    )
            result[name] = inputs
            if all(entry["status"] in ("measured", "no retained file") for entry in inputs):
                self.completed[name] = {
                    "fingerprints": signatures,
                    "measurement": inputs,
                    "profile_version": version,
                    "code": self.identity.get("code"),
                }
                write_json(
                    self.checkpoint,
                    {"identity": self.identity, "completed": self.completed},
                    strict=True,
                )
        return result
