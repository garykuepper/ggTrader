"""Check duplicate GDP rows and event timing in retained lead downloads."""

import csv
import json
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from io import StringIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import verify_frozen
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from runmeta import RunMeta

GDELT_DAY = "20261102"


def summarize_gdp_rows(rows: Iterable[Sequence[str]]) -> dict[str, int]:
    """Count exact copies separately from repeated keys with different values."""
    counts = Counter(tuple(row) for row in rows)
    by_key = Counter(row[:2] for row in counts)
    return {
        "rows": sum(counts.values()),
        "distinct_rows": len(counts),
        "distinct_keys": len(by_key),
        "exact_repeat_rows": sum(counts.values()) - len(counts),
        "keys_with_conflicting_rows": sum(count > 1 for count in by_key.values()),
    }


def _gdp_panel(path: Path, member: str) -> dict[str, int]:
    result = subprocess.run(
        ["unrar", "p", "-inul", str(path), member],
        text=True,
        capture_output=True,
        check=True,
        timeout=25,
    )
    declared = csv.reader(StringIO(result.stdout))
    header = next(declared)
    if header[:2] != ["industry", "vintage"]:
        raise ValueError(f"Unexpected GDP identifiers in {member}")
    return summarize_gdp_rows(declared)


def _gdelt_day(paths: Iterable[Path]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    seen = set()
    for path in paths:
        token = path.name.split(".", 1)[0]
        with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding="utf-8"), delimiter="\t")
            for row in rows:
                if len(row) != 61:
                    raise ValueError(f"Unexpected GDELT field count in {path.name}")
                totals["rows"] += 1
                seen.add(row[0])
                totals["dateadded_equals_export_label"] += int(row[-2] == token)
                totals["event_date_before_export_day"] += int(row[1] < token[:8])
        totals["exports"] += 1
    return {**totals, "distinct_event_ids": len(seen)}


def run_lead_crosschecks(destination: Path) -> None:
    """Verify retained Phase 3 file hashes and write the comparisons."""
    evidence = json.loads((destination / "_phase3_leads.json").read_bytes())
    leads = evidence["leads"]
    root = Path(evidence["download_dir"])
    with RunMeta() as metadata:
        gdelt = {
            Path(row["path"]): row["sha256"]
            for row in leads["gdelt-v2"]["downloads"]
            if row["complete"] and Path(row["path"]).name.startswith(GDELT_DAY)
        }
        gdp = next(
            row
            for row in leads["peru-gdp-zenodo"]["downloads"]
            if row["complete"] and Path(row["path"]).name == "peru_gdp_rtd_output.rar"
        )
        verify_frozen(
            {str(path): digest for path, digest in gdelt.items()} | {gdp["path"]: gdp["sha256"]},
            root,
        )
        panels = {
            name: _gdp_panel(Path(gdp["path"]), f"output/vintages/{name}_gdp_vintages.csv")
            for name in ("monthly", "quarterly")
        }
        events = _gdelt_day(gdelt)
    timing = metadata.as_dict()
    provenance = {
        key: timing.pop(key)
        for key in ("git_sha", "git_dirty", "diff_sha256", "lock_sha256", "python")
    }
    write_json(
        destination / "_phase5_lead_crosschecks.json",
        {
            **timing,
            "provenance": provenance,
            "download_manifest": evidence["manifest"],
            "peru_gdp": panels,
            "gdelt_2026_11_02": events,
        },
        strict=True,
    )
