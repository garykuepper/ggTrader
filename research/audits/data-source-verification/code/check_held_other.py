"""Run the remaining held-data checks and save read-only audit evidence."""

from __future__ import annotations

import logging
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.binding import binding
from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.results import write_result_json
from ggTrader.utils.study import bootstrap

ROOT = bootstrap(__file__)

from held_other_files import SPREAD_FILE, HeldFileScan, spread_file_profile
from held_other_files import not_loaded_profiles as not_loaded_profiles
from held_other_files import spread_first_year as spread_first_year
from held_other_forward import FORWARD_COLUMNS, yahoo_comparison
from held_other_forward import expected_trading_days as expected_trading_days
from held_other_forward import forward_collection_report as forward_collection_report
from held_other_forward import forward_vs_yahoo as forward_vs_yahoo
from held_other_sql import (
    COVERAGE_INPUTS,
    CRSP,
    DB_COLUMNS,
    monthly_details,
    sec_profiles,
    validate_live_schema,
)
from held_other_sql import coverage_ratio_by_year as coverage_ratio_by_year
from runmeta import RunMeta

LOG = logging.getLogger(__name__)
FORWARD_SINCE = date(2026, 11, 30)
FORWARD_SAMPLE_DAYS = 3
RUN_TIMING_FIELDS = ("started_utc", "elapsed_s", "peak_rss_kib")


def _require_result_path(path: Path, replace_existing: bool) -> None:
    if not replace_existing and (path.exists() or path.is_symlink()):
        raise FileExistsError(f"Result already exists at {path}. Use --replace-held-other-result.")


def write_held_result(
    path: Path,
    evidence: dict[str, Any],
    metadata: dict[str, Any],
    *,
    replace_existing: bool = False,
) -> Path:
    """Write the capture's original code binding alongside its audit measurements."""
    _require_result_path(path, replace_existing)
    timing = {key: metadata[key] for key in RUN_TIMING_FIELDS}
    provenance = {key: value for key, value in metadata.items() if key not in timing}
    return write_result_json(path, {**timing, **evidence}, provenance=provenance)


def run_other(destination: Path, *, replace_existing: bool = False) -> None:
    """Run the pinned held-source audit, retaining a separate record if a step fails."""
    result = destination / "_held_other_check.json"
    _require_result_path(result, replace_existing)
    checkpoint = ROOT / ".superpowers/data-source-verification/phase-2-other-checkpoint.json"
    inventory = destination / "inventory.csv"
    evidence: dict[str, Any] = {}
    step = "inventory identity"
    try:
        with RunMeta() as meta:
            identity = {
                "code": binding(ROOT),
                "inventory_sha256": sha256_file(inventory),
                "date": datetime.now(UTC).date().isoformat(),
            }
            evidence["inventory_sha256"] = identity["inventory_sha256"]
            step = "live schema"
            evidence["schema_sources"] = {
                "used": ["sql/forward_schema.sql", "scripts/forward_collect.py"],
                "incorrect_plan_pointer": "src/ggTrader/data/forward.py",
                "validation": [
                    "information_schema.columns",
                    "timescaledb_information.hypertables",
                ],
                "counts": "exact parent-relation aggregation includes compressed chunks",
            }
            with closing(connect_readonly()) as conn:
                evidence["live_schema"] = validate_live_schema(conn, DB_COLUMNS | FORWARD_COLUMNS)
                step = "monthly labels"
                LOG.info("Measuring held monthly samples")
                evidence["monthly"] = monthly_details(conn)
                evidence["coverage_by_year"] = {}
                for table in COVERAGE_INPUTS:
                    LOG.info("Measuring monthly coverage for %s", table)
                    frame = coverage_ratio_by_year(conn, table, CRSP)
                    records = frame.astype(object).where(frame.notna(), None).to_dict("records")
                    evidence["coverage_by_year"][table] = records
                step = "SEC profiles"
                LOG.info("Measuring loaded SEC and trade-date coverage")
                evidence["sec"] = {
                    name: asdict(profile) for name, profile in sec_profiles(conn).items()
                }
                step = "forward collection"
                forward = forward_collection_report(conn, FORWARD_SINCE)
                evidence["forward"] = forward
                days = [
                    date.fromisoformat(day)
                    for day in forward["days_with_bars"][-FORWARD_SAMPLE_DAYS:]
                ]
                step = "forward Yahoo sample"
                LOG.info("Comparing forward SIP bars with Yahoo on %s", days)
                evidence["forward_yahoo"] = yahoo_comparison(conn, days)
            step = "spread file"
            LOG.info("Measuring the held spread CSV")
            spread = spread_file_profile(SPREAD_FILE)
            evidence["spread_file"] = {
                "path": str(SPREAD_FILE),
                "bytes": SPREAD_FILE.stat().st_size,
                "first_year": int(spread.date_min[:4]) if spread.date_min else None,
                "profile": asdict(spread),
            }
            step = "held files"
            scanner = HeldFileScan(checkpoint, identity)
            evidence["not_loaded"] = scanner.run(inventory)
            evidence["reused_file_profiles"] = scanner.reused
    except Exception as exc:
        failed_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        failure = {"step": step, "type": type(exc).__name__}
        if (sqlstate := getattr(exc, "pgcode", None)) is not None:
            failure["sqlstate"] = sqlstate
        if isinstance(exc, ValueError) and str(exc).startswith("Missing audit columns:"):
            failure["schema_problem"] = str(exc)
        write_held_result(
            destination / f"_held_other_failure_{failed_at}_{uuid4().hex}.json",
            {**evidence, "failure": failure},
            meta.as_dict(),
        )
        raise RuntimeError(f"Held-data audit failed at {step} ({type(exc).__name__})") from None
    write_held_result(result, evidence, meta.as_dict(), replace_existing=replace_existing)
    if all(
        item["status"] in {"measured", "no retained file"}
        for group in evidence["not_loaded"].values()
        for item in group
    ):
        checkpoint.unlink(missing_ok=True)
