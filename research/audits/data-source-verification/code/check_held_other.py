"""Run the remaining held-data checks and save read-only audit evidence."""

from __future__ import annotations

import logging
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import sha256_file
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


def run_other(destination: Path) -> None:
    """Run the pinned held-source audit, retaining a separate record if a step fails."""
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
        write_json(
            destination / f"_held_other_failure_{failed_at}.json",
            {**meta.as_dict(), **evidence, "failure": failure},
        )
        raise RuntimeError(f"Held-data audit failed at {step} ({type(exc).__name__})") from None
    write_json(destination / "_held_other_check.json", {**meta.as_dict(), **evidence})
    if all(
        item["status"] in {"measured", "no retained file"}
        for group in evidence["not_loaded"].values()
        for item in group
    ):
        checkpoint.unlink(missing_ok=True)
