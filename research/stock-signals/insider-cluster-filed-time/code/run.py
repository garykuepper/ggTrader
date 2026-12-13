"""Measure Form 4 cluster timing and price coverage using held data and read-only prices."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from ggTrader.data.bars import load_bars
from ggTrader.data.membership import membership_source
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from insider_cluster_filed_time import find_clusters, plan_status_unverifiable, select_members  # noqa: E402
from insider_filing_inputs import (  # noqa: E402
    accession_keys,
    compare_headers,
    match_purchases,
    read_clocks,
    read_header_sample,
    read_purchases,
)
from insider_price_coverage import event_evidence, spy_coverage, summarize_events  # noqa: E402

EVAL_START = "2015-01-02"
EVAL_END = "2024-12-31"
FILING_DATE_TAIL_DAYS = 7
CALENDAR_TAIL_DAYS = 240
BULK_SHA256 = "dc4eb056af830e65604dbc565c53bea668c974ae827b61e65e391f8a3185c30b"
EARLIER_HEADER_RECORD = "research/audits/event-timing/_insider_acceptance_diagnostic.json"


def build_parser() -> argparse.ArgumentParser:
    """Require explicit input vintages and pin the two historical dates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default=EVAL_START)
    parser.add_argument("--eval-end", default=EVAL_END)
    parser.add_argument("--bulk-parquet", type=Path, required=True)
    parser.add_argument("--header-manifest", type=Path, required=True)
    parser.add_argument("--membership", required=True, help="pinned point-in-time membership")
    parser.add_argument("--expect-membership-sha", required=True)
    parser.add_argument("--release-id", type=int, required=True, help="published combined release")
    parser.add_argument("--out", type=Path, help="output JSON path")
    return parser


def measure(args: argparse.Namespace) -> dict[str, Any]:
    """Build the event ledger, quantify exclusions, and check the requested price tapes."""
    from pandas_market_calendars import get_calendar  # noqa: PLC0415 - keep --help lightweight

    start, end = date.fromisoformat(args.eval_start), date.fromisoformat(args.eval_end)
    if start >= end:
        raise ValueError("Evaluation start must precede evaluation end")
    membership = membership_source(args.membership, root=ROOT)
    membership_proof = membership.provenance()
    if membership_proof["membership_sha256"] != args.expect_membership_sha:
        raise ValueError("Membership fingerprint differs from --expect-membership-sha")
    if start < membership.coverage_start or end > membership.coverage_end:
        raise ValueError("Evaluation dates are outside the pinned membership vintage")
    bulk = file_record(args.bulk_parquet)
    if bulk["sha256"] != BULK_SHA256:
        raise ValueError("SEC parquet fingerprint differs from the registered bulk extraction")
    measured = datetime.now(UTC).isoformat()
    filing_end = end + timedelta(days=FILING_DATE_TAIL_DAYS)
    rows = read_purchases(end, filing_end)
    historic_path = ROOT / EARLIER_HEADER_RECORD
    old_sample = [
        {
            "source": "copied_earlier_header_reading",
            "accession": row["accession"].replace("-", ""),
            "header_utc": pd.Timestamp(row["header_new_york"]).tz_convert("UTC").isoformat(),
        }
        for row in json.loads(historic_path.read_text())["pairs"]
        if start <= date.fromisoformat(row["header_filing_date"]) <= end
    ]
    sample = [*read_header_sample(args.header_manifest), *old_sample]
    wanted = pd.concat([rows["accession_number"], pd.Series([row["accession"] for row in sample])])
    clocks = read_clocks(args.bulk_parquet, accession_keys(wanted))
    header_checks = compare_headers(sample, clocks)
    conflicts = frozenset(
        row["accession"]
        for row in header_checks
        if any(delta != 0 for delta in row["bulk_minus_header_seconds"])
    )
    purchases, purchase_stats = match_purchases(rows, clocks, conflicts)
    ordered = [row for row in purchases if row.plan is not True]
    stages = [
        ("any_clock_diagnostic", ordered),
        (
            "unique_clock_before_identity_checks",
            [row for row in ordered if row.clock_status != "conflicting"],
        ),
        ("registered", [row for row in ordered if row.clock_status == "matched"]),
    ]
    stage_counts = {}
    previous = None
    for name, stage_rows in stages:
        clusters = find_clusters(stage_rows)
        events = select_members(clusters, membership, start, end)
        keys = {event.key for event in events}
        stage_counts[name] = {
            "in_universe": len(keys),
            "before_membership_in_window": sum(start <= event.day <= end for event in clusters),
            "lost_vs_previous": 0 if previous is None else len(previous - keys),
            "gained_vs_previous": 0 if previous is None else len(keys - previous),
        }
        previous = keys
    no_flag_events = select_members(
        find_clusters(row for row in stages[-1][1] if not plan_status_unverifiable(row)),
        membership,
        start,
        end,
    )
    no_flag_keys = {event.key for event in no_flag_events}
    stage_counts["drop_null_or_pre_checkbox_diagnostic"] = {
        "in_universe": len(no_flag_keys),
        "lost_vs_registered": len(previous - no_flag_keys),
        "gained_vs_registered": len(no_flag_keys - previous),
    }

    schedule = get_calendar("NYSE").schedule(start, end + timedelta(days=CALENDAR_TAIL_DAYS))
    symbols = sorted({"SPY", *(event.trigger.symbol for event in events)})
    combined = load_bars(
        symbols, start=start, end=end, source="combined", release_id=args.release_id
    )
    if combined.provenance.get("drift"):
        raise ValueError("Combined tape flagged a changed CRSP/Yahoo price link")
    crsp_end = combined.provenance.get("crsp_end")
    if not crsp_end or end > date.fromisoformat(crsp_end):
        raise ValueError("Evaluation end must not exceed the combined tape's CRSP cutoff")
    db = load_bars(symbols, start=start, end=end, source="db")
    sessions = schedule.loc[: args.eval_end].index
    records = event_evidence(events, schedule, db, combined, end)
    return {
        "study": "insider-cluster-filed-time",
        "status": "not scored",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "provenance": {
            **binding(ROOT),
            **membership_proof,
            "sec_bulk_parquet": bulk,
            "header_sample_manifest": file_record(args.header_manifest),
            "earlier_header_record": file_record(historic_path),
            "db_read_started_utc": measured,
            "purchase_filing_query_end": filing_end.isoformat(),
            "calendar": {
                "name": "NYSE",
                "pandas_market_calendars": version("pandas_market_calendars"),
            },
            "prices": {"db": db.provenance, "combined": combined.provenance},
        },
        "purchase_rows": purchase_stats,
        "clock_crosschecks": header_checks,
        "event_filters": stage_counts,
        "events_relying_on_null_or_pre_checkbox_flag": sum(
            any(plan_status_unverifiable(row) for row in event) for event in events
        ),
        "events_excluded_by_missing_flag_under_registered_rule": 0,
        "spy_coverage": {
            "db": spy_coverage(db, sessions),
            "combined": spy_coverage(combined, sessions),
        },
        "event_coverage": summarize_events(records),
        "events": records,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the coverage evidence without scoring any returns."""
    args = build_parser().parse_args(argv)
    output = args.out or study_dir(__file__) / "_event_coverage.json"
    write_json(output, measure(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
