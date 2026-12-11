"""Run the data source verification audit."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

LOG = logging.getLogger(__name__)


def _phase_one() -> None:
    from ggTrader.data.bars import connect_readonly
    from ggTrader.utils.binding import binding
    from ggTrader.utils.io import write_json
    from ggTrader.utils.manifest import sha256_file
    from ggTrader.utils.study import bootstrap, study_dir

    with closing(connect_readonly()) as conn:
        root = bootstrap(__file__)
        from inventory import (
            FILES,
            SourceRow,
            _iter_inventory,
            historical_comparison,
            write_inventory_csv,
        )
        from runmeta import RunMeta
        from table_profile import MIN_DATE, latest_date

        candidates = root / "research/audits/free-data-lead-audit/_summary.json"
        destination = study_dir(__file__)
        checkpoint = root / ".superpowers/data-source-verification/phase-1-checkpoint.json"
        identity = {
            "day": datetime.now(UTC).date().isoformat(),
            "code": binding(root),
            "project_data": os.environ.get("GGT_INVENTORY_PROJECT_DATA"),
        }
        with RunMeta() as metadata:
            cached: dict[str, SourceRow] = {}
            if checkpoint.is_file():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                if saved["identity"] == identity:
                    cached = {name: SourceRow(**row) for name, row in saved["rows"].items()}
            resume = sorted(cached)
            rows = []
            for row in _iter_inventory(conn, candidates, cached=cached):
                rows.append(row)
                if row.status == FILES and row.rows is not None and row.source_id not in cached:
                    cached[row.source_id] = row
                    write_json(
                        checkpoint,
                        {
                            "identity": identity,
                            "rows": {name: asdict(value) for name, value in cached.items()},
                        },
                        strict=True,
                    )
            comparison = historical_comparison(conn, rows)

    # Capture code provenance before writing the tracked inventory.
    inventory_path = destination / "inventory.csv"
    write_inventory_csv(rows, inventory_path)
    run_meta = metadata.as_dict()
    summary = {
        "started_utc": run_meta.pop("started_utc"),
        "elapsed_s": run_meta.pop("elapsed_s"),
        "peak_rss_kib": run_meta.pop("peak_rss_kib"),
        "provenance": run_meta,
        "date_limits": {"first": MIN_DATE.isoformat(), "last": latest_date().isoformat()},
        "inventory_sha256": sha256_file(inventory_path),
        "resumed_file_sources": resume,
        "sources": len(rows),
        "sources_by_status": dict(Counter(row.status for row in rows)),
        "measured_sources": sum(row.rows is not None for row in rows),
        "held_sources_without_count": [
            row.source_id for row in rows if row.status != "candidate" and row.rows is None
        ],
        "sources_with_public_date": sum(row.public_date_column != "none" for row in rows),
        "comparison": comparison,
    }
    write_json(destination / "_inventory_summary.json", summary, strict=True)
    checkpoint.unlink(missing_ok=True)
    LOG.info("Phase 1 summary %s", json.dumps(summary))


def _phase_two_crsp() -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from check_crsp import run_crsp

    run_crsp(study_dir(__file__))


def _phase_two_osap() -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from check_osap import run_osap

    run_osap(study_dir(__file__))


def _phase_two_eps(audit_date: date | None, slug: str, sample_size: int) -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from check_eps import run_eps

    run_eps(study_dir(__file__), audit_date=audit_date, slug=slug, sample_size=sample_size)


def _phase_two_other(*, replace_existing: bool) -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from check_held_other import run_other

    run_other(study_dir(__file__), replace_existing=replace_existing)


def _phase_three() -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from leads import run_phase_three

    run_phase_three(study_dir(__file__))


def _phase_four() -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from retry import run_phase_four

    run_phase_four(study_dir(__file__))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _phase_five() -> None:
    from ggTrader.utils.manifest import sha256_file
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from crosscheck import validate_pit_table

    destination = study_dir(__file__)
    catalogue = json.loads((destination / "_phase5_crosschecks.json").read_text(encoding="utf-8"))
    problems = validate_pit_table(_read_csv(destination / "pit_events.csv"))
    for filename, fingerprint in catalogue["evidence_sha256"].items():
        if sha256_file(destination / filename) != fingerprint:
            problems.append(f"{filename}: evidence differs from the cross-check catalogue")
    if problems:
        raise ValueError("\n".join(problems))
    LOG.info("Verified %s dated observations and evidence fingerprints", catalogue["dated_events"])


def _phase_six() -> None:
    from ggTrader.utils.study import bootstrap, study_dir

    bootstrap(__file__)
    from verdicts import check_plain_labels, validate_verdicts

    destination = study_dir(__file__)
    csv_path = destination / "verdicts.csv"
    report = destination / "2026-12-11-data-source-verification.md"
    rows = _read_csv(csv_path)
    inventory = _read_csv(destination / "inventory.csv")
    problems = validate_verdicts(rows, {row["source_id"] for row in inventory})
    evidence = {reference.strip() for row in rows for reference in row["evidence"].split(";")}
    for reference in sorted(evidence - {""}):
        relative_path = reference.split("#", 1)[0]
        evidence_path = (destination / relative_path).resolve()
        if not evidence_path.is_relative_to(destination) or not evidence_path.is_file():
            problems.append(f"{reference}: missing study evidence")
    for path in (csv_path, report):
        labels = check_plain_labels(path.read_text(encoding="utf-8"))
        if labels:
            problems.append(f"{path.name}: retired verdict labels {labels}")
    if problems:
        raise ValueError("\n".join(problems))
    LOG.info("Verified %s source verdicts", len(rows))


def main(argv: list[str] | None = None) -> int:
    """Parse audit options and dispatch the enabled phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=(1, 2, 3, 4, 5, 6),
        type=int,
        required=True,
        help="Run phases 1–4 or verify saved evidence for phases 5–6.",
    )
    parser.add_argument("--only", choices=("crsp", "osap", "eps", "other"), help="Phase 2 only.")
    parser.add_argument("--eps-date", type=date.fromisoformat)
    parser.add_argument("--eps-slug", default="eps-estimates-retry2")
    parser.add_argument("--eps-sample-size", type=int, default=20)
    parser.add_argument(
        "--replace-held-other-result",
        action="store_true",
        help="Replace an existing result for --phase 2 --only other.",
    )
    args = parser.parse_args(argv)
    if args.eps_sample_size < 1:
        parser.error("--eps-sample-size must be positive")
    if args.only and args.phase != 2:
        parser.error("--only is available with --phase 2")
    if args.replace_held_other_result and (args.phase, args.only) != (2, "other"):
        parser.error("--replace-held-other-result requires --phase 2 --only other")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.phase == 1:
        _phase_one()
    elif args.phase == 2 and args.only == "crsp":
        _phase_two_crsp()
    elif args.phase == 2 and args.only == "osap":
        _phase_two_osap()
    elif args.phase == 2 and args.only == "eps":
        _phase_two_eps(args.eps_date, args.eps_slug, args.eps_sample_size)
    elif args.phase == 2 and args.only == "other":
        _phase_two_other(replace_existing=args.replace_held_other_result)
    elif args.phase == 3:
        _phase_three()
    elif args.phase == 4:
        _phase_four()
    elif args.phase == 5:
        _phase_five()
    elif args.phase == 6:
        _phase_six()
    else:
        parser.error(f"Phase {args.phase} is not implemented for --only {args.only}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
