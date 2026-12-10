"""Probe free-data leads and compare the local OSAP and CRSP files."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from probe_leads import probe_all_leads  # noqa: E402

if TYPE_CHECKING:
    from osap_overlap import OverlapSummary

DEFAULT_OSAP_PATH = Path("/media/thesix/ggTrader-data/open-source-asset-pricing/Predictors.parquet")
DEFAULT_CRSP_PATH = Path(
    "/media/thesix/ggTrader-data/market-data/crsp-kaggle/cleaned/"
    "crsp_1968_2024_daily_cleaned.parquet"
)


def compute_osap_crsp_overlap(osap_path: Path, crsp_path: Path) -> OverlapSummary:
    """Load the Parquet implementation only when the local check runs."""
    from osap_overlap import compute_osap_crsp_overlap as compute_overlap

    return compute_overlap(osap_path, crsp_path)


def main(argv: list[str] | None = None) -> int:
    """Write the audit evidence and print a compact scoreboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, help="directory for _summary.json (default: study folder)"
    )
    parser.add_argument("--skip-remote", action="store_true", help="skip remote probes")
    parser.add_argument("--skip-osap", action="store_true", help="skip the local overlap check")
    parser.add_argument(
        "--osap-path", type=Path, default=DEFAULT_OSAP_PATH, help="OSAP Parquet file"
    )
    parser.add_argument(
        "--crsp-path", type=Path, default=DEFAULT_CRSP_PATH, help="CRSP Parquet file"
    )
    args = parser.parse_args(argv)

    started = datetime.now(UTC).isoformat(timespec="seconds")
    leads = [] if args.skip_remote else probe_all_leads()
    overlap = None
    overlap_error = None
    if not args.skip_osap:
        try:
            overlap = compute_osap_crsp_overlap(args.osap_path, args.crsp_path)
        except Exception as exc:
            overlap_error = f"{type(exc).__name__}: {exc}"
            logging.error("OSAP/CRSP overlap failed: %s", overlap_error)

    payload = {
        "started_utc": started,
        "remote_skipped": args.skip_remote,
        "leads": [asdict(lead) for lead in leads],
        "osap_skipped": args.skip_osap,
        "osap_path": str(args.osap_path),
        "crsp_path": str(args.crsp_path),
        "osap_overlap": asdict(overlap) if overlap is not None else None,
        "osap_overlap_error": overlap_error,
        "provenance": binding(ROOT),
    }
    out_dir = args.out_dir or study_dir(__file__)
    path = write_json(out_dir / "_summary.json", payload, strict=True)

    if leads:
        print("| Lead | Downloadable | Status | Verdict |")
        print("|---|---|---|---|")
        for lead in leads:
            downloadable = "Yes" if lead.downloadable else "No"
            print(f"| {lead.lead_id} | {downloadable} | {lead.status} | {lead.verdict} |")
    if overlap is not None:
        print(
            f"Matched {overlap.matched_sec_months:,} security-months "
            f"({overlap.crsp_sec_month_pct:.2f}% of CRSP, "
            f"{overlap.osap_sec_month_pct:.2f}% of OSAP)."
        )
    print(f"Evidence written to {path}")
    return int(overlap_error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
