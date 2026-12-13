"""Measure NFCI vintage coverage and first-to-last revisions without scoring returns."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ggTrader.utils.binding import binding
from ggTrader.utils.study import bootstrap

bootstrap(__file__)


def build_parser() -> argparse.ArgumentParser:
    """Describe the input table and saved source responses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--vintage-dates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser


def digest(path: Path) -> str:
    """Return the SHA-256 digest of an input file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(table: pd.DataFrame) -> dict:
    """Measure the fixed decisions and first-to-last recorded revisions."""
    releases = {d: g.sort_values("observation_week") for d, g in table.groupby("release_date")}
    missing = []
    covered = 0
    known = 0
    decisions = pd.date_range("2011-06-09", "2026-11-26", freq="W-THU")
    for decision in decisions:
        dates = [d for d in releases if d <= decision]
        if not dates:
            missing.append([decision.date().isoformat(), "no release"])
            continue
        release_date = max(dates)
        group = releases[release_date]
        known += 1
        reasons = []
        if release_date <= decision - pd.Timedelta(days=7):
            reasons.append("no new release since prior Thursday")
        if len(group) < 2 or group.iloc[-1].observation_week - group.iloc[
            -2
        ].observation_week != pd.Timedelta(days=7):
            reasons.append("missing consecutive readings")
        if reasons:
            missing.append([decision.date().isoformat(), "; ".join(reasons)])
        else:
            covered += 1
    ordered = table.sort_values(["observation_week", "release_date"])
    first = ordered.groupby("observation_week").first()
    last = ordered.groupby("observation_week").last()
    counts = ordered.groupby("observation_week").size()
    changes = (last.nfci - first.nfci).abs()
    changed = changes[counts.gt(1) & changes.gt(1e-12)]
    return {
        "eval_start": "2011-06-13",
        "eval_end": "2026-12-04",
        "first_decision": "2011-06-09",
        "last_decision": "2026-11-26",
        "decision_count": len(decisions),
        "decisions_with_latest_reading": known,
        "decisions_meeting_registered_input_checks": covered,
        "failed_decisions": missing,
        "release_dates": len(releases),
        "rows": len(table),
        "observation_weeks": len(first),
        "weeks_seen_multiple_releases": int(counts.gt(1).sum()),
        "weeks_changed_first_to_last": len(changed),
        "mean_absolute_change_changed": float(changed.mean()) if len(changed) else None,
        "max_absolute_change_changed": float(changed.max()) if len(changed) else None,
        "max_change_week": changed.idxmax().date().isoformat() if len(changed) else None,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the measurements and hashes without network access."""
    args = build_parser().parse_args(argv)
    table = pd.read_csv(args.table, parse_dates=["release_date", "observation_week"])
    result = measure(table)
    result.update(
        {
            "provenance": binding(),
            "table_sha256": digest(args.table),
            "observations_sha256": digest(args.observations),
            "vintages_sha256": digest(args.vintage_dates),
        }
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
