"""Score the registered insider rule once, as a re-score of previously seen dates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ggTrader.data.bars import connect_readonly, load_bars
from ggTrader.data.core.index_constituents import normalize_yf_ticker
from ggTrader.data.membership import membership_source
from ggTrader.utils.binding import binding
from ggTrader.utils.json_safe import json_safe
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from insider_amended_inputs import (  # noqa: E402
    EVAL_END,
    EVAL_START,
    MEMBERSHIP_SHA256,
    MINIMUM_VERIFIED,
    SpyInputs,
    VerifiedStockInputs,
    _publish_verification,
    stock_coverage,
    verified_stock_inputs,
    verify_spy,
)
from insider_cluster_filed_time import scheduled_opens  # noqa: E402
from insider_price_coverage import ended_spans, spy_coverage  # noqa: E402

MEMBERSHIP = "db:4"
MEMBERSHIP_SHA = MEMBERSHIP_SHA256
COVERAGE_SHA = "b55d151657d12ee13d0090b5c1fbc19fe9162f81030906b3e85a7bc655bff7af"
RELEASE = 1
A23_ANCHOR = ROOT / "data/external/a23_inputs/SPY.csv"


def build_parser() -> argparse.ArgumentParser:
    """Pin the registered window and the named data vintages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", required=True, choices=(EVAL_START,))
    parser.add_argument("--eval-end", required=True, choices=(EVAL_END,))
    parser.add_argument("--membership", choices=(MEMBERSHIP,), default=MEMBERSHIP)
    parser.add_argument(
        "--expect-membership-sha", choices=(MEMBERSHIP_SHA,), default=MEMBERSHIP_SHA
    )
    parser.add_argument("--release-id", type=int, choices=(RELEASE,), default=RELEASE)
    parser.add_argument("--dead-stock-loss", type=float, choices=(1.0,), default=1.0)
    parser.add_argument(
        "--spy-distributions", type=Path, required=True, help="pinned State Street workbook"
    )
    parser.add_argument(
        "--cash-distribution-evidence",
        type=Path,
        help="independent corporate action evidence for the registered stock holdings",
    )
    parser.add_argument("--spin-offs", type=Path, help="sourced stock spin-off accounting bundle")
    parser.add_argument(
        "--preflight-only", action="store_true", help="check inputs without scoring"
    )
    parser.add_argument("--out", type=Path, help="new output JSON path")
    return parser


def _historical_price_schema(symbols: list[str]) -> dict[str, Any]:
    """Measure the available price basis and inspect distribution table names read-only."""
    conn = connect_readonly()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema || '.' || table_name,
                       string_agg(column_name, ', ' ORDER BY ordinal_position)
                FROM information_schema.columns
                WHERE (table_schema, table_name) IN (
                    ('market', 'prices_daily_sources'), ('public', 'ohlcv'),
                    ('kaggle_crsp', 'daily'))
                GROUP BY table_schema, table_name ORDER BY table_schema, table_name
                """
            )
            schemas = dict(cur.fetchall())
            cur.execute(
                """
                SELECT count(*), count(raw_open), count(raw_close), count(adj_open),
                       count(adj_close), count(DISTINCT symbol)
                FROM market.prices_daily_sources
                WHERE source = 'yahoo' AND symbol = ANY(%s) AND date BETWEEN %s AND %s
                """,
                (symbols, EVAL_START, EVAL_END),
            )
            counts = dict(
                zip(
                    ("rows", "raw_open", "raw_close", "adj_open", "adj_close", "symbols"),
                    cur.fetchone(),
                    strict=True,
                )
            )
            cur.execute(
                """
                SELECT table_schema || '.' || table_name
                FROM information_schema.tables
                WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
                  AND table_name ~* '(dividend|distribution|corporate_action|split)'
                  AND table_name !~ '^_hyper_'
                ORDER BY table_schema, table_name
                """
            )
            actions = [row[0] for row in cur.fetchall()]
    finally:
        conn.close()
    return {"schemas": schemas, "yahoo_observations": counts, "action_table_names": actions}


def run_score(args: argparse.Namespace, folder: Path) -> dict[str, Any]:
    """Check the registered data before allowing the single taxable historical comparison."""
    from pandas_market_calendars import get_calendar  # noqa: PLC0415 - only after parsing

    coverage_path = folder / "_event_coverage.json"
    coverage_record = file_record(coverage_path)
    if coverage_record["sha256"] != COVERAGE_SHA:
        raise ValueError("Registered coverage JSON fingerprint differs")
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    events = coverage["events"]
    start, end = date.fromisoformat(args.eval_start), date.fromisoformat(args.eval_end)
    membership = membership_source(args.membership, root=ROOT)
    proof = membership.provenance()
    if proof["membership_sha256"] != args.expect_membership_sha:
        raise ValueError("Registered membership fingerprint differs")
    schedule = get_calendar("NYSE").schedule(start, end + timedelta(days=10))
    sessions = schedule.loc[: args.eval_end].index
    clocks = [pd.Timestamp(event["purchases"][-1]["accepted_utc"]) for event in events]
    openings = scheduled_opens(schedule, clocks)
    members_by_date: dict[date, set[str]] = {}
    for event, opening in zip(events, openings, strict=True):
        if opening != pd.Timestamp(event["entry_open_utc"]):
            raise ValueError("Registered entry session differs from the NYSE calendar")
        public_day = date.fromisoformat(event["public_day"])
        if public_day not in members_by_date:
            members_by_date[public_day] = {
                normalize_yf_ticker(ticker) for ticker in membership.members_asof(public_day)
            }
        if event["symbol"] not in members_by_date[public_day]:
            raise ValueError("Registered filing ticker is missing from pinned membership")
    symbols = sorted({"SPY", *(event["symbol"] for event in events)})
    schema = _historical_price_schema(symbols)
    combined = load_bars(
        symbols, start=start, end=end, source="combined", release_id=args.release_id
    )
    if combined.provenance["drift"] or combined.provenance["crsp_end"] != args.eval_end:
        raise ValueError("Combined tape drifted or did not match the registered CRSP cutoff")
    prior_tape = coverage["provenance"]["prices"]["combined"]
    if combined.provenance["bars_sha256"] != prior_tape["bars_sha256"]:
        raise ValueError("Combined prices no longer match the registered coverage input")
    benchmark = spy_coverage(combined, sessions)
    if benchmark["missing_open"] or benchmark["missing_close"]:
        raise ValueError("SPY does not cover the exact registered trading sessions")
    if benchmark.get("dates_sha256") != coverage["spy_coverage"]["combined"]["dates_sha256"]:
        raise ValueError("SPY sessions no longer match the registered coverage input")
    if combined.flags is None:
        raise ValueError("Combined prices are missing per-observation source flags")
    possible = [event for event in events if event["disposition"] == "admitted"]
    diagnostic = stock_coverage(combined, possible, args.release_id, schema["yahoo_observations"])
    near = [
        {
            "symbol": event["symbol"],
            "day": event["entry_day"],
            "lag_seconds": round(3600 * event["public_to_entry_hours"]),
        }
        for event in possible
        if 0 < event["public_to_entry_hours"] <= 0.5
    ]
    result = {
        "study": "insider-cluster-filed-time",
        "comparison": "re-score on dates seen by the July 2026 study",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "dead_stock_loss": args.dead_stock_loss,
        "owner_approved_amendment": "2026-12-13",
        "preflight_only": args.preflight_only,
        "scoring_runs": 0,
        "all_cash_distribution_tax_rate": 0.20,
        "provenance": {
            **binding(ROOT),
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            **proof,
            "coverage_record_sha256": coverage_record["sha256"],
            "combined": combined.provenance,
        },
        "input_checks": {
            "price_schema": schema,
            "combined_rows_by_source": dict(Counter(combined.flags["source"])),
            "benchmark_rows_by_source": dict(
                Counter(combined.flags.xs("SPY", level="symbol")["source"])
            ),
            "benchmark_calendar": benchmark,
            "combined_only_stock_diagnostic": diagnostic,
            "price_symbols_requested": len(symbols),
            "price_symbols_loaded": len(combined.symbols),
            "clusters": len(events),
            "clusters_with_unverifiable_trading_plan_flag": coverage[
                "events_relying_on_null_or_pre_checkbox_flag"
            ],
            "coverage_possible_entries_before_funding": len(possible),
            "coverage_possible_symbols_before_funding": len({row["symbol"] for row in possible}),
            "coverage_dispositions": coverage["event_coverage"]["totals"],
            "coverage_near_open_possible_entries": near,
            "coverage_near_open_possible_share": len(near) / len(possible),
        },
    }
    failures = []
    last_days = ended_spans(combined)
    try:
        verified = verified_stock_inputs(
            folder,
            possible,
            sessions.tz_localize("UTC"),
            last_days,
            args.cash_distribution_evidence,
            args.spin_offs,
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        result["input_checks"]["verified_stock_inputs"] = {"passed": False, "error": str(exc)}
        failures.append(f"Stock evidence verification failed: {exc}")
    else:
        checks = verified.evidence
        result["input_checks"]["verified_stock_inputs"] = checks
        if checks["verified_execution_price_pairs"] < MINIMUM_VERIFIED:
            failures.append(
                f"Only {checks['verified_execution_price_pairs']} of {checks['possible_entries']} "
                f"entries have verified execution prices. At least {MINIMUM_VERIFIED} are required."
            )
        if checks["unresolved_exits"]:
            failures.append(f"{checks['unresolved_exits']} verified opens have no verified exit.")
        if checks["action_bundle_error"]:
            failures.append(f"Stock action evidence failed: {checks['action_bundle_error']}")
        if spin_off_error := checks.get("spin_off_bundle_error"):
            failures.append(f"Stock spin-off evidence failed: {spin_off_error}")
        if checks["unverified_holding_action_coverage"]:
            failures.append(
                f"{checks['unverified_holding_action_coverage']} price-verified holdings have "
                "unresolved accounting checks."
            )
    try:
        spy = verify_spy(combined, sessions.tz_localize("UTC"), args.spy_distributions, A23_ANCHOR)
    except (OSError, ValueError) as exc:
        result["input_checks"]["spy_reconstruction"] = {"passed": False, "error": str(exc)}
        failures.append(f"SPY source verification failed: {exc}")
    else:
        result["input_checks"]["spy_reconstruction"] = spy.evidence
        if not spy.evidence["passed"]:
            failures.append("Rebuilt SPY closes exceed the one-cent A23 reconciliation tolerance.")
    if failures or args.preflight_only:
        return {
            **result,
            "status": "blocked_before_scoring" if failures else "preflight_passed",
            "failed_checks": failures,
            "performance": None,
        }
    return _score_verified(result, verified, possible, last_days, spy)


def _score_verified(
    result: dict[str, Any],
    verified: VerifiedStockInputs,
    events: list[dict[str, Any]],
    ended: dict[str, date],
    spy: SpyInputs,
) -> dict[str, Any]:
    """Dispatch the registered entries with corroborated as-traded prices and payouts."""
    from insider_score_book import Distribution, Entry, Market, score  # noqa: PLC0415

    opens = verified.opens.assign(SPY=spy.prices["open"])
    closes = verified.closes.assign(SPY=spy.prices["close"])
    actions = [
        (
            action["symbol"],
            pd.Timestamp(action["ex_day"], tz="UTC"),
            pd.Timestamp(action["pay_day"], tz="UTC"),
            action["per_share"],
            True,
        )
        for action in verified.distributions
    ]
    spy_actions = [
        (
            "SPY",
            pd.Timestamp(row["ex_date"], tz="UTC"),
            pd.Timestamp(row["pay_date"], tz="UTC"),
            float(row["dividend"]),
            True,
        )
        for row in spy.payouts
    ]
    market = Market(
        opens,
        closes,
        {symbol: pd.Timestamp(day, tz="UTC") for symbol, day in ended.items()},
        tuple(Distribution(*action) for action in [*actions, *spy_actions]),
        spin_offs=verified.spin_offs,
    )
    identities = {
        (row["issuer_cik"], row["filing_accession"], row["entry_day"]) for row in verified.rows
    }
    entries = [
        Entry(
            pd.Timestamp(event["entry_day"], tz="UTC"),
            pd.Timestamp(event["purchases"][-1]["accepted_utc"]),
            event["issuer_cik"],
            event["purchases"][-1]["accession"],
            event["purchases"][-1]["insider_cik"],
            event["purchases"][-1]["trade_date"],
            event["symbol"],
            pd.Timestamp(event["entry_open_utc"]),
        )
        for event in events
        if (event["issuer_cik"], event["purchases"][-1]["accession"], event["entry_day"])
        in identities
    ]
    return {**result, "status": "scored", "scoring_runs": 1, "performance": score(market, entries)}


def main(argv: list[str] | None = None) -> int:
    """Write a single score or input-check record beside the report."""
    parser = build_parser()
    args = parser.parse_args(argv)
    folder = study_dir(__file__)
    default_name = (
        "_scoring_input_preflight.json" if args.preflight_only else "_registered_score.json"
    )
    target = args.out or folder / default_name
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    record = run_score(args, folder)
    _publish_verification(target, json_safe(record))
    if record["status"] == "blocked_before_scoring":
        print(f"Input checks blocked scoring. Evidence saved at {target}.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
