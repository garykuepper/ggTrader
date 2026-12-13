"""Score the registered insider rule once, as a re-score of previously seen dates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

from ggTrader.data.bars import Bars, connect_readonly, load_bars
from ggTrader.data.core.index_constituents import normalize_yf_ticker
from ggTrader.data.membership import membership_source
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from insider_cluster_filed_time import scheduled_opens  # noqa: E402
from insider_price_coverage import ended_spans, spy_coverage  # noqa: E402

EVAL_START = "2015-01-02"
EVAL_END = "2024-12-31"
MEMBERSHIP = "db:4"
MEMBERSHIP_SHA = "0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5"
COVERAGE_SHA = "b55d151657d12ee13d0090b5c1fbc19fe9162f81030906b3e85a7bc655bff7af"
RELEASE = 1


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
        "--cash-distribution-evidence",
        type=Path,
        help="verified price factors and cash distributions for the exact combined bars",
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


def _cash_basis(
    bars: Bars, sessions: pd.DatetimeIndex, evidence: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require a reviewed, date-level conversion to prices excluding cash distributions."""
    expected = {
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "combined_bars_sha256": bars.provenance["bars_sha256"],
        "price_basis": "split_adjusted_excluding_cash_distributions",
        "distribution_coverage": "complete",
    }
    if any(evidence.get(key) != value for key, value in expected.items()):
        raise ValueError("Cash distribution evidence does not bind the registered tape and basis")
    if not evidence.get("sources") or not evidence.get("verification"):
        raise ValueError("Cash distribution evidence needs source locators and verification")
    if sorted(evidence.get("symbols", [])) != sorted(bars.symbols):
        raise ValueError("Cash distribution evidence does not cover the exact loaded symbols")
    factors = pd.DataFrame(evidence["price_factors"], dtype=float)
    factors.index = pd.to_datetime(factors.index, utc=True)
    if factors.index.has_duplicates or factors.columns.has_duplicates:
        raise ValueError("Duplicate price factor key")
    factors = factors.reindex(index=sessions, columns=bars.symbols)
    opens, closes = bars.open.reindex(sessions), bars.close.reindex(sessions)
    observed = opens.notna() | closes.notna()
    invalid = (factors.isna() | factors.le(0) | factors.abs().eq(float("inf"))) & observed
    if invalid.to_numpy().any():
        raise ValueError(f"Missing or invalid cash basis for {invalid.to_numpy().sum()} price rows")
    return opens * factors, closes * factors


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
        "provenance": {
            **binding(ROOT),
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
    if args.cash_distribution_evidence is None:
        return {
            **result,
            "status": "blocked_before_scoring",
            "failed_checks": [
                "Combined Yahoo OHLC is distribution-adjusted, so the stored prices cannot "
                "be used directly for cost basis with separate distribution cash.",
                "A verified price-basis conversion and complete dated cash distributions "
                "for both books were not available.",
            ],
            "performance": None,
        }
    evidence_path = args.cash_distribution_evidence
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    result["provenance"]["cash_distribution_evidence"] = file_record(evidence_path)
    return _score_verified(result, evidence, combined, sessions, events, clocks)


def _score_verified(
    result: dict[str, Any],
    evidence: dict[str, Any],
    combined: Bars,
    sessions: pd.DatetimeIndex,
    events: list[dict[str, Any]],
    clocks: list[pd.Timestamp],
) -> dict[str, Any]:
    """Use only verified price-basis and distribution inputs for the tax ledger."""
    from insider_score_book import Distribution, Entry, Market, score  # noqa: PLC0415

    sessions = sessions.tz_localize("UTC")
    try:
        opens, closes = _cash_basis(combined, sessions, evidence)
        actions = _cash_actions(evidence, sessions, combined.symbols)
    except (ValueError, KeyError, TypeError) as exc:
        return {
            **result,
            "status": "blocked_before_scoring",
            "failed_checks": [str(exc)],
            "performance": None,
        }
    market = Market(
        opens,
        closes,
        {symbol: pd.Timestamp(day, tz="UTC") for symbol, day in ended_spans(combined).items()},
        tuple(Distribution(*action) for action in actions),
    )
    entries = [
        Entry(
            pd.Timestamp(event["entry_day"], tz="UTC"),
            accepted,
            event["issuer_cik"],
            event["purchases"][-1]["accession"],
            event["purchases"][-1]["insider_cik"],
            event["purchases"][-1]["trade_date"],
            event["symbol"],
            pd.Timestamp(event["entry_open_utc"]),
        )
        for event, accepted in zip(events, clocks, strict=True)
    ]
    return {**result, "status": "scored", "performance": score(market, entries)}


def _cash_actions(
    evidence: dict[str, Any], sessions: pd.DatetimeIndex, symbols: list[str]
) -> list[tuple[str, pd.Timestamp, pd.Timestamp, float, bool]]:
    """Validate dated, tax-classified per-share income in the verified price units."""
    actions = []
    identities = set()
    for item in evidence["cash_distributions"]:
        symbol = item["symbol"]
        ex_day = pd.Timestamp(item["ex_day"], tz="UTC")
        pay_day = pd.Timestamp(item["pay_day"], tz="UTC")
        amount = float(item["per_share"])
        qualified = item["qualified"]
        identity = symbol, item["source_id"]
        if (
            symbol not in symbols
            or ex_day not in sessions
            or pd.isna(pay_day)
            or pay_day < ex_day
            or not isfinite(amount)
            or amount <= 0
            or type(qualified) is not bool
            or not item["source_id"]
            or identity in identities
        ):
            raise ValueError(f"Invalid or repeated cash distribution: {identity}")
        identities.add(identity)
        actions.append((symbol, ex_day, pay_day, amount, qualified))
    return actions


def main(argv: list[str] | None = None) -> int:
    """Write a single score or input-check record beside the report."""
    parser = build_parser()
    args = parser.parse_args(argv)
    folder = study_dir(__file__)
    target = args.out or folder / "_registered_score.json"
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    record = run_score(args, folder)
    write_json(target, record)
    if record["status"] != "scored":
        print(f"Input checks blocked scoring. Evidence saved at {target}.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
