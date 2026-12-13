"""Check the registered B12 score inputs without trading or scoring returns."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from ggTrader.data.bars import Bars, load_bars
from ggTrader.lab.etf_provider_contract import parse_ssga_distributions_xlsx
from ggTrader.utils.binding import binding
from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from vintages import COLUMNS  # noqa: E402

EVAL_START = date(2011, 6, 13)
EVAL_END = date(2026, 12, 4)
SYMBOL = "SPY"
FULL_WEIGHT = 1.0
TRIMMED_WEIGHT = 0.75
APPROVED_CARRY = frozenset(
    {date(2012, 11, 1), date(2020, 1, 2), date(2022, 12, 22), date(2022, 12, 29)}
)


@dataclass(frozen=True)
class Decision:
    """Record the dated input, its next-week open, and the resulting SPY target."""

    cutoff: pd.Timestamp
    fill_session: pd.Timestamp
    release: pd.Timestamp
    target: float
    carried: bool = False


def weekly_decisions(
    table: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    carry_dates: frozenset[date] = APPROVED_CARRY,
) -> list[Decision]:
    """Select each Thursday's own vintage and map the target to the next week's open."""
    if sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Expected nonempty, ordered and unique exchange sessions")
    if (
        table[COLUMNS].isna().any().any()
        or table.duplicated(COLUMNS[:2]).any()
        or table["observation_week"].dt.day_of_week.ne(4).any()
        or table["observation_week"].gt(table["release_date"]).any()
        or not np.isfinite(table["nfci"]).all()
    ):
        raise ValueError("Invalid NFCI vintage dates, duplicate keys or readings")

    weeks = sessions.to_period("W-SUN").start_time
    first_opens = sessions[~weeks.duplicated()]
    cutoffs = weeks.unique() - pd.Timedelta(days=4)
    releases = (
        table.sort_values(COLUMNS[:2])
        .groupby("release_date", sort=True)
        .tail(2)
        .groupby("release_date", sort=True)
        .agg(weeks=("observation_week", list), values=("nfci", list))
    )
    decisions = []
    target = FULL_WEIGHT
    week = pd.Timedelta(days=7)
    for cutoff, fill_session in zip(cutoffs, first_opens, strict=True):
        position = releases.index.searchsorted(cutoff, side="right") - 1
        if position < 0:
            raise ValueError(f"{cutoff.date()}: no NFCI release by the cutoff")

        release = releases.index[position]
        older_weeks, values = releases.iloc[position]
        if len(older_weeks) != 2 or older_weeks[1] - older_weeks[0] != week:
            raise ValueError(f"{cutoff.date()}: missing consecutive NFCI readings")
        carried = release <= cutoff - week
        if carried and cutoff.date() not in carry_dates:
            raise ValueError(f"{cutoff.date()}: unapproved week without a new NFCI release")

        if not carried:
            previous, latest = values
            if latest <= 0 or latest < previous:
                target = FULL_WEIGHT
            elif latest > previous:
                target = TRIMMED_WEIGHT
        decisions.append(Decision(cutoff, fill_session, release, target, carried))
    return decisions


def price_coverage(bars: Bars, sessions: pd.DatetimeIndex) -> dict[str, Any]:
    """Count exact regular-session coverage and reject unusable open or close rows."""
    prices = pd.DataFrame(
        {
            field: bars.frame(field).get(SYMBOL, pd.Series(dtype=float))
            for field in ("open", "close")
        }
    )
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    missing = sessions.difference(prices.index)
    extra = prices.index.difference(sessions)
    invalid = prices.index[~(np.isfinite(prices) & prices.gt(0)).all(axis=1)]
    return {
        "source": "public.ohlcv via load_bars(source='db')",
        "venue": "yfinance",
        "interval": "1d",
        "bars_sha256": bars.provenance["bars_sha256"],
        "expected_sessions": len(sessions),
        "observed_bars": len(prices),
        "missing_sessions": _iso_dates(missing),
        "unexpected_sessions": _iso_dates(extra),
        "invalid_open_or_close": _iso_dates(invalid),
    }


def _iso_dates(dates: pd.DatetimeIndex) -> list[str]:
    """Render exchange dates or missing dates for the evidence JSON."""
    return dates.strftime("%Y-%m-%d").tolist()


def _reference_comparison(bars: Bars, path: Path, first: date) -> dict[str, str | float | None]:
    """Measure one beginning-date close against the study's saved raw-price reference."""
    data = path.read_bytes()
    reference = pd.read_csv(path, index_col="date")
    saved = float(reference.at[first.isoformat(), "Close"])
    loaded = bars.close.get(SYMBOL, pd.Series(dtype=float)).get(pd.Timestamp(first, tz="UTC"))
    observed = float(loaded) if loaded is not None and np.isfinite(loaded) else None
    return {
        "session": first.isoformat(),
        "reference_sha256": sha256(data).hexdigest(),
        "reference_close": saved,
        "database_close": observed,
        "database_minus_reference": observed - saved if observed is not None else None,
    }


def _issuer_coverage(path: Path, start: date, end: date) -> dict[str, Any]:
    """Read payout terms; these rows lack qualified-dividend classifications and split evidence."""
    data = path.read_bytes()
    rows = parse_ssga_distributions_xlsx(data, start=start, end=end)
    return {
        "source": "State Street historical distribution workbook, dividend sheet",
        "sha256": sha256(data).hexdigest(),
        "distribution_count": len(rows),
        "ex_dates_without_qualified_breakdown_in_workbook": sorted(row["ex_date"] for row in rows),
        "cross_year_payments": sum(row["ex_date"][:4] != row["pay_date"][:4] for row in rows),
        "first_ex_date": min((row["ex_date"] for row in rows), default=None),
        "last_ex_date": max((row["ex_date"] for row in rows), default=None),
        "last_pay_date": max((row["pay_date"] for row in rows), default=None),
        "split_coverage_verified": False,
    }


def build_parser() -> argparse.ArgumentParser:
    """Require pinned dates and local SPY evidence paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", type=date.fromisoformat, required=True)
    parser.add_argument("--eval-end", type=date.fromisoformat, required=True)
    parser.add_argument("--issuer-distributions", type=Path, required=True)
    parser.add_argument("--reference-prices", type=Path, required=True, help="saved raw SPY CSV")
    parser.add_argument("--out", type=Path, required=True, help="new input-check JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Record the known input gaps; leave the registered score unrun."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.eval_start, args.eval_end) != (EVAL_START, EVAL_END):
        parser.error(f"B12 requires --eval-start {EVAL_START} --eval-end {EVAL_END}")
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")

    directory = study_dir(__file__)
    table_path = directory / "_nfci_vintage_table.csv"
    archive_hash = sha256(table_path.read_bytes()).hexdigest()
    audit = json.loads((directory / "_nfci_input_audit.json").read_text(encoding="utf-8"))
    if archive_hash != audit["table_sha256"]:
        parser.error("NFCI archive does not match the checked vintage table")
    table = pd.read_csv(table_path, parse_dates=COLUMNS[:2])
    sessions = mcal.get_calendar("NYSE").valid_days(EVAL_START, EVAL_END).tz_localize(None)
    decisions = weekly_decisions(table, sessions)
    carried = [item.cutoff.date().isoformat() for item in decisions if item.carried]
    bars = load_bars([SYMBOL], start=EVAL_START, end=EVAL_END, source="db")
    result = {
        "status": "blocked_unscored",
        "scoring_runs": 0,
        "eval_start": EVAL_START.isoformat(),
        "eval_end": EVAL_END.isoformat(),
        "nfci": {
            "table_sha256": archive_hash,
            "decision_count": len(decisions),
            "first_decision": decisions[0].cutoff.date().isoformat(),
            "first_fill_session": decisions[0].fill_session.date().isoformat(),
            "last_decision": decisions[-1].cutoff.date().isoformat(),
            "fresh_release_count": len(decisions) - len(carried),
            "carry_forward_dates": carried,
        },
        "spy_prices": price_coverage(bars, sessions),
        "first_close_check": _reference_comparison(bars, args.reference_prices, EVAL_START),
        "spy_distributions": _issuer_coverage(args.issuer_distributions, EVAL_START, EVAL_END),
        "provenance": binding(),
    }
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"B12 remains unscored. Input checks written to {args.out}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
