"""Compare matched observations and check dates and stock identities."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

MIN_DATED_EVENTS = 5


@dataclass(frozen=True)
class DeadStockProbe:
    """Names and historical tickers used to identify a company."""

    name: str
    tickers: tuple[str, ...]
    name_patterns: tuple[str, ...]
    exit_years: tuple[int, ...]


DEAD_STOCK_PROBES = (
    DeadStockProbe("Lehman", ("LEH",), ("lehman",), (2008,)),
    DeadStockProbe("Enron", ("ENE", "ENRNQ"), ("enron",), (2001, 2002)),
    DeadStockProbe("Bear Stearns", ("BSC",), ("bear stearns",), (2008,)),
    DeadStockProbe("Wyeth", ("WYE",), ("wyeth",), (2009,)),
    DeadStockProbe("WorldCom", ("WCOM", "WCOEQ", "MCIP"), ("worldcom", "mci inc"), (2002, 2006)),
    DeadStockProbe("Merrill", ("MER",), ("merrill lynch",), (2008, 2009)),
    DeadStockProbe("Washington Mutual", ("WM", "WAMUQ"), ("washington mut",), (2008,)),
    DeadStockProbe("RadioShack", ("RSH", "RSHC", "RSHCQ"), ("radioshack", "radio shack"), (2015,)),
    DeadStockProbe("Bed Bath & Beyond", ("BBBY", "BBBYQ"), ("bed bath",), (2023,)),
    DeadStockProbe("SVB", ("SIVB", "SIVBQ"), ("svb financial", "silicon valley bank"), (2023,)),
    DeadStockProbe("First Republic", ("FRC", "FRCB"), ("first republic bank",), (2023,)),
)


def compare_series(a: pd.Series, b: pd.Series, *, tolerance: float) -> dict[str, Any]:
    """Measure agreement across shared labels with finite values."""
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Cannot compare series with duplicate dates")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    compared = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").sort_index()
    compared = compared.loc[np.isfinite(compared).all(axis=1)]
    error = (compared["a"] - compared["b"]).abs()
    mismatch = error.index[error > tolerance]
    first = mismatch[0] if len(mismatch) else None
    if isinstance(first, pd.Timestamp):
        first = first.date()
    return {
        "n_shared": len(error),
        "max_abs_diff": float(error.max()) if len(error) else None,
        "share_within_tol": float((error <= tolerance).mean()) if len(error) else None,
        "first_mismatch_date": str(first) if first is not None else None,
        "first_shared_date": str(error.index[0]) if len(error) else None,
        "last_shared_date": str(error.index[-1]) if len(error) else None,
    }


def _date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def probe_presence(symbols: Mapping[str, tuple[str, str]], probe: DeadStockProbe) -> bool:
    """Check observed ended records, using the company name when supplied."""
    for ticker, (name, last_label) in symbols.items():
        last_date = _date(last_label)
        if last_date is None or last_date.year not in probe.exit_years:
            continue
        if name.strip():
            if any(pattern in name.casefold() for pattern in probe.name_patterns):
                return True
        elif ticker.upper() in probe.tickers:
            return True
    return False


def validate_pit_table(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Require evidence, a match judgment and five distinct event dates per source."""
    problems = []
    dates: dict[str, set[date]] = defaultdict(set)
    for row in rows:
        source = row.get("source_id", "").strip()
        if not source:
            problems.append("missing source ID")
            continue
        source_dates = dates[source]
        observed = _date(row.get("event_date", ""))
        if observed is None:
            problems.append(f"{source}: invalid event date")
        elif row.get("evidence", "").startswith(("https://", "http://")) and row.get("matches") in {
            "yes",
            "no",
        }:
            source_dates.add(observed)
        if not row.get("evidence", "").startswith(("https://", "http://")):
            problems.append(f"{source}: missing evidence URL")
        if row.get("matches") not in {"yes", "no"}:
            problems.append(f"{source}: invalid match judgment")
    problems.extend(
        f"{source}: fewer than five sourced event dates"
        for source, events in sorted(dates.items())
        if len(events) < MIN_DATED_EVENTS
    )
    return problems
