"""Measure whether the registered entry and exit dates have usable daily prices."""

from __future__ import annotations

from collections import Counter
from datetime import date
from math import isfinite
from typing import Any

import pandas as pd
from insider_cluster_filed_time import (
    EASTERN,
    HOLD_SESSIONS,
    POSITION_CAP,
    Cluster,
    scheduled_opens,
)

from ggTrader.data.bars import Bars
from ggTrader.utils.json_safe import canonical_hash


def valid_price(frame: pd.DataFrame, day: pd.Timestamp, symbol: str) -> bool:
    """Require a finite, positive price at the exact session."""
    if symbol not in frame or day not in frame.index:
        return False
    price = float(frame.at[day, symbol])
    return isfinite(price) and price > 0


def ended_spans(bars: Bars) -> dict[str, date]:
    """Read the combined tape's ended-series markers, excluding ticker successors."""
    if bars.spans is None:
        return {}
    ended = bars.spans.loc[~bars.spans["has_successor"]]
    return {row.symbol: row.last_date for row in ended.itertuples(index=False)}


def spy_coverage(bars: Bars, sessions: pd.DatetimeIndex) -> dict[str, Any]:
    """Check exactly the same benchmark session dates for the open and the close."""
    sessions = sessions.tz_localize("UTC")
    return {
        "sessions": len(sessions),
        "dates_sha256": canonical_hash(list(sessions.strftime("%Y-%m-%d"))),
        "missing_open": sum(not valid_price(bars.open, day, "SPY") for day in sessions),
        "missing_close": sum(not valid_price(bars.close, day, "SPY") for day in sessions),
    }


def event_evidence(
    events: list[Cluster],
    schedule: pd.DataFrame,
    db: Bars,
    combined: Bars,
    end: date,
) -> list[dict[str, Any]]:
    """Resolve each scheduled entry against both tapes and retain event-level evidence."""
    opens = scheduled_opens(schedule, (event.trigger.accepted for event in events))
    end_days = ended_spans(combined)
    results = []
    session_opens = pd.DatetimeIndex(schedule["market_open"])
    for event, opening in zip(events, opens, strict=True):
        if opening is None:
            raise ValueError("Trading calendar needs more sessions after the evaluation window")
        entry_day = opening.tz_convert(EASTERN).date()
        entry_stamp = pd.Timestamp(entry_day, tz="UTC")
        exit_index = session_opens.get_loc(opening) + HOLD_SESSIONS - 1
        exit_day = schedule.index[exit_index].date()
        trigger = event.trigger
        symbol = trigger.symbol
        last_day = end_days.get(symbol)
        evidence = {
            "issuer_cik": trigger.issuer,
            "symbol": symbol,
            "public_day": event.day.isoformat(),
            "purchases": [
                {
                    "insider_cik": row.owner,
                    "trade_date": row.traded.isoformat(),
                    "accession": row.accession,
                    "filed": row.filed.isoformat(),
                    "accepted_utc": row.accepted.isoformat(),
                    "stored_plan_flag": row.plan,
                }
                for row in event
            ],
            "entry_open_utc": opening.isoformat(),
            "entry_day": entry_day.isoformat(),
            "scheduled_exit_day": exit_day.isoformat(),
            "trade_to_public_days": (event.day - trigger.traded).days,
            "trade_to_entry_days": (entry_day - trigger.traded).days,
            "public_to_entry_hours": (opening - trigger.accepted).total_seconds() / 3600,
            "db_has_close_series": symbol in db.close and bool(db.close[symbol].gt(0).any()),
            "db_entry_open": valid_price(db.open, entry_stamp, symbol),
            "combined_has_close_series": (
                symbol in combined.close and bool(combined.close[symbol].gt(0).any())
            ),
            "combined_entry_close": valid_price(combined.close, entry_stamp, symbol),
            "combined_entry_open": valid_price(combined.open, entry_stamp, symbol),
            "ended_day_no_successor": last_day.isoformat() if last_day else None,
        }
        results.append(evidence)
    _assign_slots(results, combined, end.isoformat())
    return results


def _assign_slots(events: list[dict[str, Any]], combined: Bars, end: str) -> None:
    """Count admissible positions using dates and price presence, without valuing positions."""
    active: dict[int, str] = {}
    for event in events:
        issuer = event["issuer_cik"]
        entry = event["entry_day"]
        planned = event["scheduled_exit_day"]
        active = {key: exit_day for key, exit_day in active.items() if exit_day >= entry}
        statuses = [
            (entry > end, "entry_after_window"),
            (planned > end, "hold_beyond_window"),
            (not event["combined_has_close_series"], "no_combined_series"),
            (not event["combined_entry_open"], "no_combined_entry_open"),
            (issuer in active, "issuer_already_held"),
            (len(active) >= POSITION_CAP, "position_cap"),
        ]
        reason = next((label for rejected, label in statuses if rejected), None)
        event["disposition"] = reason or "admitted"
        if reason:
            continue
        last = event["ended_day_no_successor"]
        exit_day = min(last, planned) if last and last >= entry else planned
        event["exit_day"] = exit_day
        event["exit_close_present"] = valid_price(
            combined.close, pd.Timestamp(exit_day, tz="UTC"), event["symbol"]
        )
        active[issuer] = exit_day


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Count annual event and price coverage and summarize all measured lags."""
    by_year: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()
    for event in events:
        counts = by_year.setdefault(event["public_day"][:4], Counter())
        counts["events"] += 1
        for field in (
            "db_has_close_series",
            "combined_has_close_series",
            "db_entry_open",
            "combined_entry_open",
            "combined_entry_close",
        ):
            counts[field] += int(event[field])
        counts["ended_names_events"] += int(event["ended_day_no_successor"] is not None)
        counts["ended_names_combined_series"] += int(
            bool(event["ended_day_no_successor"]) and event["combined_has_close_series"]
        )
        counts["ended_names_db_series"] += int(
            bool(event["ended_day_no_successor"]) and event["db_has_close_series"]
        )
        counts[event["disposition"]] += 1
        counts["admitted_missing_exit_close"] += int(event.get("exit_close_present") is False)
        counts["admitted_early_ended_exit"] += int(
            event.get("exit_day", event["scheduled_exit_day"]) < event["scheduled_exit_day"]
        )
    for counts in by_year.values():
        totals.update(counts)
    result = {
        "totals": dict(totals),
        "by_year": by_year,
        "entry_within_three_minutes_of_acceptance": sum(
            row["public_to_entry_hours"] <= 3 / 60 for row in events
        ),
    }
    result["gaps"] = {
        field: _quantiles([row[field] for row in events])
        for field in ("trade_to_public_days", "trade_to_entry_days", "public_to_entry_hours")
    }
    return result


def _quantiles(values: list[float]) -> dict[str, float]:
    """Summarize the observed lag distribution, preserving empty populations."""
    sample = pd.Series(values, dtype=float)
    return (
        {}
        if sample.empty
        else {
            "min": sample.min(),
            "median": sample.median(),
            "p90": sample.quantile(0.9),
            "max": sample.max(),
        }
    )
