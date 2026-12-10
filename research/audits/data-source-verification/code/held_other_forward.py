"""Read the forward collector's session coverage and compare sampled bars with Yahoo."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from pandas_market_calendars import get_calendar

FORWARD_COLUMNS = {
    "forward.loads": ("load_id", "day", "source", "created_at"),
    "forward.listing_snapshots": ("day",),
    "forward.daily_bars": (
        "day",
        "load_id",
        "symbol",
        "feed",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ),
    "forward.gaps": ("day",),
    "forward.shares_outstanding": ("day",),
    "forward.symbol_status": ("last_seen",),
}
DAILY_SOURCE = "nasdaq+alpaca-sip"
COLLECTOR_WAIT = timedelta(minutes=15)
# The checked-in timer starts at 14:00 Pacific, allows a minute of scheduling
# drift, and gives the collector 30 minutes to finish.
COLLECTOR_DEADLINE = time(14, 31)
PACIFIC = ZoneInfo("America/Los_Angeles")
YAHOO_BARS_PER_DAY = 5
BAR_FIELDS = ("open", "high", "low", "close", "volume")


def expected_trading_days(start: date, end: date, holidays: Sequence[date]) -> list[date]:
    """List weekdays in an inclusive window, skipping the supplied closures."""
    closed = set(holidays)
    days = (start + timedelta(days=step) for step in range((end - start).days + 1))
    return [day for day in days if day.weekday() < 5 and day not in closed]


def _settled_sessions(since: date, as_of: datetime) -> list[date]:
    if as_of.tzinfo is None:
        raise ValueError("Collection audit time needs a timezone")
    if since > as_of.date():
        return []
    schedule = get_calendar("NYSE").schedule(start_date=since, end_date=as_of.date())
    ready = {
        stamp.date()
        for stamp, close in schedule["market_close"].items()
        if close + COLLECTOR_WAIT <= as_of
        and datetime.combine(stamp.date(), COLLECTOR_DEADLINE, tzinfo=PACIFIC) <= as_of
    }
    closed = set(expected_trading_days(since, as_of.date(), ())) - ready
    return expected_trading_days(since, as_of.date(), sorted(closed))


def forward_collection_report(
    conn: Any, since: date, *, as_of: datetime | None = None
) -> dict[str, Any]:
    """Count eligible runs and row types after the daily collection deadline."""
    audit_time = as_of or datetime.now(UTC)
    expected = _settled_sessions(since, audit_time)
    relations = tuple(FORWARD_COLUMNS)
    keys = [table.split(".")[1] for table in relations]
    per_day = {day.isoformat(): dict.fromkeys(keys, 0) for day in expected}
    same_day = set()
    catchup = set()
    runs_by_source: dict[str, int] = {}
    first_capture_by_day: dict[str, datetime] = {}
    if expected:
        bounds = (since, expected[-1])
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT day, source, count(*), min(created_at) FROM forward.loads "
                "WHERE day BETWEEN %s AND %s GROUP BY day, source ORDER BY day, source",
                bounds,
            )
            for day, source, count, captured_at in cursor.fetchall():
                label = day.isoformat()
                per_day.setdefault(label, dict.fromkeys(keys, 0))["loads"] += count
                runs_by_source[source] = runs_by_source.get(source, 0) + count
                if source == DAILY_SOURCE:
                    same_day.add(label)
                elif source.startswith(f"{DAILY_SOURCE}:catchup-from:"):
                    catchup.add(label)
                if captured_at is not None and (label in same_day or label in catchup):
                    if source == DAILY_SOURCE or source.startswith(f"{DAILY_SOURCE}:catchup-from:"):
                        first_capture_by_day[label] = min(
                            captured_at, first_capture_by_day.get(label, captured_at)
                        )
            for relation, key in zip(relations[1:], keys[1:], strict=True):
                column = "last_seen" if key == "symbol_status" else "day"
                cursor.execute(
                    f"SELECT {column}, count(*) FROM {relation} "
                    f"WHERE {column} BETWEEN %s AND %s GROUP BY {column} ORDER BY {column}",
                    bounds,
                )
                for day, count in cursor.fetchall():
                    per_day.setdefault(day.isoformat(), dict.fromkeys(keys, 0))[key] += count
    sessions = [day.isoformat() for day in expected]
    collected = same_day | catchup
    return {
        "since": since.isoformat(),
        "as_of": audit_time.isoformat(),
        "calendar": "pandas_market_calendars NYSE, as used by scripts/forward_collect.py",
        "minutes_after_close": int(COLLECTOR_WAIT.total_seconds() / 60),
        "collection_deadline_pacific": COLLECTOR_DEADLINE.isoformat(timespec="minutes"),
        "schedule_source": "scripts/systemd/ggtrader-forward-collect.{timer,service}",
        "expected_days": sessions,
        "days_collected": sorted(collected),
        "same_day_listing_days": sorted(same_day),
        "catchup_days": sorted(catchup),
        "missed_expected_days": [day for day in sessions if day not in collected],
        "days_with_bars": sorted(day for day in per_day if per_day[day]["daily_bars"]),
        "runs": sum(runs_by_source.values()),
        "runs_by_source": runs_by_source,
        "first_daily_capture_by_day": first_capture_by_day,
        "per_day": dict(sorted(per_day.items())),
    }


def _rate_limited(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        getattr(exc, "code", None) == 429
        or getattr(getattr(exc, "response", None), "status_code", None) == 429
        or "ratelimit" in type(exc).__name__.lower()
        or "rate limit" in message
        or "too many requests" in message
    )


def _sample(conn: Any, days: Sequence[date]) -> list[tuple[Any, ...]]:
    if not days:
        return []
    with conn.cursor() as cursor:
        cursor.execute(
            """
            WITH latest AS (
                SELECT DISTINCT ON (day, symbol)
                    day, symbol, open, high, low, close, volume, load_id
                FROM forward.daily_bars
                WHERE day = ANY(%s) AND feed = 'sip'
                ORDER BY day, symbol, load_id DESC
            ), ranked AS (
                SELECT *, row_number() OVER (
                    PARTITION BY day ORDER BY volume * close DESC, symbol
                ) AS rank FROM latest
            )
            SELECT day, symbol, open, high, low, close, volume, load_id
            FROM ranked WHERE rank <= %s ORDER BY symbol, day
            """,
            (sorted(set(days)), YAHOO_BARS_PER_DAY),
        )
        return cursor.fetchall()


def _comparable_bar(values: Sequence[Any]) -> dict[str, float]:
    bar = dict(zip(BAR_FIELDS, map(float, values), strict=True))
    if any(
        not math.isfinite(value) or (value < 0 if field == "volume" else value <= 0)
        for field, value in bar.items()
    ):
        raise ValueError("invalid OHLCV")
    return bar


def yahoo_comparison(conn: Any, days: Sequence[date]) -> dict[str, Any]:
    """Compare each sampled SIP bar with Yahoo's unadjusted daily OHLC and volume."""
    import yfinance as yf

    grouped: dict[str, list[tuple[Any, ...]]] = {}
    for day, symbol, *values in _sample(conn, days):
        grouped.setdefault(symbol, []).append((day, *values))
    observations: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    attempted: list[str] = []
    stopped = False
    for symbol, rows in grouped.items():
        dates = [row[0] for row in rows]
        attempted.append(symbol)
        try:
            # Yahoo uses hyphens for share-class separators such as BRK-B.
            yahoo = yf.Ticker(symbol.replace(".", "-")).history(
                start=min(dates),
                end=max(dates) + timedelta(days=1),
                interval="1d",
                auto_adjust=False,
                raise_errors=True,
                timeout=10,
            )
            yahoo.index = [stamp.date() for stamp in yahoo.index]
        except Exception as exc:
            failures.append({"symbol": symbol, "days": dates, "error": type(exc).__name__})
            stopped = _rate_limited(exc)
            if stopped:
                break
            continue
        for day, *values, load_id in rows:
            if day not in yahoo.index:
                failures.append({"symbol": symbol, "days": [day], "error": "missing session"})
                continue
            try:
                sip = _comparable_bar(values)
                quote = _comparable_bar(
                    [yahoo.loc[day, field.capitalize()] for field in BAR_FIELDS]
                )
            except (KeyError, TypeError, ValueError):
                failures.append({"symbol": symbol, "days": [day], "error": "invalid bar"})
                continue
            differences = {field: sip[field] - quote[field] for field in BAR_FIELDS}
            observations.append(
                {
                    "day": day,
                    "symbol": symbol,
                    "forward_load_id": load_id,
                    "sip": sip,
                    "yahoo": quote,
                    "difference": differences,
                    "close_difference_pct": 100 * differences["close"] / quote["close"],
                }
            )
    gaps = [abs(row["close_difference_pct"]) for row in observations]
    summary = (
        {
            "compared": len(gaps),
            "median_absolute_close_difference_pct": median(gaps),
            "max_absolute_close_difference_pct": max(gaps),
            "identical_close": sum(gap < 0.000001 for gap in gaps),
        }
        if gaps
        else {}
    )
    return {
        "days": sorted(set(days)),
        "limit_per_day": YAHOO_BARS_PER_DAY,
        "selection": "largest SIP daily volume times close; latest load per symbol/day",
        "selected_pairs": sum(map(len, grouped.values())),
        "selected_symbols": list(grouped),
        "attempted_symbols": attempted,
        "unattempted_symbols": [symbol for symbol in grouped if symbol not in attempted],
        "rate_limited": stopped,
        "failures": failures,
        "observations": observations,
        "summary": summary,
    }


def forward_vs_yahoo(conn: Any, days: Sequence[date]) -> dict[str, float]:
    """Return the matched close-price statistics for the bounded forward sample."""
    return yahoo_comparison(conn, days)["summary"]
