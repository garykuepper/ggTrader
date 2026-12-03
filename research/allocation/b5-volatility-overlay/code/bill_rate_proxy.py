"""Synthetic bill-rate conversion and Eastern calendar accrual."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import expm1, isfinite, log1p
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Quote:
    """An observation with an evidenced release instant and revision identity."""

    observation: date
    available: datetime
    revision: str
    percent: float


def daily_factor(percent: float) -> float:
    """Interpolate the 90-day discount quote into a daily gross factor."""
    if not isfinite(percent) or percent >= 400:
        raise ValueError("Discount quote must be finite and imply a positive price")
    return 1 + expm1(-log1p(-percent / 400) / 90)


def select_quote(records: list[Quote], day: date, max_age_days: int) -> Quote:
    """Select the latest eligible observation and its latest released revision."""
    if not isinstance(max_age_days, int) or isinstance(max_age_days, bool) or max_age_days < 0:
        raise ValueError("Maximum age must be a nonnegative number of calendar days")
    cutoff = datetime.combine(day, time.min, EASTERN).astimezone(UTC)
    identities: dict[tuple[date, str], Quote] = {}
    releases: dict[tuple[date, datetime], Quote] = {}
    eligible = []
    for record in records:
        if record.available.tzinfo is None or record.available.utcoffset() is None:
            raise ValueError("Quote availability must have a timezone")
        available = record.available.astimezone(UTC)
        if record.observation > record.available.astimezone(EASTERN).date() or not record.revision:
            raise ValueError("Invalid observation date or revision identity")
        daily_factor(record.percent)
        identity = (record.observation, record.revision)
        release = (record.observation, available)
        if (identity in identities and identities[identity] != record) or (
            release in releases and releases[release] != record
        ):
            raise ValueError("Conflicting quote revision")
        identities[identity] = record
        releases[release] = record
        if available < cutoff:
            eligible.append(record)
    if not eligible:
        raise ValueError("No quote available before midnight")
    selected = max(eligible, key=lambda r: (r.observation, r.available.astimezone(UTC)))
    if (day - selected.observation).days > max_age_days:
        raise ValueError("Selected quote is stale")
    return selected


def accrue(
    balance: float, start: datetime, end: datetime, records: list[Quote], max_age_days: int
) -> tuple[float, dict[int, float]]:
    """Accrue a constant balance between events, splitting at Eastern midnight."""
    if not isfinite(balance) or balance < 0:
        raise ValueError("Balance must be finite and nonnegative")
    if any(t.tzinfo is None or t.utcoffset() is None for t in (start, end)):
        raise ValueError("Accrual endpoints must have timezones")
    cursor = start.astimezone(UTC)
    finish = end.astimezone(UTC)
    if finish < cursor:
        raise ValueError("Accrual end precedes start")
    income: dict[int, float] = {}
    while cursor < finish:
        day = cursor.astimezone(EASTERN).date()
        midnight = datetime.combine(day, time.min, EASTERN).astimezone(UTC)
        next_midnight = datetime.combine(day + timedelta(days=1), time.min, EASTERN).astimezone(UTC)
        stop = min(finish, next_midnight)
        selected = select_quote(records, day, max_age_days)
        fraction = (stop - cursor).total_seconds() / (next_midnight - midnight).total_seconds()
        interest = balance * expm1(fraction * (-log1p(-selected.percent / 400) / 90))
        balance += interest
        income[day.year] = income.get(day.year, 0.0) + interest
        cursor = stop
    return balance, income
