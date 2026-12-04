"""Synthetic bill-rate conversion and Eastern calendar accrual."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import expm1, isfinite, log1p
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
PROXY_TRANSFER_FEE_RATE = 0.0005


@dataclass(frozen=True)
class Quote:
    """An observation with an Eastern release date or exact instant and source revision."""

    observation: date
    available: date | datetime
    revision: str
    percent: float


def daily_factor(percent: float) -> float:
    """Interpolate the 90-day discount quote into a daily gross factor."""
    if isinstance(percent, bool) or not isfinite(percent) or percent >= 400:
        raise ValueError("Discount quote must be finite and imply a positive price")
    return 1 + expm1(-log1p(-percent / 400) / 90)


def select_quote(records: list[Quote], day: date, max_age_days: int) -> Quote:
    """Select the latest eligible observation and its latest released revision."""
    if not isinstance(max_age_days, int) or isinstance(max_age_days, bool) or max_age_days < 0:
        raise ValueError("Maximum age must be a nonnegative number of calendar days")
    cutoff = datetime.combine(day, time.min, EASTERN).astimezone(UTC)
    identities: dict[tuple[date, str], tuple[date, datetime | None, float]] = {}
    releases: dict[tuple[date, date], dict[datetime | None, tuple[str, float]]] = {}
    eligible: list[tuple[tuple[date, date, datetime | None], Quote]] = []
    for record in records:
        released = record.available
        instant = None
        if isinstance(released, datetime):
            if released.tzinfo is None or released.utcoffset() is None:
                raise ValueError("Quote availability must have a timezone")
            instant = released.astimezone(UTC)
            if instant >= cutoff:
                continue
            release_day = released.astimezone(EASTERN).date()
        else:
            release_day = released
            if release_day >= day:
                continue
        if record.observation > release_day or not record.revision.strip():
            raise ValueError("Invalid observation date or revision identity")
        daily_factor(record.percent)
        identity = (record.observation, record.revision)
        identity_value = (release_day, instant, record.percent)
        same_day = releases.setdefault((record.observation, release_day), {})
        release_value = (record.revision, record.percent)
        if (identity in identities and identities[identity] != identity_value) or (
            instant in same_day and same_day[instant] != release_value
        ):
            raise ValueError("Conflicting quote revision")
        # An unknown time cannot order distinct revisions of the same observation on one day.
        if same_day and instant not in same_day and (instant is None or None in same_day):
            raise ValueError("Conflicting quote revisions without a known release order")
        identities[identity] = identity_value
        same_day[instant] = release_value
        eligible.append(((record.observation, release_day, instant), record))
    if not eligible:
        raise ValueError("No quote available before midnight")
    _, selected = max(eligible, key=lambda entry: entry[0])
    if (day - selected.observation).days > max_age_days:
        raise ValueError("Selected quote is stale")
    return selected


def accrue(
    balance: float, start: datetime, end: datetime, records: list[Quote], max_age_days: int
) -> tuple[float, dict[int, float]]:
    """Accrue a constant balance between events, splitting at Eastern midnight."""
    if isinstance(balance, bool) or not isfinite(balance) or balance < 0:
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
        if not all(isfinite(value) for value in (interest, balance, income[day.year])):
            raise ValueError("Accrual results must be finite")
        cursor = stop
    return balance, income


@dataclass(frozen=True)
class ProxyTransfer:
    """A synthetic transfer instant, signed principal, charge and resulting balances."""

    at: datetime
    principal: float
    fee: float
    reserve: float
    proxy: float


def transfer_with_friction(
    *, reserve: float, proxy: float, principal: float, at: datetime
) -> ProxyTransfer:
    """Apply the 5 bp sensitivity to balances already accrued through the transfer."""
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("Transfer time must have a timezone")
    if any(isinstance(value, bool) or not isfinite(value) for value in (reserve, proxy, principal)):
        raise ValueError("Transfer balances and principal must be finite numbers")
    if reserve < 0 or proxy < 0:
        raise ValueError("Transfer balances must be nonnegative")

    fee = abs(principal) * PROXY_TRANSFER_FEE_RATE
    reserve -= principal + fee
    proxy += principal
    if not isfinite(reserve) or not isfinite(proxy):
        raise ValueError("Resulting balances must be finite")
    if reserve < 0:
        raise ValueError("Deposit and fee exceed available reserve")
    if proxy < 0:
        raise ValueError("Gross redemption exceeds available proxy balance")
    return ProxyTransfer(at.astimezone(UTC), principal, fee, reserve, proxy)
