"""Construct issuer-level Form 4 clusters as their purchase filings become public."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import date, timedelta
from typing import NamedTuple

import pandas as pd

from ggTrader.data.core.index_constituents import normalize_yf_ticker
from ggTrader.data.membership import MembershipSource

EASTERN = "America/New_York"
CLUSTER_DAYS = 14
HOLD_SESSIONS = 126
POSITION_CAP = 10
PLAN_CHECKBOX_START = date(2023, 4, 1)


class Purchase(NamedTuple):
    """One dated purchase disclosed by an identified owner and issuer."""

    issuer: int
    owner: int
    symbol: str
    accession: str
    traded: date
    filed: date
    accepted: pd.Timestamp
    clock_status: str
    plan: bool | None


class Cluster(NamedTuple):
    """The three purchases that first made a qualifying window public."""

    first: Purchase
    second: Purchase
    trigger: Purchase

    @property
    def key(self) -> tuple[int, str, int, date]:
        """Identify the filing and third purchaser that triggered the decision."""
        row = self.trigger
        return row.issuer, row.accession, row.owner, row.traded

    @property
    def day(self) -> date:
        """Use the Eastern calendar date of publication for index membership."""
        return self.trigger.accepted.tz_convert(EASTERN).date()


def _matching_window(known: list[Purchase], purchase: Purchase) -> Cluster | None:
    """Find the earliest 14-day trade-date window completed by this disclosure."""
    span = timedelta(days=CLUSTER_DAYS)
    for start in sorted({row.traded for row in [*known, purchase]}):
        if not start <= purchase.traded <= start + span:
            continue
        owners: dict[int, Purchase] = {}
        for row in known:
            if start <= row.traded <= start + span:
                previous = owners.get(row.owner)
                if previous is None or row.traded < previous.traded:
                    owners[row.owner] = row
        if purchase.owner not in owners and len(owners) == 2:
            first, second = owners.values()
            return Cluster(first, second, purchase)
    return None


def find_clusters(purchases: Iterable[Purchase]) -> list[Cluster]:
    """Consume each completed issuer window and ignore overlapping later disclosures."""
    known: dict[int, list[Purchase]] = defaultdict(list)
    consumed_through: dict[int, date] = {}
    events = []
    for purchase in sorted(
        set(purchases),
        key=lambda row: (
            row.accepted,
            row.issuer,
            row.accession,
            row.owner,
            row.traded,
            row.symbol,
            row.filed,
            row.clock_status,
            str(row.plan),
        ),
    ):
        issuer = purchase.issuer
        if purchase.traded <= consumed_through.get(issuer, date.min):
            continue
        # A late filing can make any earlier or later nearby trade newly actionable.
        nearby = [
            row for row in known[issuer] if abs((row.traded - purchase.traded).days) <= CLUSTER_DAYS
        ]
        event = _matching_window(nearby, purchase)
        if event is None:
            known[issuer].append(purchase)
            continue
        events.append(event)
        first_trade = min(row.traded for row in event)
        end = first_trade + timedelta(days=CLUSTER_DAYS)
        consumed_through[issuer] = end
        known[issuer] = [row for row in known[issuer] if row.traded > end]
    return events


def select_members(
    events: Iterable[Cluster], membership: MembershipSource, start: date, end: date
) -> list[Cluster]:
    """Keep only tickers in the index vintage in force on the public date."""
    members: dict[date, set[str]] = {}
    selected = []
    for event in events:
        if not start <= event.day <= end:
            continue
        if event.day not in members:
            members[event.day] = {
                normalize_yf_ticker(symbol) for symbol in membership.members_asof(event.day)
            }
        if event.trigger.symbol in members[event.day]:
            selected.append(event)
    return selected


def plan_status_unverifiable(purchase: Purchase) -> bool:
    """Identify NULL flags or pre-checkbox false values for the coverage diagnostic."""
    return purchase.plan is None or (
        purchase.plan is False and purchase.filed < PLAN_CHECKBOX_START
    )


def scheduled_opens(
    schedule: pd.DataFrame, acceptances: Iterable[pd.Timestamp]
) -> list[pd.Timestamp | None]:
    """Find each first regular open strictly after its UTC filing clock."""
    days = pd.DatetimeIndex(schedule["market_open"])
    return [
        days[location] if location < len(days) else None
        for clock in acceptances
        for location in [days.searchsorted(clock, side="right")]
    ]
