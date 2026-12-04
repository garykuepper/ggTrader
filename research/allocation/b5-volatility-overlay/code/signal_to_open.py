"""Join the B5 signal and opening checks on declared synthetic evidence."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal

from opening_execution import CloseOrder, OpenResult, fill_next_open, size_at_close
from volatility_signal import EASTERN, SYNTHETIC_CLOSE, DatedReturn, Signal, calculate_signal

_SYNTHETIC_OPEN = time(9, 30)


@dataclass(frozen=True)
class MarketEvidence:
    """Assert synthetic raw SPY/BIL prices and share units at a given stage."""

    event_at: datetime
    available_at: datetime
    prices: tuple[Decimal, Decimal]
    split_pending: bool | None


def _require_prices(
    evidence: MarketEvidence | None, earliest: datetime, latest: datetime, label: str
) -> tuple[Decimal, Decimal]:
    """Require the input pair and share-unit assertion within the stage window."""
    if (
        not isinstance(evidence, MarketEvidence)
        or not isinstance(evidence.event_at, datetime)
        or evidence.event_at.utcoffset() is None
        or evidence.event_at.astimezone(UTC) != earliest.astimezone(UTC)
        or not isinstance(evidence.available_at, datetime)
        or evidence.available_at.utcoffset() is None
        or not earliest.astimezone(UTC)
        <= evidence.available_at.astimezone(UTC)
        <= latest.astimezone(UTC)
    ):
        raise ValueError(f"Missing, early, or late synthetic {label} evidence")
    if evidence.split_pending is not False:
        raise ValueError("Synthetic path requires explicit split-free share units")
    return evidence.prices


def prepare_synthetic_order(
    sessions: Sequence[date],
    returns: Sequence[DatedReturn],
    decision: date,
    as_of: datetime,
    close: MarketEvidence | None,
    close_equity: Decimal,
    held: tuple[int, int],
) -> tuple[Signal, CloseOrder]:
    """Lock the synthetic share ceilings and reserve using decision-close inputs."""
    signal = calculate_signal(sessions, returns, decision, as_of)
    raw_closes = _require_prices(
        close, datetime.combine(decision, SYNTHETIC_CLOSE, EASTERN), signal.available_at, "close"
    )
    next_index = sessions.index(decision) + 1
    if next_index == len(sessions):
        raise ValueError("The next session is missing from the synthetic calendar")
    order = size_at_close(
        decision_session=decision,
        next_session=sessions[next_index],
        signal_session=signal.available_at.date(),
        spy_weight=Decimal(str(signal.spy_weight)),
        close_equity=close_equity,
        raw_closes=raw_closes,
        held=held,
    )
    return signal, order


def fill_synthetic_open(
    order: CloseOrder,
    opening: MarketEvidence | None,
    settled_cash: Decimal,
    *,
    sale_proceeds_eligible: bool | None,
) -> OpenResult:
    """Fill the submitted synthetic order only at its declared next open."""
    scheduled = datetime.combine(order.next_session, _SYNTHETIC_OPEN, EASTERN)
    raw_opens = _require_prices(opening, scheduled, scheduled, "opening")
    return fill_next_open(
        order,
        scheduled,
        raw_opens,
        settled_cash,
        sale_proceeds_eligible,
        split_pending=False,
    )
