"""Join the B5 signal and opening checks on declared synthetic evidence."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from decimal import Decimal

from opening_execution import CloseOrder, OpenResult, SplitEvidence, fill_next_open, size_at_close
from volatility_signal import (
    DECISION_TIME,
    EASTERN,
    FALLBACK_DECISION_TIME,
    SYNTHETIC_CLOSE,
    DatedReturn,
    FrozenCalibrationPrefix,
    Signal,
    calculate_signal,
    next_nyse_session,
    nyse_close_time,
)

_SYNTHETIC_OPEN = time(9, 30)


@dataclass(frozen=True)
class MarketEvidence:
    """Assert synthetic raw SPY/BIL prices and share units at a given stage."""

    event_at: datetime
    available_at: datetime
    prices: tuple[Decimal, Decimal]
    split_pending: bool | None
    split: SplitEvidence | None = None


def _require_market(
    evidence: MarketEvidence | None, earliest: datetime, latest: datetime, label: str
) -> MarketEvidence:
    """Require prices from the declared stage and available by its cutoff."""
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
    return evidence


def _require_split(
    evidence: MarketEvidence, scheduled: datetime, cutoff: datetime
) -> SplitEvidence | None:
    """Pin the split assertion to the decision and next opening instants."""
    action = evidence.split
    if evidence.split_pending is False and action is None:
        return None
    if (
        evidence.split_pending is not True
        or not isinstance(action, SplitEvidence)
        or not isinstance(action.effective_at, datetime)
        or action.effective_at.utcoffset() is None
        or action.effective_at.astimezone(UTC) != scheduled.astimezone(UTC)
        or not isinstance(action.available_at, datetime)
        or action.available_at.utcoffset() is None
    ):
        raise ValueError("Missing or conflicting synthetic split evidence")
    action.ratio()
    if action.available_at.astimezone(UTC) > cutoff.astimezone(UTC):
        raise ValueError("Late synthetic split evidence exceeds the split cutoff")
    return replace(
        action,
        effective_at=action.effective_at.astimezone(UTC),
        available_at=action.available_at.astimezone(UTC),
    )


def prepare_synthetic_order(
    sessions: Sequence[date],
    returns: Sequence[DatedReturn],
    decision: date,
    as_of: datetime,
    close: MarketEvidence | None,
    close_equity: Decimal,
    held: tuple[int, int],
    *,
    split_basis: Decimal | None = None,
    decision_time: time = DECISION_TIME,
    decision_cutoff: datetime | None = None,
    session_closes: Mapping[date, time] | None = None,
    frozen_prefix: FrozenCalibrationPrefix | None = None,
    prior_cutoffs: Mapping[date, datetime] | None = None,
) -> tuple[Signal, CloseOrder]:
    """Lock the synthetic share ceilings and reserve using decision-close inputs."""
    amended_mode = (
        frozen_prefix is not None or session_closes is not None or decision_time != DECISION_TIME
    )
    signal = calculate_signal(
        sessions,
        returns,
        decision,
        as_of,
        decision_time=decision_time,
        decision_cutoff=decision_cutoff,
        session_closes=session_closes,
        frozen_prefix=frozen_prefix,
        prior_cutoffs=prior_cutoffs,
    )
    close_time = nyse_close_time(decision) if amended_mode else SYNTHETIC_CLOSE
    market = _require_market(
        close, datetime.combine(decision, close_time, EASTERN), signal.available_at, "close"
    )
    next_index = sessions.index(decision) + 1
    if next_index == len(sessions):
        raise ValueError("The next session is missing from the synthetic calendar")
    next_session = sessions[next_index]
    if amended_mode and next_session != next_nyse_session(decision):
        raise ValueError("next_session must be the exact next NYSE session after decision")
    scheduled = datetime.combine(next_session, _SYNTHETIC_OPEN, EASTERN)
    if signal.available_at.astimezone(UTC) >= scheduled.astimezone(UTC):
        raise ValueError("Decision cutoff cannot be at or after the next open")
    split = _require_split(market, scheduled, signal.available_at)
    order = size_at_close(
        decision_session=decision,
        next_session=next_session,
        signal_session=decision,
        spy_weight=Decimal(str(signal.spy_weight)),
        close_equity=close_equity,
        raw_closes=market.prices,
        held=held,
        split=split,
        split_basis=split_basis,
        cutoff_time=decision_time,
        decision_cutoff=signal.available_at,
    )
    return signal, order


def fill_synthetic_open(
    order: CloseOrder,
    opening: MarketEvidence | None,
    settled_cash: Decimal,
    *,
    sale_proceeds_eligible: bool | None,
    opening_cutoff: datetime | None = None,
) -> OpenResult:
    """Fill the submitted synthetic order only at its declared next open."""
    scheduled = datetime.combine(order.next_session, _SYNTHETIC_OPEN, EASTERN)
    if opening_cutoff is not None:
        if (
            not isinstance(opening_cutoff, datetime)
            or opening_cutoff.utcoffset() is None
            or opening_cutoff.astimezone(UTC) < scheduled.astimezone(UTC)
        ):
            raise ValueError("Invalid opening cutoff timing")
        latest_open = opening_cutoff
    else:
        latest_open = scheduled
    market = _require_market(opening, scheduled, latest_open, "opening")
    submitted_split = order.split.evidence if order.split is not None else None
    pre_open_split_cutoff = datetime.combine(order.next_session, FALLBACK_DECISION_TIME, EASTERN)
    if submitted_split is not None:
        cutoff = (
            min(submitted_split.available_at, pre_open_split_cutoff)
            if opening_cutoff is not None
            else submitted_split.available_at
        )
    else:
        cutoff = pre_open_split_cutoff if opening_cutoff is not None else scheduled
    if _require_split(market, scheduled, cutoff) != submitted_split:
        raise ValueError("Opening split evidence must match the submitted order")
    return fill_next_open(
        order,
        scheduled,
        market.prices,
        settled_cash,
        sale_proceeds_eligible,
        split_pending=False,
        confirmed_split=submitted_split,
    )
