"""Calculate the proposed B5 weight from explicitly dated synthetic total returns."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from sys import float_info
from zoneinfo import ZoneInfo

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EASTERN = ZoneInfo("America/New_York")
SYNTHETIC_CLOSE = time(16)
DECISION_TIME = time(20)
RETURN_COUNT = 21
MIN_ESTIMATES = 252
SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class DatedReturn:
    """A synthetic close-to-close total return and its availability instant."""

    session: date
    available_at: datetime
    value: float


@dataclass(frozen=True)
class Signal:
    """The candidate weight and the estimates that support it at the cutoff."""

    available_at: datetime
    estimate_count: int
    annualized_variance: float
    expanding_median: float
    spy_weight: float


def calculate_signal(
    sessions: Sequence[date], returns: Sequence[DatedReturn], decision: date, as_of: datetime
) -> Signal:
    """Use the ordered synthetic session prefix through the decision cutoff.

    The first session represents the starting close and has no return row.
    The caller supplies the intended calendar and one return after each later
    close. Each row by the decision must be available by its own cutoff.
    """
    if type(decision) is not date:
        raise ValueError("decision must be a session date")
    cutoff = datetime.combine(decision, DECISION_TIME, EASTERN)
    if not isinstance(as_of, datetime) or as_of.utcoffset() is None:
        raise ValueError("as-of instant must have a timezone")
    if as_of.astimezone(UTC) < cutoff.astimezone(UTC):
        raise ValueError("signal is unavailable before the decision cutoff")

    if any(type(session) is not date for session in sessions) or any(
        later <= earlier for earlier, later in zip(sessions, sessions[1:])
    ):
        raise ValueError("expected session dates must be in strictly increasing order")
    values = []
    previous = None
    for index, session in enumerate(sessions):
        if type(session) is not date or (previous is not None and session <= previous):
            raise ValueError("expected session dates must be in strictly increasing order")
        if session > decision:
            break
        if index:
            if index > len(returns):
                raise ValueError(f"missing return for session {session}")
            row = returns[index - 1]
            if not isinstance(row, DatedReturn) or row.session != session:
                raise ValueError(f"invalid or out-of-order return for session {session}")
            close = datetime.combine(session, SYNTHETIC_CLOSE, EASTERN).astimezone(UTC)
            deadline = datetime.combine(session, DECISION_TIME, EASTERN).astimezone(UTC)
            released = row.available_at
            if (
                not isinstance(released, datetime)
                or released.utcoffset() is None
                or not close <= released.astimezone(UTC) <= deadline
            ):
                raise ValueError(f"invalid return availability for session {session}")
            if type(row.value) not in (float, int) or not -1 < row.value <= float_info.max:
                raise ValueError(f"invalid total return value for session {session}")
            values.append(row.value)
        previous = session
        if session == decision:
            break
    if previous != decision:
        raise ValueError("decision session is missing from the synthetic calendar")
    last_session = decision
    calendar = set(sessions)
    for row in returns[len(values) :]:
        if not isinstance(row, DatedReturn) or type(row.session) is not date:
            raise ValueError("invalid future return session")
        if row.session <= last_session or row.session not in calendar:
            raise ValueError("unexpected out-of-order return session")
        last_session = row.session
    if len(values) < RETURN_COUNT + MIN_ESTIMATES - 1:
        raise ValueError(f"signal requires {MIN_ESTIMATES} variance estimates")

    windows = sliding_window_view(np.asarray(values, dtype=float), RETURN_COUNT)
    with np.errstate(over="ignore", invalid="ignore"):
        estimates = windows.var(axis=1, ddof=1) * SESSIONS_PER_YEAR
    if not np.all(np.isfinite(estimates) & (estimates > 0)):
        raise ValueError("annualized variance must be finite and positive throughout calibration")

    variance = float(estimates[-1])
    estimates.sort()
    count = len(estimates)
    lower = float(estimates[(count - 1) // 2])
    upper = float(estimates[count // 2])
    median = lower + (upper - lower) / 2
    return Signal(cutoff, count, variance, median, min(median, variance) / variance)
