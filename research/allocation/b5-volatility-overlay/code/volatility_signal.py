"""Calculate the proposed B5 weight from explicitly dated synthetic total returns."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from functools import lru_cache
from sys import float_info
from zoneinfo import ZoneInfo

import numpy as np
import pandas_market_calendars as mcal
from numpy.lib.stride_tricks import sliding_window_view

EASTERN = ZoneInfo("America/New_York")
SYNTHETIC_CLOSE = time(16)
DECISION_TIME = time(20)
AMENDED_DECISION_TIME = time(20, 30)
FALLBACK_DECISION_TIME = time(9, 0)
_VALID_DECISION_TIMES = (DECISION_TIME, AMENDED_DECISION_TIME, FALLBACK_DECISION_TIME)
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
class FrozenCalibrationPrefix:
    """Pre-registration verified 273-close return prefix with pinned SHA-256."""

    sessions: tuple[date, ...]
    returns: tuple[float, ...]
    sha256: str


@dataclass(frozen=True)
class Signal:
    """The candidate weight and the estimates that support it at the cutoff."""

    available_at: datetime
    estimate_count: int
    annualized_variance: float
    expanding_median: float
    spy_weight: float

    @property
    def cutoff(self) -> datetime:
        """Return the decision cutoff instant."""
        return self.available_at


def compute_prefix_sha256(sessions: Sequence[date], returns: Sequence[float]) -> str:
    """Return the canonical SHA-256 hex digest of a calibration prefix."""
    payload = {
        "sessions": [session.isoformat() for session in sessions],
        "returns": [float(value) for value in returns],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def build_frozen_prefix(
    sessions: Sequence[date], returns: Sequence[float]
) -> FrozenCalibrationPrefix:
    """Construct a FrozenCalibrationPrefix with its canonical SHA-256 digest."""
    session_tuple = tuple(sessions)
    return_tuple = tuple(float(value) for value in returns)
    return FrozenCalibrationPrefix(
        session_tuple, return_tuple, compute_prefix_sha256(session_tuple, return_tuple)
    )


@lru_cache(maxsize=1)
def _nyse_calendar() -> mcal.MarketCalendar:
    """Return the cached NYSE market calendar instance."""
    return mcal.get_calendar("NYSE")


@lru_cache(maxsize=64)
def _nyse_year_schedule(year: int) -> tuple[tuple[date, time], ...]:
    """Return ordered (session_date, market_close_et) pairs for one calendar year."""
    schedule = _nyse_calendar().schedule(start_date=f"{year}-01-01", end_date=f"{year}-12-31")
    if schedule.empty:
        return ()
    closes_et = schedule["market_close"].dt.tz_convert(EASTERN)
    return tuple(
        (ts.date(), close_dt.time()) for ts, close_dt in zip(schedule.index, closes_et, strict=True)
    )


@lru_cache(maxsize=64)
def _nyse_year_map(year: int) -> dict[date, time]:
    """Return a date-to-close-time lookup for one NYSE calendar year."""
    return dict(_nyse_year_schedule(year))


def nyse_close_time(session: date) -> time:
    """Return the scheduled NYSE market close time in America/New_York for a session."""
    close_time = _nyse_year_map(session.year).get(session)
    if close_time is None:
        raise ValueError(f"{session} is not an NYSE trading session")
    return close_time


def nyse_sessions_between(start: date, end: date) -> tuple[date, ...]:
    """Return consecutive NYSE session dates from start through end inclusive."""
    if end < start:
        return ()
    return tuple(
        session
        for year in range(start.year, end.year + 1)
        for session, _ in _nyse_year_schedule(year)
        if start <= session <= end
    )


def next_nyse_session(session: date) -> date:
    """Return the next consecutive NYSE trading session strictly after session."""
    year_sessions = [day for day, _ in _nyse_year_schedule(session.year)]
    try:
        idx = year_sessions.index(session)
    except ValueError as exc:
        raise ValueError(f"{session} is not an NYSE trading session") from exc
    if idx + 1 < len(year_sessions):
        return year_sessions[idx + 1]
    next_year_sessions = _nyse_year_schedule(session.year + 1)
    if not next_year_sessions:
        raise ValueError(f"No NYSE session available after {session}")
    return next_year_sessions[0][0]


def _validate_frozen_prefix(prefix: FrozenCalibrationPrefix) -> None:
    """Validate structure, numeric bounds, SHA-256, and NYSE continuity of a frozen prefix."""
    if not isinstance(prefix, FrozenCalibrationPrefix):
        raise ValueError("Invalid frozen calibration prefix")
    if (
        not isinstance(prefix.sessions, tuple)
        or not isinstance(prefix.returns, tuple)
        or not isinstance(prefix.sha256, str)
    ):
        raise ValueError("Invalid frozen calibration prefix structure")
    if len(prefix.sessions) != len(prefix.returns) + 1:
        raise ValueError("Invalid frozen calibration prefix length")
    if any(type(session) is not date for session in prefix.sessions) or any(
        later <= earlier for earlier, later in zip(prefix.sessions, prefix.sessions[1:])
    ):
        raise ValueError("Frozen calibration prefix sessions must be strictly increasing dates")
    if any(
        type(value) not in (float, int)
        or not math.isfinite(value)
        or not -1 < value <= float_info.max
        for value in prefix.returns
    ):
        raise ValueError("Invalid total return value in frozen calibration prefix")
    expected_hash = compute_prefix_sha256(prefix.sessions, prefix.returns)
    if prefix.sha256 != expected_hash:
        raise ValueError("Invalid frozen calibration prefix hash")
    required_sessions = RETURN_COUNT + MIN_ESTIMATES
    if len(prefix.sessions) != required_sessions:
        raise ValueError(f"Frozen calibration prefix requires exactly {required_sessions} closes")
    expected_sessions = nyse_sessions_between(prefix.sessions[0], prefix.sessions[-1])
    if prefix.sessions != expected_sessions:
        raise ValueError("Frozen calibration prefix sessions must match consecutive NYSE sessions")


def _validate_session_closes(session_closes: Mapping[date, time] | None) -> None:
    """Validate an optional per-session scheduled close time mapping against NYSE schedule."""
    if session_closes is None:
        return
    if not isinstance(session_closes, Mapping):
        raise ValueError("session_closes must be a mapping of session dates to naive close times")
    for session, close_time in session_closes.items():
        if (
            type(session) is not date
            or type(close_time) is not time
            or close_time.tzinfo is not None
        ):
            raise ValueError("Invalid entry in session_closes")
        expected_close = nyse_close_time(session)
        if close_time != expected_close:
            raise ValueError(
                f"session_closes[{session}]={close_time} does not match NYSE close {expected_close}"
            )


def _validate_prior_cutoffs(
    prior_cutoffs: Mapping[date, datetime] | None,
    evening_time: time,
    *,
    require_nyse_session: bool,
) -> dict[date, datetime]:
    """Validate optional per-session causal cutoffs for sessions preceding decision."""
    if prior_cutoffs is None:
        return {}
    if not isinstance(prior_cutoffs, Mapping):
        raise ValueError("prior_cutoffs must be a mapping of session dates to datetimes")
    validated: dict[date, datetime] = {}
    for session, prior_cutoff in prior_cutoffs.items():
        if (
            type(session) is not date
            or not isinstance(prior_cutoff, datetime)
            or prior_cutoff.utcoffset() is None
        ):
            raise ValueError("Invalid prior_cutoff entry")
        if require_nyse_session:
            nyse_close_time(session)
        evening_cutoff = datetime.combine(session, evening_time, EASTERN).astimezone(UTC)
        cutoff_utc = prior_cutoff.astimezone(UTC)
        if cutoff_utc != evening_cutoff:
            fallback_cutoff = datetime.combine(
                next_nyse_session(session), FALLBACK_DECISION_TIME, EASTERN
            ).astimezone(UTC)
            if cutoff_utc != fallback_cutoff:
                raise ValueError(
                    f"Invalid prior_cutoff for session {session}: must match "
                    f"{evening_time.strftime('%H:%M')} ET or next NYSE session 09:00 ET"
                )
        validated[session] = cutoff_utc
    return validated


def calculate_signal(
    sessions: Sequence[date],
    returns: Sequence[DatedReturn],
    decision: date,
    as_of: datetime,
    *,
    decision_time: time = DECISION_TIME,
    decision_cutoff: datetime | None = None,
    session_closes: Mapping[date, time] | None = None,
    frozen_prefix: FrozenCalibrationPrefix | None = None,
    prior_cutoffs: Mapping[date, datetime] | None = None,
) -> Signal:
    """Use the ordered synthetic session prefix through the decision cutoff.

    The first session represents the starting close and has no return row.
    The caller supplies the intended calendar and one return after each later
    close. Each row by the decision must be available by its own cutoff.
    """
    if type(decision) is not date:
        raise ValueError("decision must be a session date")
    if (
        type(decision_time) is not time
        or decision_time.tzinfo is not None
        or decision_time not in _VALID_DECISION_TIMES
    ):
        raise ValueError("decision_time must be 20:00, 20:30, or 09:00")
    _validate_session_closes(session_closes)
    amended_mode = (
        frozen_prefix is not None or session_closes is not None or decision_time != DECISION_TIME
    )
    evening_time = AMENDED_DECISION_TIME if decision_time != DECISION_TIME else DECISION_TIME
    validated_prior_cutoffs = _validate_prior_cutoffs(
        prior_cutoffs, evening_time, require_nyse_session=amended_mode
    )

    def _close_time(session: date) -> time:
        if amended_mode:
            return nyse_close_time(session)
        return SYNTHETIC_CLOSE

    decision_close = datetime.combine(decision, _close_time(decision), EASTERN)
    if decision_time == FALLBACK_DECISION_TIME:
        if decision_cutoff is None:
            raise ValueError("Fallback decision_time requires an explicit decision_cutoff")
        if not isinstance(decision_cutoff, datetime) or decision_cutoff.utcoffset() is None:
            raise ValueError("decision_cutoff must have a timezone")
        expected_cutoff = datetime.combine(
            next_nyse_session(decision), FALLBACK_DECISION_TIME, EASTERN
        )
        if decision_cutoff.astimezone(UTC) != expected_cutoff.astimezone(UTC):
            raise ValueError(
                "Fallback decision_cutoff must equal 09:00 ET on the next NYSE session"
            )
        cutoff = decision_cutoff.astimezone(EASTERN)
    else:
        expected_cutoff = datetime.combine(decision, decision_time, EASTERN)
        if decision_cutoff is not None:
            if not isinstance(decision_cutoff, datetime) or decision_cutoff.utcoffset() is None:
                raise ValueError("decision_cutoff must have a timezone")
            if decision_cutoff.astimezone(UTC) != expected_cutoff.astimezone(UTC):
                raise ValueError("decision_cutoff must match decision date and decision_time")
            cutoff = decision_cutoff.astimezone(EASTERN)
        else:
            cutoff = expected_cutoff
    if cutoff.astimezone(UTC) < decision_close.astimezone(UTC):
        raise ValueError("decision cutoff cannot precede the decision session close")
    if not isinstance(as_of, datetime) or as_of.utcoffset() is None:
        raise ValueError("as-of instant must have a timezone")
    if as_of.astimezone(UTC) < cutoff.astimezone(UTC):
        raise ValueError("signal is unavailable before the decision cutoff")

    if any(type(session) is not date for session in sessions) or any(
        later <= earlier for earlier, later in zip(sessions, sessions[1:])
    ):
        raise ValueError("expected session dates must be in strictly increasing order")
    if (
        amended_mode
        and sessions
        and tuple(sessions) != nyse_sessions_between(sessions[0], sessions[-1])
    ):
        raise ValueError("sessions must form a consecutive NYSE schedule")

    if frozen_prefix is not None:
        _validate_frozen_prefix(frozen_prefix)
        prefix_end = frozen_prefix.sessions[-1]
        if decision < prefix_end:
            raise ValueError("decision cannot precede the frozen calibration prefix")
        if not sessions:
            raise ValueError("decision session is missing from the synthetic calendar")
        values = [float(value) for value in frozen_prefix.returns]
        if sessions[0] <= prefix_end:
            prefix_len = len(frozen_prefix.sessions)
            if len(sessions) < prefix_len or tuple(sessions[:prefix_len]) != frozen_prefix.sessions:
                raise ValueError("sessions do not match the frozen calibration prefix")
            live_sessions = sessions[prefix_len:]
            previous: date | None = prefix_end
        else:
            if sessions[0] != next_nyse_session(prefix_end):
                raise ValueError(
                    "sessions must immediately follow frozen calibration prefix on NYSE schedule"
                )
            live_sessions = sessions
            previous = prefix_end
        has_initial_close = False
    else:
        values = []
        live_sessions = sessions
        previous = None
        has_initial_close = True

    return_index = 0
    for index, session in enumerate(live_sessions):
        if session > decision:
            break
        if not has_initial_close or index > 0:
            if return_index >= len(returns):
                raise ValueError(f"missing return for session {session}")
            row = returns[return_index]
            return_index += 1
            if not isinstance(row, DatedReturn) or row.session != session:
                raise ValueError(f"invalid or out-of-order return for session {session}")
            close_time = _close_time(session)
            close = datetime.combine(session, close_time, EASTERN).astimezone(UTC)
            if session == decision:
                deadline = cutoff.astimezone(UTC)
            elif session in validated_prior_cutoffs:
                deadline = validated_prior_cutoffs[session]
            else:
                deadline = datetime.combine(session, evening_time, EASTERN).astimezone(UTC)
            released = row.available_at
            if (
                not isinstance(released, datetime)
                or released.utcoffset() is None
                or not close <= released.astimezone(UTC) <= deadline
            ):
                raise ValueError(f"invalid return availability for session {session}")
            if type(row.value) not in (float, int) or not -1 < row.value <= float_info.max:
                raise ValueError(f"invalid total return value for session {session}")
            values.append(float(row.value))
        previous = session
        if session == decision:
            break
    if previous != decision:
        raise ValueError("decision session is missing from the synthetic calendar")
    last_session = decision
    calendar = set(sessions)
    for row in returns[return_index:]:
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
