"""Check the synthetic B5 signal against precommitted hand cases."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal
import pytest
from volatility_signal import (
    AMENDED_DECISION_TIME,
    FALLBACK_DECISION_TIME,
    DatedReturn,
    FrozenCalibrationPrefix,
    build_frozen_prefix,
    calculate_signal,
)

pytestmark = pytest.mark.study
EASTERN = ZoneInfo("America/New_York")


def fixture_returns(
    final_pulse: float = 0.25, extra: int = 0
) -> tuple[list[date], list[DatedReturn]]:
    """Build synthetic ordered regular-close sessions and their return pulses."""
    start = date(2024, 1, 1)
    sessions = [start + timedelta(days=i) for i in range(273 + extra)]
    rows = [
        DatedReturn(session, datetime.combine(session, time(16), EASTERN), 0.0)
        for session in sessions[1:]
    ]
    for index in range(19, len(rows), 21):
        pulse = 0.125 if index < 271 else final_pulse
        rows[index] = replace(rows[index], value=pulse)
    return sessions, rows


def cutoff(session: date) -> datetime:
    """Return the proposed decision time."""
    return datetime.combine(session, time(20), EASTERN)


@pytest.mark.parametrize(
    ("pulse", "variance", "weight"), [(0.25, 0.75, 0.25), (0.0625, 0.046875, 1.0)]
)
def test_sample_variance_and_capped_weight(pulse: float, variance: float, weight: float) -> None:
    sessions, rows = fixture_returns(pulse)
    signal = calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))

    assert signal.estimate_count == 252
    assert signal.annualized_variance == pytest.approx(variance)
    assert signal.expanding_median == pytest.approx(0.1875)
    assert signal.spy_weight == pytest.approx(weight)
    assert signal.available_at == cutoff(sessions[-1])


def test_expanding_median_uses_estimates_older_than_latest_252() -> None:
    sessions, rows = fixture_returns(extra=147)
    signal = calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))

    assert signal.estimate_count == 399
    assert signal.annualized_variance == pytest.approx(0.75)
    assert signal.expanding_median == pytest.approx(0.1875)
    assert signal.spy_weight == pytest.approx(0.25)


def test_warmup_requires_252_estimates() -> None:
    sessions, rows = fixture_returns()
    with pytest.raises(ValueError, match="252"):
        calculate_signal(sessions, rows, sessions[-2], cutoff(sessions[-2]))


def test_future_rows_do_not_change_an_earlier_decision() -> None:
    sessions, rows = fixture_returns(extra=21)
    decision = sessions[272]
    expected = calculate_signal(sessions[:273], rows[:272], decision, cutoff(decision))
    rows[272] = replace(rows[272], value=float("nan"), available_at=datetime.min)

    assert calculate_signal(sessions, rows, decision, cutoff(decision)) == expected


def test_future_row_cannot_hide_stale_or_invalid_session() -> None:
    sessions, rows = fixture_returns(extra=2)
    decision = sessions[272]
    for extra in (
        rows[271],
        object(),
        replace(rows[273], session=sessions[-1] + timedelta(days=1)),
    ):
        with pytest.raises(ValueError, match="session"):
            calculate_signal(sessions, rows[:273] + [extra], decision, cutoff(decision))
    sessions[-1] = decision
    with pytest.raises(ValueError, match="session"):
        calculate_signal(sessions, rows, decision, cutoff(decision))


def test_signal_at_cutoff_and_evidence_at_cutoff() -> None:
    sessions, rows = fixture_returns()
    decision = sessions[-1]
    available_at = cutoff(decision)
    rows[-1] = replace(rows[-1], available_at=available_at)

    with pytest.raises(ValueError, match="decision cutoff"):
        calculate_signal(sessions, rows, decision, available_at - timedelta(seconds=1))
    assert calculate_signal(sessions, rows, decision, available_at).available_at == available_at


@pytest.mark.parametrize("delay", [timedelta(seconds=-1), timedelta(hours=4, seconds=1)])
def test_reject_evidence_outside_its_session_close_and_cutoff(delay: timedelta) -> None:
    sessions, rows = fixture_returns()
    rows[12] = replace(rows[12], available_at=rows[12].available_at + delay)
    with pytest.raises(ValueError, match="availability"):
        calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1.0, 1e308])
def test_reject_invalid_returns_or_nonfinite_variance(value: float) -> None:
    sessions, rows = fixture_returns()
    rows[-1] = replace(rows[-1], value=value)

    with pytest.raises(ValueError, match="return value|variance"):
        calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))


def test_zero_variance_anywhere_in_the_calibration_fails_closed() -> None:
    sessions, rows = fixture_returns()
    rows[19] = replace(rows[19], value=0.0)

    with pytest.raises(ValueError, match="variance"):
        calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))


@pytest.mark.parametrize(
    "problem", ["missing_middle", "missing_final", "reorder", "duplicate", "duplicate_final"]
)
def test_require_every_declared_session_in_order(problem: str) -> None:
    sessions, rows = fixture_returns()
    if problem == "missing_middle":
        del rows[12]
    elif problem == "missing_final":
        rows.pop()
    elif problem == "reorder":
        rows[11], rows[12] = rows[12], rows[11]
    elif problem == "duplicate_final":
        rows.append(rows[-1])
    else:
        sessions[12] = sessions[11]

    with pytest.raises(ValueError, match="session"):
        calculate_signal(sessions, rows, sessions[-1], cutoff(sessions[-1]))


def _case_f_calendar() -> tuple[tuple[date, ...], date, date]:
    """Return the Case (f) 273-close prefix sessions, early close, and next open."""
    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(start_date="2026-10-26", end_date="2027-11-29")
    sessions = [ts.date() for ts in schedule.index]
    prefix_sessions = tuple(sessions[:273])
    assert prefix_sessions[0] == date(2026, 10, 26)
    assert prefix_sessions[-1] == date(2027, 11, 24)
    assert sessions[273] == date(2027, 11, 26)
    assert sessions[274] == date(2027, 11, 29)
    return prefix_sessions, sessions[273], sessions[274]


def _case_f_prefix(prefix_sessions: tuple[date, ...]) -> FrozenCalibrationPrefix:
    """Build the Case (f) 273-close prefix with 0.01 returns at multiples of 21."""
    closes = [100.0 * (1.01 ** (i // 21 - 12)) for i in range(len(prefix_sessions))]
    prefix_returns = [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes))]
    return build_frozen_prefix(prefix_sessions, prefix_returns)


def test_calculate_signal_accepts_frozen_prefix_and_enforces_live_2030_cutoff() -> None:
    prefix_sessions, early_session, _ = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    live_rows = [DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02)]
    live_closes = {early_session: time(13, 0)}
    as_of = datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN)

    for tampered_prefix in (
        replace(valid_prefix, sha256="0" * 64),
        replace(valid_prefix, returns=(0.02,) + valid_prefix.returns[1:]),
        replace(
            valid_prefix,
            sessions=(date(2026, 10, 23),) + valid_prefix.sessions[1:],
        ),
    ):
        with pytest.raises(ValueError, match="frozen calibration prefix hash"):
            calculate_signal(
                [early_session],
                live_rows,
                early_session,
                as_of,
                decision_time=AMENDED_DECISION_TIME,
                session_closes=live_closes,
                frozen_prefix=tampered_prefix,
            )

    signal = calculate_signal(
        [early_session],
        live_rows,
        early_session,
        as_of,
        decision_time=AMENDED_DECISION_TIME,
        session_closes=live_closes,
        frozen_prefix=valid_prefix,
    )
    assert signal.cutoff.hour == 20 and signal.cutoff.minute == 30
    assert signal.estimate_count == 253
    assert signal.annualized_variance == pytest.approx(0.0048)
    assert signal.expanding_median == pytest.approx(0.0012)
    assert signal.spy_weight == pytest.approx(0.25)

    # Full-calendar invocation (prefix sessions + live sessions) must produce identical output.
    full_signal = calculate_signal(
        [*prefix_sessions, early_session],
        live_rows,
        early_session,
        as_of,
        decision_time=AMENDED_DECISION_TIME,
        session_closes=live_closes,
        frozen_prefix=valid_prefix,
    )
    assert full_signal == signal


def test_calculate_signal_rejects_early_close_pre_close_release() -> None:
    prefix_sessions, early_session, _ = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    pre_close_row = [
        DatedReturn(early_session, datetime(2027, 11, 26, 12, 59, 59, tzinfo=EASTERN), 0.02)
    ]
    with pytest.raises(ValueError, match="availability"):
        calculate_signal(
            [early_session],
            pre_close_row,
            early_session,
            datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )


def test_calculate_signal_0900_fallback_cutoff_boundary() -> None:
    prefix_sessions, early_session, next_session = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    fallback_cutoff = datetime.combine(next_session, FALLBACK_DECISION_TIME, EASTERN)
    live_closes = {early_session: time(13, 0)}

    on_time = [DatedReturn(early_session, fallback_cutoff, 0.02)]
    signal = calculate_signal(
        [early_session],
        on_time,
        early_session,
        fallback_cutoff,
        decision_time=FALLBACK_DECISION_TIME,
        decision_cutoff=fallback_cutoff,
        session_closes=live_closes,
        frozen_prefix=valid_prefix,
    )
    assert signal.cutoff == fallback_cutoff
    assert signal.spy_weight == pytest.approx(0.25)

    late = [DatedReturn(early_session, fallback_cutoff + timedelta(seconds=1), 0.02)]
    with pytest.raises(ValueError, match="availability"):
        calculate_signal(
            [early_session],
            late,
            early_session,
            fallback_cutoff,
            decision_time=FALLBACK_DECISION_TIME,
            decision_cutoff=fallback_cutoff,
            session_closes=live_closes,
            frozen_prefix=valid_prefix,
        )

    # 09:00 on decision_session itself precedes the close and must fail closed.
    with pytest.raises(ValueError, match="cutoff"):
        calculate_signal(
            [early_session],
            on_time,
            early_session,
            fallback_cutoff,
            decision_time=FALLBACK_DECISION_TIME,
            session_closes=live_closes,
            frozen_prefix=valid_prefix,
        )


def test_calculate_signal_rejects_short_or_mismatched_prefix() -> None:
    prefix_sessions, early_session, _ = _case_f_calendar()
    short_prefix = build_frozen_prefix(prefix_sessions[:-1], (0.01,) * 271)
    live_rows = [DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02)]
    with pytest.raises(ValueError, match="273|prefix"):
        calculate_signal(
            [early_session],
            live_rows,
            early_session,
            datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            session_closes={early_session: time(13, 0)},
            frozen_prefix=short_prefix,
        )

    valid_prefix = _case_f_prefix(prefix_sessions)
    with pytest.raises(ValueError, match="prefix"):
        calculate_signal(
            [prefix_sessions[-1], early_session],
            live_rows,
            early_session,
            datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )


def test_calculate_signal_rejects_arbitrary_decision_cutoff_and_decision_time() -> None:
    prefix_sessions, early_session, next_session = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    fallback_cutoff = datetime.combine(next_session, FALLBACK_DECISION_TIME, EASTERN)
    late_cutoff = fallback_cutoff + timedelta(seconds=1)
    late_rows = [DatedReturn(early_session, late_cutoff, 0.02)]

    with pytest.raises(ValueError, match="decision_cutoff|cutoff"):
        calculate_signal(
            [early_session],
            late_rows,
            early_session,
            late_cutoff,
            decision_time=FALLBACK_DECISION_TIME,
            decision_cutoff=late_cutoff,
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )

    with pytest.raises(ValueError, match="decision_time"):
        calculate_signal(
            [early_session],
            [DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02)],
            early_session,
            datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN),
            decision_time=time(19, 0),
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )

    with pytest.raises(ValueError, match="decision_cutoff|cutoff"):
        calculate_signal(
            [early_session],
            [DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02)],
            early_session,
            datetime(2027, 11, 26, 20, 31, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            decision_cutoff=datetime(2027, 11, 26, 20, 31, tzinfo=EASTERN),
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )


def test_calculate_signal_rejects_274_prefix_calendar_gaps_and_wrong_closes() -> None:
    nyse = mcal.get_calendar("NYSE")
    schedule = nyse.schedule(start_date="2026-10-26", end_date="2027-12-01")
    all_sessions = [ts.date() for ts in schedule.index]
    prefix_sessions = tuple(all_sessions[:273])
    early_session = all_sessions[273]
    monday_session = all_sessions[274]
    tuesday_session = all_sessions[275]
    valid_prefix = _case_f_prefix(prefix_sessions)

    # 274-close prefix must fail exact 273-close length check.
    prefix_274 = _case_f_prefix(tuple(all_sessions[:274]))
    with pytest.raises(ValueError, match="273"):
        calculate_signal(
            [monday_session],
            [DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.02)],
            monday_session,
            datetime(2027, 11, 29, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            frozen_prefix=prefix_274,
        )

    # 273-close prefix with a skipped NYSE session / holiday gap must fail.
    gapped_sessions = prefix_sessions[:272] + (early_session,)
    gapped_prefix = build_frozen_prefix(gapped_sessions, valid_prefix.returns)
    with pytest.raises(ValueError, match="NYSE"):
        calculate_signal(
            [monday_session],
            [DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.02)],
            monday_session,
            datetime(2027, 11, 29, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            frozen_prefix=gapped_prefix,
        )

    # Live calendar skipping Monday NYSE session must fail.
    with pytest.raises(ValueError, match="NYSE"):
        calculate_signal(
            [early_session, tuesday_session],
            [
                DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02),
                DatedReturn(tuesday_session, datetime(2027, 11, 30, 16, 1, tzinfo=EASTERN), 0.0),
            ],
            tuesday_session,
            datetime(2027, 11, 30, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            session_closes={early_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )

    # Live calendar skipping Friday after prefix end must fail.
    with pytest.raises(ValueError, match="NYSE|prefix"):
        calculate_signal(
            [monday_session],
            [DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.02)],
            monday_session,
            datetime(2027, 11, 29, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            frozen_prefix=valid_prefix,
        )

    # Fake 13:00 close on a regular NYSE session must fail.
    with pytest.raises(ValueError, match="NYSE close|session_closes"):
        calculate_signal(
            [early_session, monday_session],
            [
                DatedReturn(early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02),
                DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.0),
            ],
            monday_session,
            datetime(2027, 11, 29, 20, 30, tzinfo=EASTERN),
            decision_time=AMENDED_DECISION_TIME,
            session_closes={early_session: time(13, 0), monday_session: time(13, 0)},
            frozen_prefix=valid_prefix,
        )


def test_two_decision_fallback_then_next_evening_accepts_0900_and_rejects_090001() -> None:
    prefix_sessions, early_session, monday_session = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    monday_0900 = datetime.combine(monday_session, FALLBACK_DECISION_TIME, EASTERN)
    monday_2030 = datetime.combine(monday_session, AMENDED_DECISION_TIME, EASTERN)
    session_closes = {early_session: time(13, 0)}

    friday_fallback_row = DatedReturn(early_session, monday_0900, 0.02)
    monday_row = DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.01)

    signal_fallback = calculate_signal(
        [early_session],
        [friday_fallback_row],
        early_session,
        monday_0900,
        decision_time=FALLBACK_DECISION_TIME,
        decision_cutoff=monday_0900,
        session_closes=session_closes,
        frozen_prefix=valid_prefix,
    )
    assert signal_fallback.cutoff == monday_0900

    signal_monday = calculate_signal(
        [early_session, monday_session],
        [friday_fallback_row, monday_row],
        monday_session,
        monday_2030,
        decision_time=AMENDED_DECISION_TIME,
        session_closes=session_closes,
        frozen_prefix=valid_prefix,
        prior_cutoffs={early_session: monday_0900},
    )
    assert signal_monday.cutoff == monday_2030
    assert signal_monday.estimate_count == 254

    # A Friday return released at 09:00:01 on Monday must still fail on Monday evening.
    late_friday_row = DatedReturn(early_session, monday_0900 + timedelta(seconds=1), 0.02)
    with pytest.raises(ValueError, match="availability"):
        calculate_signal(
            [early_session, monday_session],
            [late_friday_row, monday_row],
            monday_session,
            monday_2030,
            decision_time=AMENDED_DECISION_TIME,
            session_closes=session_closes,
            frozen_prefix=valid_prefix,
            prior_cutoffs={early_session: monday_0900},
        )


def test_evening_decision_rejects_prior_fallback_substitution_and_invalid_prior_cutoffs() -> None:
    prefix_sessions, early_session, monday_session = _case_f_calendar()
    valid_prefix = _case_f_prefix(prefix_sessions)
    friday_2030 = datetime.combine(early_session, AMENDED_DECISION_TIME, EASTERN)
    monday_0900 = datetime.combine(monday_session, FALLBACK_DECISION_TIME, EASTERN)
    monday_2030 = datetime.combine(monday_session, AMENDED_DECISION_TIME, EASTERN)
    session_closes = {early_session: time(13, 0)}

    timely_friday_row = DatedReturn(
        early_session, datetime(2027, 11, 26, 13, 1, tzinfo=EASTERN), 0.02
    )
    replacement_friday_row = DatedReturn(early_session, monday_0900, 0.03)
    monday_row = DatedReturn(monday_session, datetime(2027, 11, 29, 16, 1, tzinfo=EASTERN), 0.01)

    baseline = calculate_signal(
        [early_session, monday_session],
        [timely_friday_row, monday_row],
        monday_session,
        monday_2030,
        decision_time=AMENDED_DECISION_TIME,
        session_closes=session_closes,
        frozen_prefix=valid_prefix,
        prior_cutoffs={early_session: friday_2030},
    )
    assert baseline.cutoff == monday_2030

    # Both default and explicit 20:30 prior_cutoffs reject a Monday 09:00 replacement.
    for prior_cutoffs in (None, {early_session: friday_2030}):
        with pytest.raises(ValueError, match="availability"):
            calculate_signal(
                [early_session, monday_session],
                [replacement_friday_row, monday_row],
                monday_session,
                monday_2030,
                decision_time=AMENDED_DECISION_TIME,
                session_closes=session_closes,
                frozen_prefix=valid_prefix,
                prior_cutoffs=prior_cutoffs,
            )

    # Arbitrary or naive timestamps in prior_cutoffs must be rejected.
    for bad_cutoff in (
        friday_2030 + timedelta(minutes=1),
        datetime(2027, 11, 29, 9, 0),
    ):
        with pytest.raises(ValueError, match="prior_cutoff"):
            calculate_signal(
                [early_session, monday_session],
                [timely_friday_row, monday_row],
                monday_session,
                monday_2030,
                decision_time=AMENDED_DECISION_TIME,
                session_closes=session_closes,
                frozen_prefix=valid_prefix,
                prior_cutoffs={early_session: bad_cutoff},
            )
