"""Check the synthetic B5 signal against precommitted hand cases."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest
from volatility_signal import DatedReturn, calculate_signal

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
