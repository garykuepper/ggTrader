"""Synthetic checks for the proposed bill-rate interpolation."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

pytestmark = pytest.mark.study

from bill_rate_proxy import Quote, accrue, daily_factor, select_quote

EASTERN = ZoneInfo("America/New_York")


def instant(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=EASTERN)


def quote(
    day: int = 1, available: datetime | None = None, rate: float = 4.0, revision: str = "a"
) -> Quote:
    return Quote(date(2024, 1, day), available or instant(2024, 1, day, 16), revision, rate)


def test_discount_conversion_and_invalid_quotes() -> None:
    assert daily_factor(4.0) == pytest.approx(1.0001116766337432)
    assert daily_factor(-1.0) < 1
    for value in (float("nan"), float("inf"), 400.0):
        with pytest.raises(ValueError):
            daily_factor(value)


def test_midnight_is_strict_and_newest_observation_precedes_revision() -> None:
    old = quote()
    new = quote(2, instant(2024, 1, 3))
    late_old = quote(1, instant(2024, 1, 3, 12), 5, "b")
    newest_revision = quote(2, instant(2024, 1, 3, 14), 6, "b")
    assert select_quote([old, new], date(2024, 1, 3), 5) == old
    assert select_quote([old, new, late_old], date(2024, 1, 4), 5) == new
    assert (
        select_quote([old, new, late_old, newest_revision], date(2024, 1, 4), 5) == newest_revision
    )


def test_rejects_missing_stale_conflicting_and_invalid_availability() -> None:
    with pytest.raises(ValueError):
        select_quote([], date(2024, 1, 3), 5)
    with pytest.raises(ValueError):
        select_quote([quote()], date(2024, 1, 4), 2)
    with pytest.raises(ValueError):
        select_quote([quote(), quote(rate=5)], date(2024, 1, 3), 5)
    with pytest.raises(ValueError):
        select_quote([quote(2, instant(2024, 1, 1, 16))], date(2024, 1, 3), 5)
    with pytest.raises(ValueError):
        select_quote([Quote(date(2024, 1, 1), datetime(2024, 1, 1), "a", 4)], date(2024, 1, 3), 5)


def test_weekend_and_withdrawal() -> None:
    records = [Quote(date(2024, 1, 4), instant(2024, 1, 4, 16), "a", 4)]
    balance, income = accrue(10000, instant(2024, 1, 5), instant(2024, 1, 8), records, 7)
    assert balance == pytest.approx(10003.35067318)
    assert income[2024] == pytest.approx(3.35067318)
    balance, income = accrue(10000, instant(2024, 1, 8), instant(2024, 1, 8, 9, 30), records, 7)
    assert balance == pytest.approx(10000.44203843)
    assert income[2024] == pytest.approx(0.44203843)


@pytest.mark.parametrize(("month", "day", "interest"), [(3, 10, 0.41270347), (11, 3, 0.46902667)])
def test_dst_uses_actual_elapsed_fraction(month: int, day: int, interest: float) -> None:
    obs = date(2024, month, day - 1)
    record = Quote(obs, instant(2024, month, day - 1, 16), "a", 4)
    _, income = accrue(
        10000, instant(2024, month, day), instant(2024, month, day, 9, 30), [record], 5
    )
    assert income[2024] == pytest.approx(interest, abs=1e-8)


def test_year_end_splits_interest_and_compounds() -> None:
    record = Quote(date(2024, 12, 30), instant(2024, 12, 30, 16), "a", 4)
    _, income = accrue(10000, instant(2024, 12, 31), instant(2025, 1, 2), [record], 5)
    assert income[2024] == pytest.approx(1.11676634, abs=1e-8)
    assert income[2025] == pytest.approx(1.11689105, abs=1e-8)
