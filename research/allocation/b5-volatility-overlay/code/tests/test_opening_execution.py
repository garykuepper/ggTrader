"""Check synthetic B5 next-open fills against precommitted hand cases."""

from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from opening_execution import CloseOrder, fill_next_open, size_at_close

pytestmark = pytest.mark.study

DECISION = date(2025, 1, 3)
NEXT = date(2025, 1, 6)
EASTERN = ZoneInfo("America/New_York")
OPEN = datetime(2025, 1, 6, 9, 30, tzinfo=EASTERN)


def _orders(bil_shares: int = 15, signal_day: date = DECISION) -> CloseOrder:
    return size_at_close(
        decision_session=DECISION,
        next_session=NEXT,
        signal_session=signal_day,
        spy_weight=Decimal("0.75"),
        close_equity=Decimal("1000"),
        raw_closes=(Decimal("100"), Decimal("50")),
        held=(0, bil_shares),
    )


@pytest.mark.parametrize(
    ("eligible", "filled", "canceled", "cash", "unsettled"),
    [
        (True, 5, 2, "18.90", "0"),
        (False, 0, 7, "20", "549.4501375"),
    ],
)
def test_sales_only_fund_buys_when_eligible(
    eligible: bool, filled: int, canceled: int, cash: str, unsettled: str
) -> None:
    order = _orders()
    assert order.quantities == (7, -11)
    assert order.reserve == Decimal("5")
    result = fill_next_open(
        order, OPEN, (Decimal("110"), Decimal("50")), Decimal("20"), eligible, split_pending=False
    )
    assert [(trade.symbol, trade.shares) for trade in result.trades] == (
        [("BIL", -11), ("SPY", 5)] if eligible else [("BIL", -11)]
    )
    assert result.trades[0].price == Decimal("49.975")
    assert result.trades[0].fee == Decimal("0.2748625")
    assert result.filled == (filled, -11)
    assert result.canceled == (canceled, 0)
    assert result.cash == Decimal(cash)
    assert result.unsettled_proceeds == Decimal(unsettled)


@pytest.mark.parametrize(
    ("opens", "filled", "canceled", "cash"),
    [
        (("130", "50"), (7, 1), (0, 3), "39.03976"),
        (("1", "1"), (7, 4), (0, 0), "988.98899725"),
    ],
)
def test_spy_buys_first_without_resizing_order(
    opens: tuple[str, str], filled: tuple[int, int], canceled: tuple[int, int], cash: str
) -> None:
    order = _orders(bil_shares=0)
    assert order.quantities == (7, 4)
    result = fill_next_open(
        order,
        OPEN,
        (Decimal(opens[0]), Decimal(opens[1])),
        Decimal("1000"),
        True,
        split_pending=False,
    )
    assert result.filled == filled
    assert result.canceled == canceled
    assert [trade.symbol for trade in result.trades] == ["SPY", "BIL"]
    assert result.cash == Decimal(cash)


def test_later_signal_is_rejected() -> None:
    with pytest.raises(ValueError, match="decision-session signal"):
        _orders(signal_day=NEXT)


@pytest.mark.parametrize(
    "timestamp",
    [OPEN.replace(day=3), OPEN.replace(day=7), OPEN.replace(minute=31)],
)
def test_open_must_be_at_the_scheduled_regular_open(timestamp: datetime) -> None:
    with pytest.raises(ValueError, match="regular open"):
        fill_next_open(
            _orders(),
            timestamp,
            (Decimal("110"), Decimal("50")),
            Decimal("20"),
            True,
            split_pending=False,
        )


@pytest.mark.parametrize("price", [None, Decimal("0"), Decimal("NaN")])
def test_rejects_invalid_open(price: Decimal | None) -> None:
    with pytest.raises(ValueError, match="opening prints"):
        fill_next_open(
            _orders(), OPEN, (Decimal("110"), price), Decimal("20"), True, split_pending=False
        )


def test_rejects_unknown_proceeds_eligibility() -> None:
    with pytest.raises(ValueError, match="eligibility"):
        fill_next_open(
            _orders(),
            OPEN,
            (Decimal("110"), Decimal("50")),
            Decimal("20"),
            None,
            split_pending=False,
        )


def test_rejects_fractional_holdings() -> None:
    with pytest.raises(ValueError, match="whole"):
        _orders(bil_shares=Decimal("14.5"))


def test_rejects_split() -> None:
    with pytest.raises(ValueError, match="split"):
        fill_next_open(
            _orders(),
            OPEN,
            (Decimal("110"), Decimal("50")),
            Decimal("20"),
            True,
            split_pending=True,
        )
