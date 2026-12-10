"""Check synthetic B5 next-open fills against precommitted hand cases."""

from datetime import date, datetime, time
from decimal import Decimal, localcontext
from zoneinfo import ZoneInfo

import pytest
from opening_execution import CloseOrder, SplitEvidence, fill_next_open, size_at_close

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


@pytest.mark.parametrize(
    ("cash", "reserve", "filled", "remaining", "buy"),
    [
        (
            "105.100024999999999999999999999",
            "5",
            (0, 1),
            "55.050012499999999999999999999",
            ("BIL", "50.025", "0.0250125"),
        ),
        ("105.100025", "5", (1, 0), "5", ("SPY", "100.05", "0.050025")),
        ("100.100025", "5", (0, 1), "50.0500125", ("BIL", "50.025", "0.0250125")),
        ("100.100025", "0", (1, 0), "0", ("SPY", "100.05", "0.050025")),
    ],
)
def test_buy_affordability_boundary(
    cash: str, reserve: str, filled: tuple[int, int], remaining: str, buy: tuple[str, str, str]
) -> None:
    order = CloseOrder(NEXT, _orders(bil_shares=0).quantities, Decimal(reserve))
    with localcontext() as context:
        context.prec = 28
        result = fill_next_open(
            order, OPEN, (Decimal("100"), Decimal("50")), Decimal(cash), True, split_pending=False
        )
    assert result.filled == filled
    assert result.canceled == (7 - filled[0], 4 - filled[1])
    assert result.cash == Decimal(remaining)
    assert result.unsettled_proceeds == 0
    (trade,) = result.trades
    assert (trade.symbol, trade.shares, trade.price, trade.fee) == (
        buy[0],
        1,
        Decimal(buy[1]),
        Decimal(buy[2]),
    )


@pytest.mark.parametrize(
    "order",
    [
        CloseOrder(NEXT, (7, 4), Decimal("-5")),
        CloseOrder(NEXT, (7, 4), Decimal("1e-1000000")),
        CloseOrder(NEXT, (7, True), Decimal("5")),
        CloseOrder(NEXT, (7, 10**40), Decimal("5")),
    ],
)
def test_rejects_invalid_submitted_order(order: CloseOrder) -> None:
    with pytest.raises(ValueError, match="order"):
        fill_next_open(
            order, OPEN, (Decimal("100"), Decimal("50")), Decimal("1000"), True, split_pending=False
        )


def test_affordability_handles_wide_cash_to_price_ratio() -> None:
    result = fill_next_open(
        _orders(bil_shares=0),
        OPEN,
        (Decimal("1e-30"), Decimal("50")),
        Decimal("1000"),
        True,
        split_pending=False,
    )
    assert result.filled == (7, 4)
    assert result.trades[0].price == Decimal("1.0005e-30")
    assert result.trades[0].fee == Decimal("3.50175e-33")
    assert result.cash == Decimal("799.79994999999999999999999999999299299825")
    next_result = fill_next_open(
        _orders(bil_shares=0),
        OPEN,
        (Decimal("1e-30"), Decimal("50")),
        result.cash,
        True,
        split_pending=False,
    )
    assert next_result.filled == (7, 4)
    assert next_result.cash == Decimal("599.59989999999999999999999999998598599650")


@pytest.mark.parametrize("eligible", [True, False])
def test_sale_proceeds_outside_cash_bounds_fail_closed(eligible: bool) -> None:
    order = CloseOrder(NEXT, (-(10**18), -(10**18)), Decimal("0"))
    with pytest.raises(ValueError, match="Resulting cash"):
        fill_next_open(
            order,
            OPEN,
            (Decimal("9e18"), Decimal("9e18")),
            Decimal("0"),
            eligible,
            split_pending=False,
        )


def test_close_sizing_is_independent_of_caller_precision() -> None:
    with localcontext() as context:
        context.prec = 1
        order = _orders(bil_shares=0)
    assert order.quantities == (7, 4)
    assert order.reserve == Decimal("5")


def test_early_close_and_0900_fallback_split_cutoff() -> None:
    early_decision = date(2027, 11, 26)
    next_open_day = date(2027, 11, 29)
    effective_at = datetime(2027, 11, 29, 9, 30, tzinfo=EASTERN)

    evening_split = SplitEvidence(
        "BIL",
        2,
        1,
        effective_at,
        datetime(2027, 11, 26, 20, 30, tzinfo=EASTERN),
        False,
    )
    evening_order = size_at_close(
        decision_session=early_decision,
        next_session=next_open_day,
        signal_session=early_decision,
        spy_weight=Decimal("0.25"),
        close_equity=Decimal("1000"),
        raw_closes=(Decimal("102"), Decimal("100")),
        held=(0, 4),
        split=evening_split,
        split_basis=Decimal("400"),
        cutoff_time=time(20, 30),
    )
    assert evening_order.split is not None
    assert evening_order.split.shares == 8

    morning_split = SplitEvidence(
        "BIL",
        2,
        1,
        effective_at,
        datetime(2027, 11, 29, 9, 0, tzinfo=EASTERN),
        False,
    )
    order = size_at_close(
        decision_session=early_decision,
        next_session=next_open_day,
        signal_session=early_decision,
        spy_weight=Decimal("0.25"),
        close_equity=Decimal("1000"),
        raw_closes=(Decimal("102"), Decimal("100")),
        held=(0, 4),
        split=morning_split,
        split_basis=Decimal("400"),
        cutoff_time=time(9, 0),
    )
    assert order.split is not None
    assert order.split.shares == 8

    late_morning_split = SplitEvidence(
        "BIL",
        2,
        1,
        effective_at,
        datetime(2027, 11, 29, 9, 0, 1, tzinfo=EASTERN),
        False,
    )
    with pytest.raises(ValueError, match="split timing"):
        size_at_close(
            decision_session=early_decision,
            next_session=next_open_day,
            signal_session=early_decision,
            spy_weight=Decimal("0.25"),
            close_equity=Decimal("1000"),
            raw_closes=(Decimal("102"), Decimal("100")),
            held=(0, 4),
            split=late_morning_split,
            split_basis=Decimal("400"),
            cutoff_time=time(9, 0),
        )

    with pytest.raises(ValueError, match="cutoff"):
        size_at_close(
            decision_session=early_decision,
            next_session=next_open_day,
            signal_session=early_decision,
            spy_weight=Decimal("0.25"),
            close_equity=Decimal("1000"),
            raw_closes=(Decimal("102"), Decimal("100")),
            held=(0, 4),
            split=morning_split,
            split_basis=Decimal("400"),
            decision_cutoff=effective_at,
        )


def test_size_at_close_rejects_arbitrary_decision_cutoff_and_cutoff_time() -> None:
    early_decision = date(2027, 11, 26)
    next_open_day = date(2027, 11, 29)

    with pytest.raises(ValueError, match="cutoff_time"):
        size_at_close(
            decision_session=early_decision,
            next_session=next_open_day,
            signal_session=early_decision,
            spy_weight=Decimal("0.25"),
            close_equity=Decimal("1000"),
            raw_closes=(Decimal("102"), Decimal("100")),
            held=(0, 4),
            cutoff_time=time(19, 0),
        )

    with pytest.raises(ValueError, match="cutoff"):
        size_at_close(
            decision_session=early_decision,
            next_session=next_open_day,
            signal_session=early_decision,
            spy_weight=Decimal("0.25"),
            close_equity=Decimal("1000"),
            raw_closes=(Decimal("102"), Decimal("100")),
            held=(0, 4),
            cutoff_time=time(9, 0),
            decision_cutoff=datetime(2027, 11, 29, 9, 0, 1, tzinfo=EASTERN),
        )

    with pytest.raises(ValueError, match="cutoff"):
        size_at_close(
            decision_session=early_decision,
            next_session=next_open_day,
            signal_session=early_decision,
            spy_weight=Decimal("0.25"),
            close_equity=Decimal("1000"),
            raw_closes=(Decimal("102"), Decimal("100")),
            held=(0, 4),
            cutoff_time=time(20, 30),
            decision_cutoff=datetime(2027, 11, 26, 20, 30, 1, tzinfo=EASTERN),
        )
