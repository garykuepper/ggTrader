"""Check the synthetic B5 decision and its next-open fill end to end."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pytest
from opening_execution import Trade
from signal_to_open import MarketEvidence, fill_synthetic_open, prepare_synthetic_order
from volatility_signal import EASTERN, DatedReturn

pytestmark = pytest.mark.study
PRIOR = date(2025, 1, 14)
DECISION = date(2025, 1, 15)
NEXT = date(2025, 1, 16)
CUTOFF = datetime.combine(DECISION, time(20), EASTERN)
CLOSE = MarketEvidence(
    datetime.combine(DECISION, time(16), EASTERN),
    datetime.combine(DECISION, time(16), EASTERN),
    (Decimal("100"), Decimal("50")),
    False,
)
OPEN = MarketEvidence(
    datetime.combine(NEXT, time(9, 30), EASTERN),
    datetime.combine(NEXT, time(9, 30), EASTERN),
    (Decimal("125"), Decimal("75")),
    False,
)
CASH = Decimal("1000")


@pytest.fixture
def history() -> tuple[list[date], list[DatedReturn]]:
    """Build the declared synthetic sessions and the precommitted pulse series."""
    start = date(2024, 1, 1)
    days = (start + timedelta(days=i) for i in range((NEXT - start).days + 1))
    sessions = [day for day in days if day.weekday() < 5]
    rows = [
        DatedReturn(
            session,
            datetime.combine(session, time(16), EASTERN),
            0.25 if i == 271 else 0.125 if i % 21 == 19 else 0.0,
        )
        for i, session in enumerate(sessions[1:-1])
    ]
    return sessions, rows


def test_previous_close_sets_orders_before_open(
    history: tuple[list[date], list[DatedReturn]],
) -> None:
    signal, order = prepare_synthetic_order(*history, DECISION, CUTOFF, CLOSE, CASH, (0, 0))

    assert signal.available_at == CUTOFF
    assert signal.estimate_count == 252
    assert signal.annualized_variance == pytest.approx(0.75)
    assert signal.expanding_median == pytest.approx(0.1875)
    assert signal.spy_weight == pytest.approx(0.25)
    assert order.next_session == NEXT
    assert order.quantities == (2, 14)
    assert order.reserve == Decimal("5")

    fill = fill_synthetic_open(order, OPEN, CASH, sale_proceeds_eligible=True)
    assert fill.trades == (
        Trade("SPY", 2, Decimal("125.0625"), Decimal("0.12506250")),
        Trade("BIL", 9, Decimal("75.0375"), Decimal("0.33766875")),
    )
    assert fill.filled == (2, 9)
    assert fill.canceled == (0, 5)
    assert fill.cash == Decimal("74.07476875")
    assert fill.cash >= order.reserve

    reserve_open = replace(OPEN, prices=(Decimal("125"), Decimal("74.50")))
    reserve_fill = fill_synthetic_open(order, reserve_open, CASH, sale_proceeds_eligible=True)
    assert reserve_fill.filled == (2, 9)
    assert reserve_fill.canceled == (0, 5)
    assert reserve_fill.cash == Decimal("78.5792698750")

    cheaper_open = replace(OPEN, prices=(Decimal("80"), Decimal("40")))
    alternate_fill = fill_synthetic_open(order, cheaper_open, CASH, sale_proceeds_eligible=True)
    assert alternate_fill.filled == order.quantities == (2, 14)
    assert alternate_fill.canceled == (0, 0)


def test_prior_session_cannot_order_with_only_251_estimates(
    history: tuple[list[date], list[DatedReturn]],
) -> None:
    cutoff = datetime.combine(PRIOR, time(20), EASTERN)
    close = replace(
        CLOSE,
        event_at=datetime.combine(PRIOR, time(16), EASTERN),
        available_at=datetime.combine(PRIOR, time(16), EASTERN),
    )
    with pytest.raises(ValueError, match="252"):
        prepare_synthetic_order(*history, PRIOR, cutoff, close, CASH, (0, 0))


@pytest.mark.parametrize(
    ("close", "message"),
    [
        (None, "close evidence"),
        (replace(CLOSE, event_at=CLOSE.event_at - timedelta(days=1)), "close evidence"),
        (replace(CLOSE, available_at=CUTOFF + timedelta(seconds=1)), "close evidence"),
        (replace(CLOSE, available_at=CLOSE.available_at - timedelta(seconds=1)), "close evidence"),
        (replace(CLOSE, split_pending=None), "split"),
        (replace(CLOSE, split_pending=True), "split"),
    ],
)
def test_require_timely_split_free_close_evidence(
    history: tuple[list[date], list[DatedReturn]], close: MarketEvidence | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        prepare_synthetic_order(*history, DECISION, CUTOFF, close, CASH, (0, 0))


@pytest.mark.parametrize(
    ("opening", "message"),
    [
        (None, "opening evidence"),
        (replace(OPEN, event_at=CLOSE.event_at), "opening evidence"),
        (replace(OPEN, available_at=OPEN.available_at + timedelta(seconds=1)), "opening evidence"),
        (replace(OPEN, available_at=OPEN.available_at - timedelta(seconds=1)), "opening evidence"),
        (replace(OPEN, split_pending=None), "split"),
        (replace(OPEN, split_pending=True), "split"),
    ],
)
def test_require_timely_split_free_opening_evidence(
    history: tuple[list[date], list[DatedReturn]], opening: MarketEvidence | None, message: str
) -> None:
    _, order = prepare_synthetic_order(*history, DECISION, CUTOFF, CLOSE, CASH, (0, 0))
    with pytest.raises(ValueError, match=message):
        fill_synthetic_open(order, opening, CASH, sale_proceeds_eligible=True)


def test_unavailable_return_cannot_reach_order(
    history: tuple[list[date], list[DatedReturn]],
) -> None:
    sessions, rows = history
    with pytest.raises(ValueError, match="missing return"):
        prepare_synthetic_order(sessions, rows[:-1], DECISION, CUTOFF, CLOSE, CASH, (0, 0))
    rows[-1] = replace(rows[-1], available_at=CUTOFF + timedelta(seconds=1))
    with pytest.raises(ValueError, match="return availability"):
        prepare_synthetic_order(sessions, rows, DECISION, CUTOFF, CLOSE, CASH, (0, 0))
    with pytest.raises(ValueError, match="decision cutoff"):
        prepare_synthetic_order(
            sessions, rows, DECISION, CUTOFF - timedelta(seconds=1), CLOSE, CASH, (0, 0)
        )
