"""Check the synthetic B5 decision and its next-open fill end to end."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest
from opening_execution import SplitEvidence, Trade, fill_next_open, size_at_close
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


@pytest.mark.parametrize(
    ("symbol", "ratio", "held", "basis", "post_shares", "reference", "expected"),
    [
        ("SPY", (2, 1), (3, 0), "210", 6, Fraction(50), (-2, 14)),
        ("SPY", (3, 1), (3, 0), "210", 9, Fraction(100, 3), (-2, 14)),
        ("BIL", (1, 2), (0, 4), "160", 2, Fraction(100), (2, 5)),
    ],
)
def test_split_sizing_in_post_split_units(
    history: tuple[list[date], list[DatedReturn]],
    symbol: str,
    ratio: tuple[int, int],
    held: tuple[int, int],
    basis: str,
    post_shares: int,
    reference: Fraction,
    expected: tuple[int, int],
) -> None:
    action = SplitEvidence(symbol, *ratio, OPEN.event_at, CUTOFF, False)
    close = replace(CLOSE, split_pending=True, split=action)
    _, order = prepare_synthetic_order(
        *history, DECISION, CUTOFF, close, CASH, held, split_basis=Decimal(basis)
    )

    assert order.quantities == expected
    assert order.reserve == Decimal("5")
    assert order.split is not None
    assert order.split.shares == post_shares
    assert order.split.total_basis == Decimal(basis)
    assert order.split.reference == reference

    opening = replace(OPEN, split_pending=True, split=action, prices=(Decimal("55"), Decimal("50")))
    fill = fill_synthetic_open(order, opening, Decimal("700"), sale_proceeds_eligible=True)
    assert fill.filled == expected
    if ratio == (2, 1):
        assert fill.cash == Decimal("109.1898525")

    alternate = replace(opening, prices=(Decimal("500"), Decimal("100")))
    alt_fill = fill_synthetic_open(order, alternate, Decimal("700"), sale_proceeds_eligible=True)
    if ratio == (1, 2):
        assert alt_fill.filled == (1, 1)
        assert alt_fill.canceled == (1, 4)
    assert (
        tuple(sum(pair) for pair in zip(alt_fill.filled, alt_fill.canceled, strict=True))
        == expected
    )


@pytest.mark.parametrize(
    ("changes", "holding", "basis", "message"),
    [
        ({"available_at": CUTOFF + timedelta(seconds=1)}, 4, "160", "evidence"),
        ({"available_at": CUTOFF.replace(tzinfo=None)}, 4, "160", "evidence"),
        ({"effective_at": OPEN.event_at + timedelta(days=1)}, 4, "160", "evidence"),
        ({"new_shares": 0}, 4, "160", "ratio"),
        ({"old_shares": True}, 4, "160", "ratio"),
        ({"cash_in_lieu": True}, 4, "160", "cash-in-lieu"),
        ({"cash_in_lieu": None}, 4, "160", "cash-in-lieu"),
        ({}, 3, "160", "fractional"),
        ({}, 4, None, "basis"),
        ({}, 0, "160", "basis"),
    ],
)
def test_unsupported_split_rejected_before_sizing(
    history: tuple[list[date], list[DatedReturn]],
    changes: dict[str, object],
    holding: int,
    basis: str | None,
    message: str,
) -> None:
    action = replace(SplitEvidence("BIL", 1, 2, OPEN.event_at, CUTOFF, False), **changes)
    close = replace(CLOSE, split_pending=True, split=action)
    with pytest.raises(ValueError, match=message):
        prepare_synthetic_order(
            *history,
            DECISION,
            CUTOFF,
            close,
            CASH,
            (0, holding),
            split_basis=Decimal(basis) if basis is not None else None,
        )


def test_open_must_confirm_submitted_split(history: tuple[list[date], list[DatedReturn]]) -> None:
    action = SplitEvidence("SPY", 2, 1, OPEN.event_at, CUTOFF, False)
    close = replace(CLOSE, split_pending=True, split=action)
    _, order = prepare_synthetic_order(
        *history, DECISION, CUTOFF, close, CASH, (0, 0), split_basis=Decimal("0")
    )
    for opening in (
        OPEN,
        replace(OPEN, split=action),
        replace(OPEN, split_pending=True, split=replace(action, new_shares=3)),
    ):
        with pytest.raises(ValueError, match="split"):
            fill_synthetic_open(order, opening, CASH, sale_proceeds_eligible=True)


def test_low_level_split_requires_timely_and_confirmed_evidence() -> None:
    action = SplitEvidence("BIL", 1, 2, OPEN.event_at, CUTOFF, False)
    inputs = dict(
        decision_session=DECISION,
        next_session=NEXT,
        signal_session=DECISION,
        spy_weight=Decimal("0.25"),
        close_equity=CASH,
        raw_closes=CLOSE.prices,
        held=(0, 4),
        split_basis=Decimal("160"),
    )
    for invalid in (
        replace(action, effective_at=action.effective_at + timedelta(days=1)),
        replace(action, available_at=action.available_at + timedelta(seconds=1)),
    ):
        with pytest.raises(ValueError, match="split timing"):
            size_at_close(**inputs, split=invalid)
    order = size_at_close(**inputs, split=action)
    with pytest.raises(ValueError, match="split confirmation"):
        fill_next_open(order, OPEN.event_at, OPEN.prices, CASH, True, split_pending=False)
    for invalid in (replace(action, new_shares=True), replace(action, cash_in_lieu=0)):
        with pytest.raises(ValueError, match="split|cash-in-lieu"):
            fill_next_open(
                order,
                OPEN.event_at,
                OPEN.prices,
                CASH,
                True,
                split_pending=False,
                confirmed_split=invalid,
            )
    later_order = replace(order, next_session=NEXT + timedelta(days=1))
    later_open = OPEN.event_at + timedelta(days=1)
    with pytest.raises(ValueError, match="effective time"):
        fill_next_open(
            later_order,
            later_open,
            OPEN.prices,
            CASH,
            True,
            split_pending=False,
            confirmed_split=action,
        )
