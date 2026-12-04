"""Check proposed whole-share SPY/BIL opening execution on synthetic inputs."""

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    localcontext,
)
from zoneinfo import ZoneInfo

_EASTERN = ZoneInfo("America/New_York")
_SYMBOLS = ("SPY", "BIL")
_COST = Decimal("0.0005")
_RESERVE = Decimal("0.005")
_ZERO = Decimal(0)
_ONE = Decimal(1)
_MAX_SHARES = 10**18
_MAX_ADJUSTED_EXPONENT = 18
_MAX_INPUT_SCALE = 36
_MAX_CASH_SCALE = 44
_MAX_CASH_ADJUSTED_EXPONENT = 36
# The widest close product combines both input scales and the reserve's three
# extra places. Cash adds at most two bounded gross sales, across 83 places.
_EXACT = Context(prec=128, traps=[DivisionByZero, Inexact, InvalidOperation, Overflow])


@dataclass(frozen=True)
class CloseOrder:
    """Keep signed share ceilings and reserve fixed before the opening prints."""

    next_session: date
    quantities: tuple[int, int]
    reserve: Decimal


@dataclass(frozen=True)
class Trade:
    """Record signed shares, slippage-adjusted unit price and total fee."""

    symbol: str
    shares: int
    price: Decimal
    fee: Decimal


@dataclass(frozen=True)
class OpenResult:
    """Track fills, canceled quantities, and separate cash balances."""

    trades: tuple[Trade, ...]
    filled: tuple[int, int]
    canceled: tuple[int, int]
    cash: Decimal
    unsettled_proceeds: Decimal


def _nonnegative(
    value: Decimal | None,
    max_scale: int = _MAX_INPUT_SCALE,
    max_adjusted: int = _MAX_ADJUSTED_EXPONENT,
) -> bool:
    return (
        isinstance(value, Decimal)
        and value.is_finite()
        and value >= 0
        and value.adjusted() <= max_adjusted
        and -max_scale <= value.as_tuple().exponent <= max_adjusted
    )


def _whole_shares(value: int) -> bool:
    return type(value) is int and -_MAX_SHARES <= value <= _MAX_SHARES


def size_at_close(
    *,
    decision_session: date,
    next_session: date,
    signal_session: date,
    spy_weight: Decimal,
    close_equity: Decimal,
    raw_closes: tuple[Decimal, Decimal],
    held: tuple[int, int],
) -> CloseOrder:
    """Size from the decision session using a caller-supplied regular calendar."""
    if signal_session != decision_session or next_session <= decision_session:
        raise ValueError("Expected a decision-session signal and a later next session")
    if not _nonnegative(spy_weight) or spy_weight > 1:
        raise ValueError("SPY weight must be finite and between zero and one")
    if not _nonnegative(close_equity) or close_equity == 0:
        raise ValueError("Close equity must be positive and within the decimal bounds")
    if len(raw_closes) != 2 or any(not _nonnegative(p) or p == 0 for p in raw_closes):
        raise ValueError("Expected two positive raw closing prices within the decimal bounds")
    if len(held) != 2 or any(not _whole_shares(shares) or shares < 0 for shares in held):
        raise ValueError("Expected two nonnegative whole-share holdings within the share bounds")
    with localcontext(_EXACT):
        reserve = close_equity * _RESERVE
        investable = close_equity - reserve
        spy = int(investable * spy_weight // raw_closes[0]) - held[0]
        bil = int(investable * (_ONE - spy_weight) // raw_closes[1]) - held[1]
    if not _whole_shares(spy) or not _whole_shares(bil):
        raise ValueError("Computed close order is outside the share bounds")
    return CloseOrder(next_session, (spy, bil), reserve)


def fill_next_open(
    order: CloseOrder,
    timestamp: datetime,
    raw_opens: tuple[Decimal | None, Decimal | None],
    settled_cash: Decimal,
    sale_proceeds_eligible: bool | None,
    *,
    split_pending: bool,
) -> OpenResult:
    """Apply sell orders before SPY then BIL buys, limited to spendable cash."""
    if (
        type(order.next_session) is not date
        or type(order.quantities) is not tuple
        or len(order.quantities) != 2
        or any(not _whole_shares(shares) for shares in order.quantities)
        or not _nonnegative(order.reserve, _MAX_INPUT_SCALE + 3)
    ):
        raise ValueError("Invalid close order session, quantities, or reserve")
    regular_open = datetime.combine(order.next_session, time(9, 30), _EASTERN)
    if timestamp.utcoffset() is None or timestamp != regular_open:
        raise ValueError("Expected the scheduled regular open")
    if split_pending is not False:
        raise ValueError("Unchanged share units are required for the synthetic split-free path")
    if type(sale_proceeds_eligible) is not bool:
        raise ValueError("Sale-proceeds eligibility must be explicit")
    spy_open, bil_open = raw_opens
    if (
        spy_open is None
        or bil_open is None
        or not _nonnegative(spy_open)
        or not _nonnegative(bil_open)
        or min(spy_open, bil_open) == 0
    ):
        raise ValueError("Expected two positive opening prints within the decimal bounds")
    if not _nonnegative(settled_cash, _MAX_CASH_SCALE, _MAX_CASH_ADJUSTED_EXPONENT):
        raise ValueError("Settled cash must be nonnegative and within the decimal bounds")

    cash = settled_cash
    unsettled = _ZERO
    trades = []
    filled = [0, 0]
    legs = tuple(zip(_SYMBOLS, (spy_open, bil_open), order.quantities, strict=True))

    with localcontext(_EXACT):
        for index, (symbol, raw_price, quantity) in enumerate(legs):
            if quantity >= 0:
                continue
            price = raw_price * (_ONE - _COST)
            gross = price * -quantity
            fee = gross * _COST
            if sale_proceeds_eligible:
                cash += gross - fee
            else:
                unsettled += gross - fee
            trades.append(Trade(symbol, quantity, price, fee))
            filled[index] = quantity

        for index, (symbol, raw_price, quantity) in enumerate(legs):
            if quantity <= 0:
                continue
            price = raw_price * (_ONE + _COST)
            cost_per_share = price * (_ONE + _COST)
            shares = min(quantity, int(max(_ZERO, cash - order.reserve) // cost_per_share))
            if shares:
                fee = price * shares * _COST
                cash -= cost_per_share * shares
                trades.append(Trade(symbol, shares, price, fee))
                filled[index] = shares

    if not all(
        _nonnegative(value, _MAX_CASH_SCALE, _MAX_CASH_ADJUSTED_EXPONENT)
        for value in (cash, unsettled)
    ):
        raise ValueError("Resulting cash exceeds the decimal bounds")
    canceled = (order.quantities[0] - filled[0], order.quantities[1] - filled[1])
    return OpenResult(tuple(trades), (filled[0], filled[1]), canceled, cash, unsettled)
