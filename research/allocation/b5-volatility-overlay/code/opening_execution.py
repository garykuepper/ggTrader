"""Check proposed whole-share SPY/BIL opening execution on synthetic inputs."""

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

_EASTERN = ZoneInfo("America/New_York")
_SYMBOLS = ("SPY", "BIL")
_COST = Decimal("0.0005")
_RESERVE = Decimal("0.005")
_ZERO = Decimal(0)
_ONE = Decimal(1)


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


def _nonnegative(value: Decimal | None) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value >= 0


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
        raise ValueError("Close equity must be finite and positive")
    if len(raw_closes) != 2 or any(not _nonnegative(p) or p == 0 for p in raw_closes):
        raise ValueError("Expected two finite positive raw closing prices")
    if len(held) != 2 or any(type(shares) is not int or shares < 0 for shares in held):
        raise ValueError("Expected two nonnegative whole-share holdings")
    reserve = close_equity * _RESERVE
    investable = close_equity - reserve
    spy = int(investable * spy_weight // raw_closes[0]) - held[0]
    bil = int(investable * (_ONE - spy_weight) // raw_closes[1]) - held[1]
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
        raise ValueError("Expected two finite positive opening prints")
    if not _nonnegative(settled_cash):
        raise ValueError("Settled cash must be finite and nonnegative")

    cash = settled_cash
    unsettled = _ZERO
    trades = []
    filled = [0, 0]
    legs = tuple(zip(_SYMBOLS, (spy_open, bil_open), order.quantities, strict=True))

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

    canceled = (order.quantities[0] - filled[0], order.quantities[1] - filled[1])
    return OpenResult(tuple(trades), (filled[0], filled[1]), canceled, cash, unsettled)
