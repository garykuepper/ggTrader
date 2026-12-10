"""Check proposed whole-share SPY/BIL opening execution on synthetic inputs."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction
from zoneinfo import ZoneInfo

from volatility_signal import next_nyse_session

_EASTERN = ZoneInfo("America/New_York")
AMENDED_CUTOFF_TIME = time(20, 30)
FALLBACK_CUTOFF_TIME = time(9, 0)
_VALID_CUTOFF_TIMES = (time(20, 0), AMENDED_CUTOFF_TIME, FALLBACK_CUTOFF_TIME)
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
class SplitEvidence:
    """Assert one synthetic action with new shares per old share."""

    symbol: str
    new_shares: int
    old_shares: int
    effective_at: datetime
    available_at: datetime
    cash_in_lieu: bool | None

    def ratio(self) -> Fraction:
        """Return the validated share conversion factor."""
        if (
            self.symbol not in _SYMBOLS
            or not _whole_shares(self.new_shares)
            or not _whole_shares(self.old_shares)
            or min(self.new_shares, self.old_shares) <= 0
            or self.new_shares == self.old_shares
        ):
            raise ValueError("Invalid synthetic split symbol or share ratio")
        if self.cash_in_lieu is not False:
            raise ValueError("Synthetic split requires an explicit no-cash-in-lieu assertion")
        return Fraction(self.new_shares, self.old_shares)


@dataclass(frozen=True)
class SplitPosition:
    """Describe the affected synthetic lot and price reference before trading."""

    evidence: SplitEvidence
    shares: int
    total_basis: Decimal
    reference: Fraction


@dataclass(frozen=True)
class CloseOrder:
    """Keep signed share ceilings and reserve fixed before the opening prints."""

    next_session: date
    quantities: tuple[int, int]
    reserve: Decimal
    split: SplitPosition | None = None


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
    split: SplitEvidence | None = None,
    split_basis: Decimal | None = None,
    cutoff_time: time = time(20, 0),
    decision_cutoff: datetime | None = None,
) -> CloseOrder:
    """Size from the decision session using a caller-supplied regular calendar."""
    if signal_session != decision_session or next_session <= decision_session:
        raise ValueError("Expected a decision-session signal and a later next session")
    if (
        type(cutoff_time) is not time
        or cutoff_time.tzinfo is not None
        or cutoff_time not in _VALID_CUTOFF_TIMES
    ):
        raise ValueError("Invalid cutoff_time; expected 20:00, 20:30, or 09:00")
    if cutoff_time != time(20, 0) and next_session != next_nyse_session(decision_session):
        raise ValueError("next_session must be the exact next NYSE session")
    opening = datetime.combine(next_session, time(9, 30), _EASTERN)
    if decision_cutoff is not None:
        if not isinstance(decision_cutoff, datetime) or decision_cutoff.utcoffset() is None:
            raise ValueError("Decision cutoff must have a timezone")
        if cutoff_time == FALLBACK_CUTOFF_TIME:
            expected_cutoff = datetime.combine(
                next_nyse_session(decision_session), FALLBACK_CUTOFF_TIME, _EASTERN
            )
        else:
            expected_cutoff = datetime.combine(decision_session, cutoff_time, _EASTERN)
        if decision_cutoff.astimezone(UTC) != expected_cutoff.astimezone(UTC):
            raise ValueError("Invalid decision cutoff timing")
    if not _nonnegative(spy_weight) or spy_weight > 1:
        raise ValueError("SPY weight must be finite and between zero and one")
    if not _nonnegative(close_equity) or close_equity == 0:
        raise ValueError("Close equity must be positive and within the decimal bounds")
    if len(raw_closes) != 2 or any(not _nonnegative(p) or p == 0 for p in raw_closes):
        raise ValueError("Expected two positive raw closing prices within the decimal bounds")
    if len(held) != 2 or any(not _whole_shares(shares) or shares < 0 for shares in held):
        raise ValueError("Expected two nonnegative whole-share holdings within the share bounds")
    holdings = list(held)
    references = [Fraction(price) for price in raw_closes]
    position = None
    if split is not None:
        if decision_cutoff is not None:
            cutoff = decision_cutoff
        elif cutoff_time < time(9, 30):
            cutoff = datetime.combine(next_session, cutoff_time, _EASTERN)
        else:
            cutoff = datetime.combine(decision_session, cutoff_time, _EASTERN)
        if (
            not isinstance(split.effective_at, datetime)
            or split.effective_at.utcoffset() is None
            or split.effective_at.astimezone(UTC) != opening.astimezone(UTC)
            or not isinstance(split.available_at, datetime)
            or split.available_at.utcoffset() is None
            or split.available_at.astimezone(UTC) > cutoff.astimezone(UTC)
        ):
            raise ValueError("Synthetic split timing is invalid")
        ratio = split.ratio()
        leg = _SYMBOLS.index(split.symbol)
        post_shares = held[leg] * ratio
        if post_shares.denominator != 1:
            raise ValueError("Synthetic split cannot settle a fractional share entitlement")
        if not _whole_shares(post_shares.numerator):
            raise ValueError("Post-split holding exceeds the share bounds")
        if split_basis is None or not _nonnegative(split_basis) or (not held[leg] and split_basis):
            raise ValueError("Synthetic split requires valid total lot basis")
        holdings[leg] = post_shares.numerator
        references[leg] /= ratio
        position = SplitPosition(split, holdings[leg], split_basis, references[leg])
    elif split_basis is not None:
        raise ValueError("Split basis requires a synthetic split")

    with localcontext(_EXACT):
        reserve = close_equity * _RESERVE
        investable = close_equity - reserve
        spy = Fraction(investable * spy_weight) // references[0] - holdings[0]
        bil = Fraction(investable * (_ONE - spy_weight)) // references[1] - holdings[1]
    if not _whole_shares(spy) or not _whole_shares(bil):
        raise ValueError("Computed close order is outside the share bounds")
    return CloseOrder(next_session, (spy, bil), reserve, position)


def fill_next_open(
    order: CloseOrder,
    timestamp: datetime,
    raw_opens: tuple[Decimal | None, Decimal | None],
    settled_cash: Decimal,
    sale_proceeds_eligible: bool | None,
    *,
    split_pending: bool,
    confirmed_split: SplitEvidence | None = None,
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
    submitted_split = order.split.evidence if order.split is not None else None
    if confirmed_split is not None:
        if not isinstance(confirmed_split, SplitEvidence):
            raise ValueError("Invalid opening split confirmation")
        confirmed_split.ratio()
        if (
            not isinstance(confirmed_split.effective_at, datetime)
            or confirmed_split.effective_at.utcoffset() is None
            or confirmed_split.effective_at.astimezone(UTC) != regular_open.astimezone(UTC)
        ):
            raise ValueError("Opening split confirmation has the wrong effective time")
    if confirmed_split != submitted_split:
        raise ValueError("Opening split confirmation must match the submitted order")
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
