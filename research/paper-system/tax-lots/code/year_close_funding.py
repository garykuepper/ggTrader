"""Close a synthetic year and fund a specified payment atomically."""

import math
from copy import deepcopy
from dataclasses import dataclass

import pandas as pd
from opening_history import OpeningBook, _day, _symbol

# Absolute dollar tolerance for a payment shortfall caused by float arithmetic.
CASH_ROUNDOFF_TOLERANCE = 1e-10


@dataclass(frozen=True)
class FundingSale:
    """Supply one already decided sale and its execution cost."""

    symbol: str
    qty: float
    price: float
    cost_rate: float
    date: str


@dataclass(frozen=True)
class FundingDividend:
    """Supply a dated dividend and its caller-determined tax classification."""

    symbol: str
    per_share: float
    qualified: bool
    date: str
    entitled_shares: float | None = None


def close_and_fund(
    book: OpeningBook,
    year: int,
    payment: float,
    sales: list[FundingSale],
    payment_date: str,
    max_sales: int,
    *,
    dividends: list[FundingDividend] | None = None,
) -> float:
    """Commit the annual close, explicit fills and payment together or not at all."""
    if getattr(book._book, "_sealed", False):
        raise ValueError("Terminal book is sealed")
    if type(year) is not int or type(max_sales) is not int or max_sales < 0:
        raise ValueError("Year and nonnegative sale limit must be integers")
    if len(sales) > max_sales:
        raise ValueError("Funding sale limit exceeded; no convergence")
    end = pd.Timestamp(year=year, month=12, day=31)
    paid_on = _day(payment_date)
    if book._book._boundary > end or paid_on <= end or paid_on.year != year + 1:
        raise ValueError("Year close and payment chronology is invalid")
    if any(assessed > year for assessed in book._book._assessments):
        raise ValueError("A later year was already assessed")
    opening = next(event for event in book.events if event.kind == "opening_history")
    assessments = {
        event.payload["year"]: event for event in book.events if event.kind == "tax_assessment"
    }
    for prior_year in range(opening.date.year, year + 1):
        assessment = assessments.get(prior_year)
        expected_date = pd.Timestamp(year=prior_year, month=12, day=31)
        if (prior_year < year and assessment is None) or (
            assessment is not None and assessment.date != expected_date
        ):
            raise ValueError(f"Missing or incorrectly dated assessment for {prior_year}")
        if assessment is not None and any(
            event.date == expected_date
            and event.seq > assessment.seq
            and event.kind
            in {
                "buy",
                "sell",
                "split",
                "rename",
                "qualified_dividend",
                "unqualified_dividend",
                "interest",
                "tax_payment",
            }
            for event in book.events
        ):
            raise ValueError(f"Assessment precedes a year-end action for {prior_year}")
    previous = end
    for sale in sales:
        if not isinstance(sale, FundingSale):
            raise ValueError("Unsupported funding action")
        _symbol(sale.symbol)
        date = _day(sale.date)
        if date <= end or date < previous or date > paid_on:
            raise ValueError("Funding sale chronology is invalid")
        if not math.isfinite(sale.cost_rate) or not 0 <= sale.cost_rate < 1:
            raise ValueError("Sale cost rate must be finite and in [0, 1)")
        if not math.isfinite(sale.price) or sale.price <= 0:
            raise ValueError("Sale price must be finite and positive")
        previous = date
    dividends = dividends or []
    for dividend in dividends:
        if not isinstance(dividend, FundingDividend) or type(dividend.qualified) is not bool:
            raise ValueError("Unsupported funding action or dividend classification")
        _symbol(dividend.symbol)
        date = _day(dividend.date)
        if date <= end or date > paid_on:
            raise ValueError("Funding dividend chronology is invalid")
    if any(
        sale.symbol == dividend.symbol and _day(sale.date) < _day(dividend.date)
        for sale in sales
        for dividend in dividends
    ):
        raise ValueError("Dividend entitlement after a funding sale is unsupported")
    if {_day(sale.date) for sale in sales} & {_day(dividend.date) for dividend in dividends}:
        raise ValueError("Dividend and funding sale on the same day have ambiguous order")
    pending = book._receivables()
    if any(
        not isinstance(item.get("source"), str)
        or not item["source"].strip()
        or item["source"].strip().casefold() == "unknown"
        for item in pending.values()
    ):
        raise ValueError("Receivable source is unknown")
    payments = [(_day(item["payable"]), identifier) for identifier, item in pending.items()]
    if any(date <= end for date, _ in payments):
        raise ValueError("Receivable due before assessment must already be paid")
    due = [(date, identifier) for date, identifier in payments if date <= paid_on]
    occupied = {_day(action.date) for action in [*sales, *dividends]} | {paid_on}
    if any(date in occupied for date, _ in due) or len({date for date, _ in due}) != len(due):
        raise ValueError("Receivable payment order is ambiguous")
    actions = sorted(
        [(_day(action.date), action) for action in [*sales, *dividends]] + due,
        key=lambda action: action[0],
    )
    memo = {id(sale.realization): sale.realization for sale in book._book._sales}
    candidate = deepcopy(book, memo)
    _check_balances(candidate)
    assessed = candidate.year_end(year, end)
    for date, sale in actions:
        if isinstance(sale, str):
            candidate.pay_dividend(sale, date)
            _check_balances(candidate)
            continue
        if isinstance(sale, FundingDividend):
            held = sum(lot.qty for lot in candidate._book._lots if lot.symbol == sale.symbol)
            if (
                sale.entitled_shares is None
                or not math.isfinite(sale.entitled_shares)
                or sale.entitled_shares < 0
                or not math.isclose(sale.entitled_shares, held, rel_tol=1e-12, abs_tol=0.0)
            ):
                raise ValueError("Dividend entitlement must match held shares")
            candidate.dividend(sale.symbol, sale.per_share, date, sale.qualified)
            _check_balances(candidate)
            continue
        candidate._book._append(
            "funding_sale",
            date,
            {
                "symbol": sale.symbol,
                "qty": sale.qty,
                "price": sale.price,
                "cost_rate": sale.cost_rate,
            },
        )
        candidate.sell(sale.symbol, sale.qty, sale.price * (1 - sale.cost_rate), date)
        _check_balances(candidate)
    _check_balances(candidate)
    if candidate.cash < payment and payment - candidate.cash <= CASH_ROUNDOFF_TOLERANCE:
        correction = payment - candidate.cash
        candidate._book._append(
            "cash_roundoff", paid_on, {"amount": correction, "target_cash": payment}
        )
        candidate._book.cash = payment
    candidate.pay_tax(payment, paid_on)
    _check_balances(candidate)
    book._book.__dict__.update(candidate._book.__dict__)
    return assessed


def _check_balances(book: OpeningBook) -> None:
    """Reject nonfinite aggregate cash, tax, and yearly tax components."""
    ledger = book._book
    amounts = [ledger.cash, ledger._paid, sum(ledger._assessments.values())]
    for result in ledger._taxes().values():
        amounts.extend(vars(result).values())
        amounts.append(result.total)
    if not all(math.isfinite(amount) for amount in amounts):
        raise ValueError("nonfinite aggregate balance")
