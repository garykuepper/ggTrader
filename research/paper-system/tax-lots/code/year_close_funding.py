"""Close a synthetic year and fund a specified payment atomically."""

import math
from copy import deepcopy
from dataclasses import dataclass

import pandas as pd
from opening_history import OpeningBook, _day, _symbol


@dataclass(frozen=True)
class FundingSale:
    """Supply one already decided sale and its execution cost."""

    symbol: str
    qty: float
    price: float
    cost_rate: float
    date: str


def close_and_fund(
    book: OpeningBook,
    year: int,
    payment: float,
    sales: list[FundingSale],
    payment_date: str,
    max_sales: int,
) -> float:
    """Commit the annual close, explicit fills and payment together or not at all."""
    if type(year) is not int or type(max_sales) is not int or max_sales < 0:
        raise ValueError("Year and nonnegative sale limit must be integers")
    if len(sales) > max_sales:
        raise ValueError("Funding sale limit exceeded; no convergence")
    end = pd.Timestamp(year=year, month=12, day=31)
    paid_on = _day(payment_date)
    if book._book._boundary > end or paid_on <= end:
        raise ValueError("Year close and payment chronology is invalid")
    if any(assessed > year for assessed in book._book._assessments):
        raise ValueError("A later year was already assessed")
    previous = end
    for sale in sales:
        _symbol(sale.symbol)
        date = _day(sale.date)
        if date <= end or date < previous or date > paid_on:
            raise ValueError("Funding sale chronology is invalid")
        if not math.isfinite(sale.cost_rate) or not 0 <= sale.cost_rate < 1:
            raise ValueError("Sale cost rate must be finite and in [0, 1)")
        if not math.isfinite(sale.price) or sale.price <= 0:
            raise ValueError("Sale price must be finite and positive")
        previous = date
    memo = {id(sale.realization): sale.realization for sale in book._book._sales}
    candidate = deepcopy(book, memo)
    assessed = candidate.year_end(year, end)
    for sale in sales:
        date = _day(sale.date)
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
    candidate.pay_tax(payment, paid_on)
    book._book.__dict__.update(candidate._book.__dict__)
    return assessed
