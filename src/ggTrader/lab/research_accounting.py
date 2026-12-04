"""Own a limited synthetic research account with pinned fill inputs."""

import math
import re
from copy import deepcopy
from dataclasses import asdict
from datetime import date
from typing import Any

import pandas as pd

from ggTrader.lab.research_tax_lots_v1 import (
    REL_TOL,
    WASH_WINDOW,
    LedgerEvent,
    TaxLotBook,
    TaxParams,
    _Lot,
)


def _check_share_totals(book: TaxLotBook) -> None:
    """Reject positions whose combined share count cannot be represented."""
    totals: dict[str, float] = {}
    for lot in book._lots:
        totals[lot.symbol] = totals.get(lot.symbol, 0.0) + lot.qty
        if not math.isfinite(totals[lot.symbol]):
            raise ValueError("nonfinite aggregate share quantity")


def _check_tax_totals(book: TaxLotBook) -> None:
    """Reject annual taxable buckets that overflow despite finite fills."""
    totals: dict[tuple[int, str], float] = {}
    for sale in book._sales:
        key = (sale.realization.date.year, sale.realization.term)
        totals[key] = totals.get(key, 0.0) + sale.realization.gain + sale.disallowed
    for when, kind, value in book._income:
        key = (when.year, kind)
        totals[key] = totals.get(key, 0.0) + value
    if any(not math.isfinite(value) for value in totals.values()):
        raise ValueError("nonfinite aggregate tax bucket")


def _fund_sale(book: TaxLotBook, sale: dict[str, Any], previous: date, payment: date) -> date:
    """Stage one dated, costed funding sale with no loss or amendment."""
    if not isinstance(sale, dict) or set(sale) != {"symbol", "qty", "price", "cost", "date"}:
        raise ValueError("Invalid funding sale")
    try:
        sale_day = date.fromisoformat(sale["date"])
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid funding date") from error
    if sale_day.isoformat() != sale["date"] or not previous <= sale_day <= payment:
        raise ValueError("Funding sales must be chronological and precede payment")
    symbol, qty, price, cost = sale["symbol"], sale["qty"], sale["price"], sale["cost"]
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("Invalid funding symbol")
    if (
        any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in (qty, price, cost)
        )
        or qty <= 0
        or price < 0
        or not 0 <= cost <= qty * price
        or not math.isfinite(qty * price)
    ):
        raise ValueError("Invalid funding amounts")
    events_before = len(book.events)
    realized = book.sell(symbol, qty, (qty * price - cost) / qty, pd.Timestamp(sale_day))
    _check_tax_totals(book)
    if any(item.gain < 0 for item in realized) or any(
        event.kind in ("wash_adjustment", "tax_adjustment") for event in book.events[events_before:]
    ):
        raise ValueError("Funding losses and amendments are unsupported")
    if not math.isfinite(book.cash):
        raise ValueError("Funding sale would produce nonfinite cash")
    book._append("funding_cost", pd.Timestamp(sale_day), {"gross": qty * price, "cost": cost})
    return sale_day


class ResearchAccounting:
    """Run same-year cash fills and final tax settlement; other actions are unsupported."""

    def __init__(self, cash: float, source_pin: str) -> None:
        """Open an empty synthetic account with one fixed source identifier."""
        if isinstance(cash, bool):
            raise ValueError("Cash must be numeric, not boolean")
        if not isinstance(source_pin, str) or not source_pin.strip():
            raise ValueError("A source pin is required")
        self._source_pin = source_pin
        self._book = TaxLotBook(TaxParams(), cash=cash)
        self._date: date | None = None
        self._closed = False

    @classmethod
    def from_lots(
        cls,
        cash: float,
        source_pin: str,
        start: str,
        lots: list[dict[str, Any]],
        no_prior_tax_or_pending_wash: bool,
        complete_opening: bool,
        no_prior_wash_adjustments: bool,
    ) -> "ResearchAccounting":
        """Seed attested complete lots with per-share basis and original identities."""
        if (
            no_prior_tax_or_pending_wash is not True
            or complete_opening is not True
            or no_prior_wash_adjustments is not True
        ):
            raise ValueError("Complete opening and zero prior tax and wash attestation required")
        account = cls(cash, source_pin)
        day = account._check(start, source_pin)
        ids = set()
        purchase_days = set()
        if not isinstance(lots, list):
            raise ValueError("Opening lots must be a list")
        for item in lots:
            if not isinstance(item, dict) or set(item) != {"id", "symbol", "qty", "basis", "date"}:
                raise ValueError("Invalid opening lot")
            ident, symbol = item["id"], item["symbol"]
            if (
                not isinstance(ident, str)
                or not ident.strip()
                or ident in ids
                or re.fullmatch(r"L[0-9]{6,}", ident)
                or not isinstance(symbol, str)
                or not re.fullmatch(r"[A-Z0-9-]+", symbol)
            ):
                raise ValueError("Invalid opening lot identity or symbol")
            ids.add(ident)
            qty, basis = item["qty"], item["basis"]
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in (qty, basis)
            ):
                raise ValueError("Invalid opening lot amounts")
            if not math.isfinite(qty) or qty <= 0 or not math.isfinite(basis) or basis < 0:
                raise ValueError("Invalid opening lot amounts")
            try:
                acquired = date.fromisoformat(item["date"])
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid lot date") from error
            if acquired.isoformat() != item["date"] or acquired >= day:
                raise ValueError("Invalid lot date")
            if (symbol, acquired) in purchase_days:
                raise ValueError("Same-day purchase order is unsupported")
            purchase_days.add((symbol, acquired))
            timestamp = pd.Timestamp(acquired)
            account._book._lots.append(_Lot(ident, symbol, qty, basis, timestamp, timestamp))
        if not math.isfinite(sum(lot.qty * lot.per_share for lot in account._book._lots)):
            raise ValueError("Nonfinite aggregate opening basis")
        _check_share_totals(account._book)
        account._book._append(
            "opening_lots",
            pd.Timestamp(day),
            {
                "lots": lots,
                "source": source_pin,
                "cash": cash,
                "complete_opening": complete_opening,
                "no_prior_tax_or_pending_wash": no_prior_tax_or_pending_wash,
                "no_prior_wash_adjustments": no_prior_wash_adjustments,
                "tax_params": asdict(account._book.params),
            },
        )
        account._date = day
        return account

    def _check(self, value: str, source_pin: str) -> date:
        """Reject unsupported dates and source revisions before mutation."""
        if source_pin != self._source_pin:
            raise ValueError("Mismatched source pin")
        if self._closed:
            raise ValueError("Account is closed")
        if not isinstance(value, str):
            raise ValueError("Date must be ISO YYYY-MM-DD")
        try:
            day = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("Date must be ISO YYYY-MM-DD") from error
        if day.isoformat() != value or (self._date and day < self._date):
            raise ValueError("Invalid or backdated action")
        if self._date and day.year != self._date.year:
            raise ValueError("Multiple tax years are unsupported")
        return day

    def fill(
        self, side: str, symbol: str, qty: float, price: float, day: str, source_pin: str
    ) -> Any:
        """Stage a same-year synthetic trade and retain its realized lot identity."""
        parsed = self._check(day, source_pin)
        if isinstance(qty, bool) or isinstance(price, bool):
            raise ValueError("Quantity and price must be numeric, not boolean")
        if (
            side not in ("buy", "sell")
            or not isinstance(symbol, str)
            or not re.fullmatch(r"[A-Z0-9-]+", symbol)
        ):
            raise ValueError("Unsupported side or noncanonical symbol")
        book = deepcopy(self._book)
        result = getattr(book, side)(symbol, qty, price, pd.Timestamp(parsed))
        _check_share_totals(book)
        _check_tax_totals(book)
        if (
            not math.isfinite(book.cash)
            or any(
                not math.isfinite(value)
                for lot in book._lots
                for value in (lot.qty, lot.per_share, lot.qty * lot.per_share)
            )
            or any(
                not math.isfinite(value)
                for sale in book._sales
                for value in (
                    sale.realization.qty,
                    sale.realization.proceeds,
                    sale.realization.basis,
                    sale.realization.gain,
                    sale.disallowed,
                    sale.matched_qty,
                    sale.remaining,
                )
            )
        ):
            raise ValueError("Fill would produce nonfinite account state")
        self._book, self._date = book, parsed
        return result

    def interest(self, amount: float, day: str, source_pin: str) -> None:
        """Credit synthetic interest on its taxable and available date."""
        parsed = self._check(day, source_pin)
        if isinstance(amount, bool):
            raise ValueError("Interest must not be boolean")
        book = deepcopy(self._book)
        book.interest(amount, pd.Timestamp(parsed))
        _check_tax_totals(book)
        total = sum(
            value
            for when, kind, value in book._income
            if kind == "interest" and when.year == parsed.year
        )
        if not math.isfinite(book.cash) or not math.isfinite(total):
            raise ValueError("Interest would produce nonfinite account state")
        self._book, self._date = book, parsed

    def close_and_fund(
        self, year: int, payment_date: str, source_pin: str, sales: list[dict[str, Any]]
    ) -> dict[str, float]:
        """Close a modeled year, stage costed gain-only sales and pay its tax."""
        if type(year) is not int or not 1 <= year <= 9998:
            raise ValueError("Invalid close year")
        self._check(f"{year:04d}-12-31", source_pin)
        try:
            payment = date.fromisoformat(payment_date)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid payment date") from error
        if payment.isoformat() != payment_date or payment.year != year + 1:
            raise ValueError("Payment must be in the following year")
        if not isinstance(sales, list):
            raise ValueError("Funding sales must be a list")
        book = deepcopy(self._book)
        close = pd.Timestamp(date(year, 12, 31))
        for sale in book._sales:
            if (
                sale.realization.gain < 0
                and sale.remaining > REL_TOL * sale.realization.qty
                and close - sale.realization.date <= WASH_WINDOW
            ):
                raise ValueError("Unresolved wash window")
        tax = book.year_end(year, close)
        if book.cf_st or book.cf_lt:
            raise ValueError("Loss carry is unsupported")
        previous = date(year + 1, 1, 1)
        for sale in sales:
            previous = _fund_sale(book, sale, previous, payment)
        book.pay_tax(tax, pd.Timestamp(payment))
        self._book, self._date = book, payment
        return {"tax": tax, "cash": book.cash}

    def close_year(self, year: int, day: str, source_pin: str) -> dict[str, float]:
        """Assess and pay the final year once all positions and wash windows close."""
        parsed = self._check(day, source_pin)
        if type(year) is not int or parsed != date(parsed.year, 12, 31) or parsed.year != year:
            raise ValueError("Close must be on December 31 of the modeled year")
        book = deepcopy(self._book)
        if book._lots:
            raise ValueError("Liquidate every lot before final close")
        for sale in book._sales:
            if (
                sale.realization.gain < 0
                and sale.remaining > REL_TOL * sale.realization.qty
                and pd.Timestamp(parsed) - sale.realization.date <= WASH_WINDOW
            ):
                raise ValueError("Unresolved wash window")
        tax = book.year_end(year, pd.Timestamp(parsed))
        if book.cf_st or book.cf_lt:
            raise ValueError("Loss carry is unsupported")
        book.pay_tax(tax, pd.Timestamp(parsed))
        self._book, self._date, self._closed = book, parsed, True
        return {"tax": tax, "cash": book.cash}

    def snapshot(self) -> dict[str, Any]:
        """Return limited balances and event identity for rollback checks."""
        return {"cash": self._book.cash, "events": tuple(event.hash for event in self._book.events)}

    def audit_events(self) -> tuple[LedgerEvent, ...]:
        """Return immutable dated ledger events for reconciliation."""
        return self._book.events
