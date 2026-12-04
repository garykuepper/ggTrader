"""Own a limited synthetic research account with pinned fill inputs."""

import re
from copy import deepcopy
from datetime import date
from typing import Any

import pandas as pd

from ggTrader.lab.research_tax_lots_v1 import REL_TOL, WASH_WINDOW, TaxLotBook, TaxParams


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
        self._book, self._date = book, parsed
        return result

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
