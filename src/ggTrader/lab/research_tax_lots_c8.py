"""Extend the frozen tax-lot book with the optional C8 paired wash sensitivity."""

from dataclasses import replace

import pandas as pd

from ggTrader.lab.research_tax_lots_v1 import (
    WASH_WINDOW,
    Realization,
    TaxLotBook,
    _date,
    _exhausted,
)

_PAIRED = {"SPY": "SSO", "SSO": "SPY"}


class PairedWashTaxLotBook(TaxLotBook):
    """Give ordinary same-symbol matches priority, then match the paired ETF."""

    def buy(self, symbol: str, qty: float, price: float, date: pd.Timestamp) -> str:
        """Apply unmatched forward losses from the paired ETF to the new lot."""
        lot_id = super().buy(symbol, qty, price, date)
        paired = _PAIRED.get(symbol)
        if paired is None:
            return lot_id
        date = _date(date)
        for sale in self._sales:
            if (
                sale.symbol == paired
                and sale.realization.gain < 0.0
                and pd.Timedelta(0) <= date - sale.realization.date <= WASH_WINDOW
            ):
                for lot in list(self._lots):
                    if lot.lot_id == lot_id and not lot.replacement_used:
                        self._match(sale, lot, date)
        self._refresh_assessments(date)
        return lot_id

    def sell(self, symbol: str, qty: float, price: float, date: pd.Timestamp) -> list[Realization]:
        """Match remaining loss shares against unsold lots of the paired ETF."""
        sales = super().sell(symbol, qty, price, date)
        paired = _PAIRED.get(symbol)
        if paired is None:
            return sales
        date = _date(date)
        for index, sale in enumerate(self._sales[-len(sales) :]):
            if sale.realization.gain >= 0.0:
                continue
            replacements = sorted(
                (
                    lot
                    for lot in self._lots
                    if lot.symbol == paired
                    and not lot.replacement_used
                    and pd.Timedelta(0) <= date - lot.purchased <= WASH_WINDOW
                ),
                key=lambda lot: (lot.purchased, lot.lot_id),
            )
            for lot in replacements:
                self._match(sale, lot, date)
            exhausted = _exhausted(sale.remaining, sale.realization.qty * sale.split_factor)
            sale.realization = replace(
                sale.realization,
                disallowed=sale.disallowed,
                status="final" if exhausted else "provisional",
            )
            sales[index] = sale.realization
        self._refresh_assessments(date)
        return sales
