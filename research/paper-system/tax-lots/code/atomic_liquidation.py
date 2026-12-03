"""Provide an isolated, atomic terminal liquidation for synthetic research."""

from copy import deepcopy
from dataclasses import asdict
from types import MethodType
from typing import Mapping

import pandas as pd
from tax_lots import Realization, TaxLotBook, _Sale, _term


def terminal_liquidate(book: TaxLotBook, prices: Mapping[str, float], date: pd.Timestamp) -> float:
    """Commit all terminal fills and tax payments only after they succeed."""
    # Retained realizations are immutable and loss_status uses their identity.
    memo = {id(sale.realization): sale.realization for sale in book._sales}
    candidate = deepcopy(book, memo)
    candidate.sell = MethodType(_sell_full, candidate)
    result = candidate.terminal_liquidate(prices, date)
    del candidate.sell
    if any(lot.qty > 0 for lot in candidate._lots):
        raise ValueError("terminal liquidation left residual holdings")
    book.__dict__.update(candidate.__dict__)
    return result


def _sell_full(
    self: TaxLotBook, symbol: str, qty: float, price: float, date: pd.Timestamp
) -> list[Realization]:
    """Select complete lots before applying the pinned book's sale accounting."""
    qty, price, date = self._fill_inputs(qty, price, date)
    lots = [lot for lot in self._lots if lot.symbol == symbol]
    if not lots or qty != sum(lot.qty for lot in lots):
        raise ValueError("terminal sale must include all holdings")
    lots.sort(key=lambda lot: (-lot.per_share, lot.acquired, lot.lot_id))
    selected = [(lot, lot.qty) for lot in lots]
    realized = []
    # Every same-symbol lot is sold, so none can be a replacement lot.
    for lot, used in selected:
        basis = used * lot.per_share
        proceeds = used * price
        gain = proceeds - basis
        realization = Realization(
            lot.lot_id,
            symbol,
            used,
            proceeds,
            basis,
            gain,
            _term(lot.acquired, date),
            "provisional" if gain < 0.0 else "final",
            0.0,
            date,
        )
        seq = self._append("sell", date, asdict(realization))
        sale = _Sale(realization, symbol, date - lot.acquired, seq)
        self._sales.append(sale)
        lot.qty -= used
        self.cash += proceeds
        realized.append(realization)
    self._lots = [lot for lot in self._lots if lot.qty > 0.0]
    self._refresh_assessments(date)
    return realized
