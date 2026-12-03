"""Provide an isolated, atomic terminal liquidation for synthetic research."""

from copy import deepcopy
from typing import Mapping

import pandas as pd
from tax_lots import TaxLotBook


def terminal_liquidate(book: TaxLotBook, prices: Mapping[str, float], date: pd.Timestamp) -> float:
    """Commit all terminal fills and tax payments only after they succeed."""
    # Retained realizations are immutable and loss_status uses their identity.
    memo = {id(sale.realization): sale.realization for sale in book._sales}
    candidate = deepcopy(book, memo)
    result = candidate.terminal_liquidate(prices, date)
    if any(lot.qty > 0 for lot in candidate._lots):
        raise ValueError("terminal liquidation left residual holdings")
    book.__dict__.update(candidate.__dict__)
    return result
