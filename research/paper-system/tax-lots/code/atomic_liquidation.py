"""Provide an isolated, atomic terminal liquidation for synthetic research."""

from copy import deepcopy
from typing import Mapping

import pandas as pd
from tax_lots import TaxLotBook


def terminal_liquidate(book: TaxLotBook, prices: Mapping[str, float], date: pd.Timestamp) -> float:
    """Commit all terminal fills and tax payments only after they succeed."""
    candidate = deepcopy(book)
    result = candidate.terminal_liquidate(prices, date)
    book.__dict__.update(candidate.__dict__)
    return result
