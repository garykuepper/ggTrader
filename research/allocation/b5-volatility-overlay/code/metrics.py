"""Summarize the common B5 scoring window and settled trading totals."""

from collections.abc import Sequence
from decimal import Decimal
from math import isfinite
from statistics import mean

import pandas as pd

from ggTrader.engine import stats


def summarize_arm(
    daily_marks: Sequence[float],
    spy_exposures: Sequence[float],
    *,
    opening_wealth: float,
    comparator_exposure: float | None = None,
    turnover: float = 0.0,
    costs: float = 0.0,
    taxes: float = 0.0,
) -> dict[str, float | int | bool | None]:
    """Score from opening wealth and flag mismatches over five percentage points."""
    if not daily_marks or len(daily_marks) != len(spy_exposures):
        raise ValueError("Marks and SPY exposures must cover the same nonempty window")
    if any(not isfinite(value) or value <= 0 for value in (opening_wealth, *daily_marks)):
        raise ValueError("Metrics require positive finite wealth")
    if any(not isfinite(value) or not 0 <= value <= 1 for value in spy_exposures):
        raise ValueError("SPY exposures must be finite fractions between zero and one")
    wealth = pd.Series((opening_wealth, *daily_marks), dtype=float)
    returns = wealth.pct_change(fill_method=None).fillna(0.0)
    sharpe = float(stats.sharpe(returns.iloc[1:]))
    cagr = float(stats.cagr(returns.iloc[1:]))
    exposure = mean(spy_exposures)
    mismatch = None
    if comparator_exposure is not None:
        if not isfinite(comparator_exposure) or not 0 <= comparator_exposure <= 1:
            raise ValueError("Comparator exposure must be a finite fraction between zero and one")
        mismatch = (Decimal(str(exposure)) - Decimal(str(comparator_exposure))) * 100
    return {
        "sessions": len(daily_marks),
        "annualized_return": cagr if isfinite(cagr) else None,
        "total_return": daily_marks[-1] / opening_wealth - 1,
        "sharpe_252": sharpe if isfinite(sharpe) else None,
        "max_drawdown": float(stats.max_drawdown(returns)),
        "turnover": turnover,
        "costs": costs,
        "taxes": taxes,
        "mean_spy_exposure": exposure,
        "exposure_mismatch_pp": float(mismatch) if mismatch is not None else None,
        "descriptive_only": mismatch is not None and abs(mismatch) > 5,
    }
