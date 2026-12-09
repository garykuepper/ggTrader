"""Calculate C8 wealth attribution, daily risk, and return-ratio covariance."""

from collections.abc import Mapping, Sequence
from datetime import date
from math import fsum, isclose, isfinite
from statistics import mean

import pandas as pd

from ggTrader.engine import stats


def decompose(
    gross_pnl: float,
    after_expense_pnl: float,
    after_financing_pnl: float,
    trading_costs: float,
    taxes_paid: float,
    terminal_pnl: float,
) -> dict[str, float]:
    """Close the fixed-quantity attribution against independent journal cash."""
    expenses = gross_pnl - after_expense_pnl
    financing = after_expense_pnl - after_financing_pnl
    net_pnl = fsum((gross_pnl, -expenses, -financing, -trading_costs, -taxes_paid))
    if not isclose(net_pnl, terminal_pnl, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Wealth decomposition did not reconcile: {net_pnl} vs {terminal_pnl}")
    return {
        "gross_pnl": gross_pnl,
        "fund_expenses": expenses,
        "financing": financing,
        "trading_costs": trading_costs,
        "taxes_paid": taxes_paid,
        "net_pnl": net_pnl,
        "residual": net_pnl - terminal_pnl,
    }


def path_metrics(path: Mapping[date, float]) -> dict[str, float | int | None]:
    """Score an ordered marked wealth path and measure recovery from its worst trough."""
    wealth = pd.Series(path, dtype=float).sort_index()
    if len(wealth) < 2 or not all(isfinite(value) and value > 0 for value in wealth):
        raise ValueError("Path requires at least two positive finite marks")
    peak = wealth.cummax()
    drawdown = wealth / peak - 1
    trough = drawdown.idxmin()
    recovery = wealth.loc[trough:]
    recovered = recovery[recovery >= peak.loc[trough]]
    returns = wealth.pct_change(fill_method=None)
    sharpe = stats.sharpe(returns.dropna())
    return {
        "max_drawdown": stats.max_drawdown(returns.fillna(0.0)),
        "sharpe_252": sharpe if isfinite(sharpe) else None,
        "recovery_days": None if recovered.empty else (recovered.index[0] - trough).days,
    }


def covariance_gap(
    index: Sequence[float], synthetic: Sequence[float], observed: Sequence[float]
) -> dict[str, float | int]:
    """Compare daily timing covariances on a common, nonzero-index-return sample."""
    rows = list(zip(index, synthetic, observed, strict=True))
    if not all(isfinite(value) for row in rows for value in row):
        raise ValueError("Covariance inputs must be finite and date-matched")
    matched = [row for row in rows if row[0] != 0]
    if len(matched) < 2:
        raise ValueError("Covariance requires at least two nonzero index returns")
    avg_index = mean(row[0] for row in matched)

    def covariance(fund_column: int) -> float:
        deviations = [row[fund_column] / row[0] - 2 for row in matched]
        average = mean(deviations)
        return fsum(
            (row[0] - avg_index) * (dev - average)
            for row, dev in zip(matched, deviations, strict=True)
        ) / len(matched)

    simulated, comparison = covariance(1), covariance(2)
    return {
        "synthetic": simulated,
        "observed": comparison,
        "observed_minus_synthetic": comparison - simulated,
        "matched": len(matched),
        "zero_index_days_excluded": len(rows) - len(matched),
    }
