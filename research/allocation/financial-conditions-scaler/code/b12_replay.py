"""Replay the registered SPY allocations with the shared taxable lot book."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ggTrader.lab.research_tax_lots_v1 import TaxLotBook, TaxParams

SYMBOL = "SPY"
OPENING_CASH = 100_000.0
FEE = 0.0005
SLIPPAGE = 0.0005
SHORT_TERM = 0.37
LONG_TERM = 0.20
MIN_CASH = 1e-8


class ReplayHalted(ValueError):
    """Identify a measured portfolio check that failed during the score."""


@dataclass(frozen=True)
class Distribution:
    """Record an ex-date entitlement and a later cash payment."""

    ex_date: pd.Timestamp
    pay_date: pd.Timestamp
    per_share: float


@dataclass(frozen=True)
class Trade:
    """Record one fill and its cost relative to the regular-session price."""

    session: str
    reason: str
    side: str
    shares: float
    reference_price: float
    effective_price: float

    @property
    def dollars_traded(self) -> float:
        """Return the as-traded notional before execution costs."""
        return self.shares * self.reference_price

    @property
    def cost(self) -> float:
        """Return the combined slippage and fee."""
        return self.shares * abs(self.effective_price - self.reference_price)


class Portfolio:
    """Track spendable funds, ex-date receivables and portfolio-level fills."""

    def __init__(self, *, taxable: bool) -> None:
        """Open an account with the registered comparison settings."""
        rates = TaxParams(SHORT_TERM, LONG_TERM) if taxable else TaxParams(0.0, 0.0)
        self.book = TaxLotBook(rates, cash=OPENING_CASH)
        self.buy_factor = (1 + SLIPPAGE) * (1 + FEE) if taxable else 1.0
        self.sell_factor = (1 - SLIPPAGE) * (1 - FEE) if taxable else 1.0
        self.shares = 0.0
        self.payments: dict[pd.Timestamp, float] = {}
        self.trades: list[Trade] = []
        self.target: float | None = None
        self.reinvest = 0.0

    @property
    def receivables(self) -> float:
        """Return recognized dividends whose cash has yet to arrive."""
        return math.fsum(self.payments.values())

    def apply_entitlement(self, event: Distribution) -> None:
        """Accrue on holdings before ex-date trades and withhold cash until pay date."""
        cash_before = self.book.cash
        amount = self.book.dividend(SYMBOL, event.per_share, event.ex_date, qualified=True)
        self.book.cash = cash_before
        self.payments[event.pay_date] = self.payments.get(event.pay_date, 0.0) + amount

    def receive_due_cash(self, day: pd.Timestamp) -> None:
        """Credit today's payments after its open and earmark them for reinvestment."""
        self.reinvest = self.payments.pop(day, 0.0)
        self.book.cash += self.reinvest

    def buy(self, shares: float, price: float, day: pd.Timestamp, reason: str) -> None:
        """Buy at the adverse fill price plus its fee."""
        effective = price * self.buy_factor
        shares = min(shares, self.book.cash / effective)
        if shares * effective <= MIN_CASH:
            return
        self.book.buy(SYMBOL, shares, effective, day)
        self.shares += shares
        self.trades.append(Trade(day.date().isoformat(), reason, "buy", shares, price, effective))

    def sell(self, shares: float, price: float, day: pd.Timestamp, reason: str) -> None:
        """Sell at the adverse fill price net of its fee."""
        effective = price * self.sell_factor
        shares = min(shares, self.shares)
        if shares <= 0.0:
            return
        sold = self.book.sell(SYMBOL, shares, effective, day)
        shares = math.fsum(lot.qty for lot in sold)
        self.shares -= shares
        self.trades.append(Trade(day.date().isoformat(), reason, "sell", shares, price, effective))

    def fund_prior_year(self, year: int, price: float, day: pd.Timestamp) -> None:
        """Assess the prior year and sell only what is needed to cover its balance."""
        self.book.year_end(year, day)
        due = self.book.unpaid_tax
        gap = due - self.book.cash
        if gap > 0.0:
            self.sell(gap / (price * self.sell_factor), price, day, "tax_funding")
        if self.book.cash + MIN_CASH < due:
            raise ReplayHalted(f"{day.date()}: insufficient cash and SPY to settle annual tax")
        if due > 0.0:
            self.book.pay_tax(min(due, self.book.cash), day)

    def execute_open(self, target: float | None, price: float, day: pd.Timestamp) -> None:
        """Fill a new target or reinvest paid dividends without incidental rebalancing."""
        if target is None or target == self.target:
            if self.reinvest > 0:
                self.buy(self.reinvest / (price * self.buy_factor), price, day, "reinvestment")
            return

        equity = self.shares * price + self.book.cash + self.receivables
        gap = target * equity - self.shares * price
        if gap > MIN_CASH:
            cost_per_share = price * (1 + target * (self.buy_factor - 1))
            self.buy(gap / cost_per_share, price, day, "target")
        elif gap < -MIN_CASH:
            proceeds_per_share = price * (1 - target * (1 - self.sell_factor))
            self.sell(-gap / proceeds_per_share, price, day, "target")
        self.target = target

    def mark(self, price: float, day: pd.Timestamp) -> float:
        """Mark estimated liquidation proceeds and still-owned dividend receivables."""
        effective = price * self.sell_factor
        return self.book.liquidation_value({SYMBOL: effective}, day) + self.receivables

    def terminate(self, price: float, day: pd.Timestamp) -> float:
        """Liquidate the entire book and validate the final after-tax mark."""
        if self.payments:
            raise ReplayHalted(f"{day.date()}: outstanding dividend receipts at liquidation")
        effective = price * self.sell_factor
        estimated = self.mark(price, day)
        if self.shares > 0:
            self.trades.append(
                Trade(day.date().isoformat(), "terminal", "sell", self.shares, price, effective)
            )
        settled = self.book.terminal_liquidate({SYMBOL: effective}, day)
        if not math.isclose(estimated, settled, rel_tol=1e-10, abs_tol=MIN_CASH):
            raise ReplayHalted(
                f"{day.date()}: terminal mark {estimated:.8f} differs from settlement {settled:.8f}"
            )
        if self.book.unpaid_tax or not self.book.verify_chain():
            raise ReplayHalted(f"{day.date()}: terminal account failed to reconcile")
        self.shares = 0.0
        return settled


def replay(
    bars: pd.DataFrame,
    targets: Mapping[pd.Timestamp, float],
    distributions: Sequence[Distribution],
    *,
    taxable: bool,
) -> dict[str, Any]:
    """Run one portfolio using the supplied point-in-time targets on regular sessions."""
    portfolio = Portfolio(taxable=taxable)
    events = {event.ex_date: event for event in distributions}
    marks = []
    prior_year = bars.index[0].year
    for day, opening, close in bars[["open", "close"]].itertuples(name=None):
        event = events.get(day)
        if event is not None:
            portfolio.apply_entitlement(event)
        if day.year != prior_year:
            portfolio.fund_prior_year(prior_year, opening, day)
            prior_year = day.year
        portfolio.execute_open(targets.get(day), opening, day)
        portfolio.receive_due_cash(day)
        marks.append(portfolio.mark(close, day))
    marks[-1] = portfolio.terminate(close, day)

    return _summarize(portfolio, pd.Series(marks, index=bars.index))


def _summarize(portfolio: Portfolio, curve: pd.Series) -> dict[str, Any]:
    """Check terminal cash and measure returns relative to the opening cash."""
    from ggTrader.engine import stats  # noqa: PLC0415

    if not (np.isfinite(curve) & curve.gt(0)).all():
        raise ReplayHalted("Unusable portfolio equity mark")
    returns = curve.div(curve.shift(1, fill_value=OPENING_CASH)).sub(1)
    transactions = portfolio.trades
    events = portfolio.book.events
    taxes_paid = math.fsum(
        event.payload["amount"] for event in events if event.kind == "tax_payment"
    )
    payouts = math.fsum(
        event.payload["amount"] for event in events if event.kind == "qualified_dividend"
    )
    trade_cash = math.fsum(
        trade.shares * trade.effective_price * (-1 if trade.side == "buy" else 1)
        for trade in transactions
    )
    expected = OPENING_CASH + trade_cash + payouts - taxes_paid
    if not math.isclose(expected, curve.iloc[-1], rel_tol=1e-10, abs_tol=MIN_CASH):
        raise ReplayHalted(
            f"terminal cash {curve.iloc[-1]:.8f} differs from cash flows {expected:.8f}"
        )
    sharpe = float(stats.sharpe(returns))
    peak = curve.cummax().clip(lower=OPENING_CASH)
    return {
        "terminal_value": float(curve.iloc[-1]),
        "cagr": float(stats.cagr(returns)),
        "max_drawdown": float(curve.div(peak).sub(1).min()),
        "sharpe": sharpe if math.isfinite(sharpe) else None,
        "trades": len(transactions),
        "dollars_traded": math.fsum(trade.dollars_traded for trade in transactions),
        "trading_costs": math.fsum(trade.cost for trade in transactions),
        "taxes_paid": taxes_paid,
        "cash_distributions": payouts,
        "tax_funding_sales": sum(trade.reason == "tax_funding" for trade in transactions),
        "wash_adjustments": sum(event.kind == "wash_adjustment" for event in events),
        "ledger_sha256": events[-1].hash,
        "fills": [asdict(trade) for trade in transactions],
    }
