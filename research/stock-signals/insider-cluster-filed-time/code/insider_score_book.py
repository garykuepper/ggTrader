"""Replay the registered insider rule through separate taxable cash books."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import floor, isfinite
from typing import Any

import pandas as pd
from insider_cluster_filed_time import HOLD_SESSIONS, POSITION_CAP

from ggTrader.engine import stats
from ggTrader.lab.research_tax_lots_v1 import TaxLotBook, TaxParams

BENCHMARK = "SPY"
FEE = 0.0005
SLIPPAGE = 0.0005
TARGET_WEIGHT = 0.10
DEAD_STOCK_LOSS = 1.0
START_CASH = 100_000.0  # Illustrative scale for fractional shares, not an account record.
ST_RATE = 0.37
LT_RATE = 0.20
CAGR_HURDLE = 0.005
CASH_TOLERANCE = 1e-8


@dataclass(frozen=True, order=True)
class Entry:
    """One public, index-eligible cluster sorted in the registered admission order."""

    day: pd.Timestamp
    accepted: pd.Timestamp
    issuer: int
    accession: str
    owner: int
    traded: str
    symbol: str
    opening: pd.Timestamp


@dataclass(frozen=True)
class Distribution:
    """Verified cash distribution in the price tape's split-adjusted share units."""

    symbol: str
    ex_day: pd.Timestamp
    pay_day: pd.Timestamp
    per_share: float
    qualified: bool


@dataclass(frozen=True)
class SpinOff:
    """Taxable share distribution with cash in lieu of an undelivered fraction."""

    parent: str
    child: str
    ex_day: pd.Timestamp
    ratio: float
    value_per_child: float
    cash_per_child: float
    cash_pay_day: pd.Timestamp


@dataclass(frozen=True)
class FractionalCash:
    """Cash settlement of the undelivered share right."""

    symbol: str
    pay_day: pd.Timestamp
    quantity: float
    price: float


@dataclass(frozen=True)
class Market:
    """Verified prices excluding distributions, benchmark sessions and ended tickers."""

    opens: pd.DataFrame
    closes: pd.DataFrame
    ended: dict[str, pd.Timestamp]
    distributions: tuple[Distribution, ...] = ()
    spin_offs: tuple[SpinOff, ...] = ()


@dataclass(frozen=True)
class Position:
    """A fractional share holding with a fixed exit session."""

    entry: Entry
    quantity: float
    exit_day: pd.Timestamp
    ended: bool


class StudyBook(TaxLotBook):
    """Expose the existing tax calculation and post cash for ex-date entitlements."""

    def reserve(self) -> float:
        """Estimate unpaid tax on realized activity, including an open tax year."""
        return max(0.0, sum(result.total for result in self._taxes().values()) - self._paid)

    def quantity(self, symbol: str) -> float:
        """Get exact lot quantities, including splits made by wash matching."""
        return sum(lot.qty for lot in self._lots if lot.symbol == symbol)

    def receive(self, action: Distribution, amount: float, day: pd.Timestamp) -> None:
        """Post a previously measured entitlement on its cash payment date."""
        kind = "qualified_dividend" if action.qualified else "unqualified_dividend"
        self._income.append((day, kind, amount))
        self.cash += amount
        self._append(
            kind, day, {"symbol": action.symbol, "amount": amount, "ex_day": action.ex_day}
        )
        self._refresh_assessments(day)

    def receive_in_kind(self, symbol: str, qty: float, value: float, day: pd.Timestamp) -> None:
        """Open a lot with reporting-value basis and recognize income without adding cash."""
        qty, value, day = self._fill_inputs(qty, value, day)
        amount = qty * value
        if not symbol or not isfinite(amount):
            raise ValueError("In-kind income requires a symbol and a finite reporting amount")
        cash = self.cash
        self.cash += amount
        self.buy(symbol, qty, value, day)
        self.cash = cash
        self._income.append((day, "qualified_dividend", amount))
        self._append(
            "qualified_dividend", day, {"symbol": symbol, "amount": amount, "in_kind": True}
        )
        self._refresh_assessments(day)


def _fill_price(price: float, *, buy: bool) -> float:
    """Fold fee and adverse execution slippage into the taxable lot's effective price."""
    if buy:
        return price * (1 + SLIPPAGE) * (1 + FEE)
    return price * (1 - SLIPPAGE) * (1 - FEE)


def _quote(frame: pd.DataFrame, day: pd.Timestamp, symbol: str) -> float | None:
    """Read a positive execution or valuation price on the exact session."""
    if symbol in frame and day in frame.index:
        price = float(frame.at[day, symbol])
        if isfinite(price) and price > 0:
            return price
    return None


def _fund(
    book: StudyBook,
    day: pd.Timestamp,
    spy: float,
    purchase: tuple[str, float, float] | None,
) -> tuple[StudyBook, float] | None:
    """Stage a purchase or reserve funding, selling the smallest sufficient SPY slice."""
    sell_price = _fill_price(spy, buy=False)
    held = book.quantity(BENCHMARK)

    def trial(sale: float) -> StudyBook | None:
        staged = deepcopy(book)
        if sale > 0:
            staged.sell(BENCHMARK, sale, sell_price, day)
        if purchase is not None:
            symbol, qty, price = purchase
            if staged.cash < qty * price:
                return None
            staged.buy(symbol, qty, price, day)
        return staged if staged.cash + CASH_TOLERANCE >= staged.reserve() else None

    staged = trial(0.0)
    if staged is not None:
        return staged, 0.0
    staged = trial(held)
    if staged is None:
        return None
    low, high = 0.0, held
    while (high - low) * sell_price > CASH_TOLERANCE:
        mid = (low + high) / 2
        candidate = trial(mid)
        if candidate is None:
            low = mid
        else:
            staged, high = candidate, mid
    return staged, high


class Account:
    """Simulate one arm; entry decisions are made once using the costed taxable book."""

    def __init__(self, market: Market, *, strategy: bool) -> None:
        """Initialize an independent taxable account and its measured series."""
        self.market = market
        self.strategy = strategy
        self.book = StudyBook(TaxParams(ST_RATE, LT_RATE), cash=START_CASH)
        self.positions: dict[int, Position] = {}
        self.children: dict[int, list[str]] = defaultdict(list)
        self.receivables: list[tuple[Distribution | FractionalCash, float]] = []
        self.fills: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.days: list[dict[str, Any]] = []
        self.cost = 0.0
        self.paid_tax = 0.0

    def _record(
        self, day: pd.Timestamp, symbol: str, qty: float, quote: float, reason: str, *, buy: bool
    ) -> None:
        """Record each economic fill independently of how many lots were sold."""
        unit_cost = abs(_fill_price(quote, buy=buy) - quote)
        cost = qty * unit_cost
        self.cost += cost
        self.fills.append(
            {
                "day": day,
                "symbol": symbol,
                "side": "buy" if buy else "sell",
                "quantity": qty,
                "quote": quote,
                "cost": cost,
                "reason": reason,
            }
        )

    def _buy_spy(self, day: pd.Timestamp, quote: float) -> None:
        """Place investable cash in SPY, preserving the current tax reserve."""
        budget = self.book.cash - self.book.reserve()
        if budget <= CASH_TOLERANCE:
            return
        price = _fill_price(quote, buy=True)
        quantity = budget / price
        staged = deepcopy(self.book)
        staged.buy(BENCHMARK, quantity, price, day)
        # A purchase can defer a loss and increase the reserve.
        if staged.cash + CASH_TOLERANCE < staged.reserve():
            low, high = 0.0, quantity
            staged = self.book
            while (high - low) * price > CASH_TOLERANCE:
                mid = (low + high) / 2
                trial = deepcopy(self.book)
                trial.buy(BENCHMARK, mid, price, day)
                if trial.cash + CASH_TOLERANCE < trial.reserve():
                    high = mid
                else:
                    low, staged = mid, trial
            quantity = low
        if quantity > 0:
            self.book = staged
            self._record(day, BENCHMARK, quantity, quote, "idle_cash", buy=True)

    def _spin_off(self, action: SpinOff) -> None:
        """Deliver whole shares and register the undelivered right for later settlement."""
        for issuer, position in self.positions.items():
            if position.entry.symbol != action.parent:
                continue
            entitlement = self.book.quantity(action.parent) * action.ratio
            whole = floor(entitlement)
            if whole:
                if self.book.quantity(action.child):
                    raise ValueError(f"Ambiguous concurrent spin-off holding for {action.child}")
                self.book.receive_in_kind(
                    action.child, whole, action.value_per_child, action.ex_day
                )
                self.children[issuer].append(action.child)
            fraction = entitlement - whole
            if fraction:
                # The pooled cash right cannot replace or be replaced by delivered shares.
                symbol = f"{action.parent}/{action.child} cash in lieu {action.ex_day.date()}"
                self.book.receive_in_kind(symbol, fraction, action.value_per_child, action.ex_day)
                receivable = FractionalCash(
                    symbol, action.cash_pay_day, fraction, action.cash_per_child
                )
                self.receivables.append((receivable, fraction * action.cash_per_child))

    def _distributions(self, day: pd.Timestamp, actions: Iterable[Distribution]) -> None:
        """Capture pre-open entitlements and make payable cash available once."""
        for action in actions:
            quantity = self.book.quantity(action.symbol)
            if quantity:
                self.receivables.append((action, quantity * action.per_share))
        remaining = []
        for action, amount in sorted(self.receivables, key=lambda item: item[0].pay_day):
            if action.pay_day <= day:
                if isinstance(action, FractionalCash):
                    self.book.sell(action.symbol, action.quantity, action.price, action.pay_day)
                else:
                    self.book.receive(action, amount, action.pay_day)
            else:
                remaining.append((action, amount))
        self.receivables = remaining

    def _marks(self, day: pd.Timestamp, *, opening: bool) -> tuple[float, float]:
        """Mark the live positions and SPY, requiring a price wherever one is used."""
        frame = self.market.opens if opening else self.market.closes
        spy = self.book.quantity(BENCHMARK) * float(frame.at[day, BENCHMARK])
        stocks = 0.0
        for issuer, position in self.positions.items():
            for symbol in (position.entry.symbol, *self.children.get(issuer, ())):
                quote = _quote(frame, day, symbol)
                if quote is None:
                    raise ValueError(
                        f"Missing {'open' if opening else 'close'} mark for {symbol} {day}"
                    )
                quantity = (
                    position.quantity
                    if symbol == position.entry.symbol
                    else self.book.quantity(symbol)
                )
                stocks += quantity * quote
        return stocks, spy

    def _enter(self, event: Entry, planned: pd.Timestamp | None, target: float, spy: float) -> str:
        """Admit at the scheduled open only, preserving the close-day slot."""
        day, symbol = event.day, event.symbol
        if planned is None:
            return "hold_beyond_window"
        quote = _quote(self.market.opens, day, symbol)
        if quote is None:
            return "missing_entry_open"
        if event.issuer in self.positions:
            return "issuer_already_held"
        if len(self.positions) >= POSITION_CAP:
            return "position_cap"
        if self.book.quantity(symbol):
            raise ValueError(f"Ambiguous concurrent issuer identity for {symbol} on {day}")
        ended_day = self.market.ended.get(symbol)
        if ended_day is not None and day > ended_day:
            return "series_ended"
        exit_day = min(planned, ended_day) if ended_day is not None else planned
        qty = target / quote
        funding = _fund(self.book, day, spy, (symbol, qty, _fill_price(quote, buy=True)))
        if funding is None:
            return "insufficient_funding"
        if _quote(self.market.closes, exit_day, symbol) is None:
            raise ValueError(f"Missing required exit close for {symbol} on {exit_day}")
        self.book, spy_qty = funding
        if spy_qty:
            self._record(day, BENCHMARK, spy_qty, spy, "fund_entry", buy=False)
        self.positions[event.issuer] = Position(event, qty, exit_day, ended_day == exit_day)
        self._record(day, symbol, qty, quote, "insider_entry", buy=True)
        return "entered"

    def _exit(self, day: pd.Timestamp) -> None:
        """Close scheduled positions, using the registered zero recovery on ended series."""
        for issuer, position in list(self.positions.items()):
            if position.exit_day == day:
                symbol = position.entry.symbol
                close = float(self.market.closes.at[day, symbol])
                quote = close * (1 - DEAD_STOCK_LOSS) if position.ended else close
                reason = "ended_series" if position.ended else "scheduled_exit"
                sales = [(symbol, quote, reason)]
                for child in self.children.get(issuer, ()):
                    child_quote = _quote(self.market.closes, day, child)
                    if child_quote is None:
                        raise ValueError(
                            f"Missing required spin-off exit close for {child} on {day}"
                        )
                    sales.append((child, child_quote, "spin_off_exit"))
                for ticker, price, exit_reason in sales:
                    qty = self.book.quantity(ticker)
                    self.book.sell(ticker, qty, _fill_price(price, buy=False), day)
                    self._record(day, ticker, qty, price, exit_reason, buy=False)
                self.children.pop(issuer, None)
                del self.positions[issuer]

    def _close_year(self, day: pd.Timestamp, spy: float, *, final: bool) -> None:
        """Assess realized tax and pay from the account after any required SPY sale."""
        self.book.year_end(day.year, day)
        if self.strategy and not final and self.book.cash < self.book.reserve():
            funding = _fund(self.book, day, spy, None)
            if funding is not None:
                self.book, qty = funding
                if qty:
                    self._record(day, BENCHMARK, qty, spy, "fund_tax", buy=False)
        tax = self.book.unpaid_tax
        if tax > self.book.cash + CASH_TOLERANCE:
            raise ValueError(f"Unfunded assessed tax on {day}: {tax - self.book.cash:.6f}")
        amount = min(tax, self.book.cash)
        if amount:
            self.book.pay_tax(amount, day)
            self.paid_tax += amount

    def _settle_terminal_receivables(self) -> None:
        """Value pre-close entitlements at settlement without any post-window prices."""
        pay_dates = sorted({action.pay_day for action, _ in self.receivables})
        for day in pay_dates:
            self._distributions(day, ())
            self._close_year(day, 0.0, final=True)

    def _exposure(self, day: pd.Timestamp) -> tuple[float, float, int, float]:
        """Measure close exposure before the terminal account liquidation."""
        stocks, spy = self._marks(day, opening=False)
        capital = stocks + spy + self.book.cash + sum(amount for _, amount in self.receivables)
        return stocks, spy, len(self.positions), capital

    def _record_day(self, day: pd.Timestamp, exposure: tuple[float, float, int, float]) -> None:
        """Record daily equity and same-fill add-backs without a second score."""
        stocks, spy = self._marks(day, opening=False)
        receivable = sum(amount for _, amount in self.receivables)
        gross = stocks + spy + self.book.cash + receivable
        tax = self.book.reserve()
        exp_stocks, exp_spy, exp_positions, exp_capital = exposure
        self.days.append(
            {
                "date": day,
                "after_costs_and_taxes": gross - tax,
                "before_taxes": gross + self.paid_tax,
                "before_costs_and_taxes": gross + self.paid_tax + self.cost,
                "positions": exp_positions,
                "insider_value": exp_stocks,
                "spy_value": exp_spy,
                "exposure_capital": exp_capital,
                "cash_receivable": receivable,
                "tax_reserve": tax,
            }
        )

    def run(self, entries: Iterable[Entry]) -> dict[str, Any]:
        """Replay exact open decisions and close sales across the benchmark calendar."""
        sessions = self.market.opens.index
        by_day = defaultdict(list)
        for event in sorted(entries):
            by_day[event.day].append(event)
        actions = defaultdict(list)
        for action in self.market.distributions:
            actions[action.ex_day].append(action)
        spin_offs = defaultdict(list)
        for action in self.market.spin_offs:
            spin_offs[action.ex_day].append(action)
        for idx, day in enumerate(sessions):
            spy_open = float(self.market.opens.at[day, BENCHMARK])
            spy_close = float(self.market.closes.at[day, BENCHMARK])
            final = idx == len(sessions) - 1
            self._distributions(day, actions[day])
            for action in spin_offs[day]:
                self._spin_off(action)
            if spin_offs[day]:
                self._distributions(day, ())
            if (
                self.strategy
                and spin_offs[day]
                and self.book.cash + CASH_TOLERANCE < self.book.reserve()
            ):
                funding = _fund(self.book, day, spy_open, None)
                if funding is None:
                    raise ValueError(f"Unfunded spin-off tax reserve on {day}")
                self.book, qty = funding
                if qty:
                    self._record(day, BENCHMARK, qty, spy_open, "fund_tax", buy=False)
            if by_day[day]:
                stocks, spy = self._marks(day, opening=True)
                receivable = sum(amount for _, amount in self.receivables)
                target = TARGET_WEIGHT * (stocks + spy + self.book.cash + receivable)
                exit_idx = idx + HOLD_SESSIONS - 1
                planned = sessions[exit_idx] if exit_idx < len(sessions) else None
                for event in by_day[day]:
                    status = self._enter(event, planned, target, spy_open)
                    self.decisions.append({**asdict(event), "status": status})
            if idx == 0:
                self._buy_spy(day, spy_open)
            exposure = self._exposure(day)
            self._exit(day)
            if final:
                qty = self.book.quantity(BENCHMARK)
                if qty:
                    self.book.sell(BENCHMARK, qty, _fill_price(spy_close, buy=False), day)
                    self._record(day, BENCHMARK, qty, spy_close, "terminal_sale", buy=False)
            if final or day.year != sessions[idx + 1].year:
                self._close_year(day, spy_close, final=final)
            if final:
                self._settle_terminal_receivables()
            if self.strategy and not final:
                self._buy_spy(day, spy_close)
                exposure = self._exposure(day)
            self._record_day(day, exposure)
        self.decisions.extend(
            {**asdict(event), "status": "entry_after_window"}
            for day, events in by_day.items()
            if day > sessions[-1]
            for event in events
        )
        if not self.book.verify_chain():
            raise ValueError("Tax lot book event chain did not verify")
        return self._result()

    def _result(self) -> dict[str, Any]:
        """Summarize same-date daily values and retain the complete decision and fill record."""
        daily = pd.DataFrame(self.days).set_index("date")
        metrics = {}
        for name in ("after_costs_and_taxes", "before_taxes", "before_costs_and_taxes"):
            values = daily[name]
            returns = values.div(values.shift(fill_value=START_CASH)).sub(1)
            # Include starting cash as a peak before any trading charges were incurred.
            base = pd.Series(0.0, index=[returns.index[0] - pd.Timedelta(days=1)])
            metrics[name] = {
                "cagr": stats.cagr(returns),
                "max_drawdown": stats.max_drawdown(pd.concat([base, returns])),
                "sharpe": stats.sharpe(returns),
                "terminal_value": float(values.iloc[-1]),
            }
        entered = [row for row in self.decisions if row["status"] == "entered"]
        near_open = [
            row
            for row in entered
            if pd.Timedelta(0) < row["opening"] - row["accepted"] <= pd.Timedelta(minutes=30)
        ]
        sizes = daily["insider_value"] + daily["spy_value"]
        position_count = daily["positions"] + daily["spy_value"].gt(0)
        capital = daily["exposure_capital"]
        return {
            "metrics": metrics,
            "trades": dict(Counter(fill["reason"] for fill in self.fills)),
            "fills_total": len(self.fills),
            "decisions_summary": dict(Counter(row["status"] for row in self.decisions)),
            "average_insider_positions": float(daily["positions"].mean()),
            "average_spy_positions": float(daily["spy_value"].gt(0).mean()),
            "average_total_positions": float(position_count.mean()),
            "average_insider_share_of_invested_capital": float(
                (daily["insider_value"] / sizes).mean()
            ),
            "average_spy_share_of_invested_capital": float((daily["spy_value"] / sizes).mean()),
            "average_insider_share_of_account_capital": float(
                (daily["insider_value"] / capital).mean()
            ),
            "average_spy_share_of_account_capital": float((daily["spy_value"] / capital).mean()),
            "cost_total": self.cost,
            "tax_paid": self.paid_tax,
            "near_open_entries": near_open,
            "near_open_entry_share": len(near_open) / len(entered) if entered else None,
            "decisions": self.decisions,
            "fills": self.fills,
            "daily": self.days,
            "tax_ledger_events": [asdict(event) for event in self.book.events],
        }


def score(market: Market, entries: Iterable[Entry]) -> dict[str, Any]:
    """Compare the single costed insider path with a separate buy-and-hold SPY book."""
    insider = Account(market, strategy=True).run(entries)
    spy = Account(market, strategy=False).run(())
    metric = "after_costs_and_taxes"
    gap = insider["metrics"][metric]["cagr"] - spy["metrics"][metric]["cagr"]
    return {
        "insider": insider,
        "spy": spy,
        "after_tax_cagr_gap": gap,
        "required_cagr_gap": CAGR_HURDLE,
        "cagr_hurdle_met": gap >= CAGR_HURDLE,
    }
