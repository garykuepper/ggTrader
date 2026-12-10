"""Run the offline C8 SPY and SSO allocation fixture and write a pinned JSON result."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from math import fsum, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pandas_market_calendars import get_calendar

from ggTrader.engine.config import TRADING_DAYS
from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin
from ggTrader.lab.etf_provider_adapter import (
    VerifiedSessionBundle,
    apply_c8_session_to_caller,
    resolve_c8_session_bundle,
)
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.lab.research_tax_lots_v1 import REL_TOL
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import metrics  # noqa: E402

EVAL_START = "2025-12-29"
EVAL_END = "2026-01-08"
SYMBOLS = ("SPY", "SSO")
CAPITAL = 10_000.0
CASH_BUFFER = 1e-8
EXPENSE = {"SPY": 0.001, "SSO": 0.009}
FINANCING = {"SPY": 0.0, "SSO": 0.04 + 0.0075}
MAIN_CLOSES = (
    (102, 105),
    (101, 91),
    (80, 32),
    (82, 35),
    (86, 49),
    (98, 92),
    (105, 106),
    (112, 118),
)
STRESS_CLOSES = ((103, 106), (93, 75), (80, 32), (83, 39), (99, 91), (110, 115))
STRESS_WINDOWS = {
    "synthetic_2000_02": ("2000-01-01", "2002-12-31", "2000-03-29", "2000-04-05", 0.95),
    "2008": ("2008-01-01", "2008-12-31", "2008-09-26", "2008-10-03", 1.05),
    "2011": ("2011-01-01", "2011-12-31", "2011-07-27", "2011-08-03", 0.68),
    "2015_16": ("2015-01-01", "2016-12-31", "2015-08-27", "2015-09-03", 0.72),
    "2020": ("2020-01-01", "2020-12-31", "2020-03-26", "2020-04-02", 1.30),
    "2022": ("2022-01-01", "2022-12-31", "2022-09-28", "2022-10-05", 0.84),
}
OPENING_LOTS = (
    {"id": "fixture-spy", "symbol": "SPY", "qty": 70.0, "basis": 80.0, "date": "2024-01-02"},
    {"id": "fixture-sso", "symbol": "SSO", "qty": 30.0, "basis": 70.0, "date": "2024-01-02"},
)


@dataclass(frozen=True)
class Arm:
    """Hold one target and its optional month-end SSO band."""

    sso: float
    band: tuple[float, float] | None = None
    existing: bool = False
    transition: bool = False


ARM_SETTINGS = {
    "spy": (0.0,),
    "70_30": (0.30, (0.22, 0.38)),
    "85_15": (0.15, (0.07, 0.23)),
    "static_125": (0.25, (0.17, 0.33)),
    "static_150": (0.50, (0.40, 0.60)),
    "sso": (1.0,),
    "control": (0.30, (0.22, 0.38), True),
    "transition": (0.15, (0.07, 0.23), True, True),
}


@dataclass(frozen=True)
class Policy:
    """Freeze a single cost, tax, and wash-sale scenario."""

    st_rate: float = 0.24
    lt_rate: float = 0.15
    wash_scope: str = "same_symbol"
    cost_per_share: float = 0.03


POLICY_SETTINGS = {
    "base": {},
    "top_tax": {"st_rate": 0.408, "lt_rate": 0.238},
    "paired_wash": {"wash_scope": "spy_sso_paired"},
    "double_cost": {"cost_per_share": 0.06},
}


@dataclass(frozen=True)
class Session:
    """Pin the day and the exchange event times independently of capture."""

    day: date
    market_open: datetime
    market_close: datetime


@dataclass(frozen=True)
class Quote:
    """Retain open and close quotes at each step of the attribution."""

    gross: tuple[float, float]
    after_expense: tuple[float, float]
    raw: tuple[float, float]


Quotes = dict[date, dict[str, Quote]]


def nyse_sessions(start: str, end: str) -> tuple[Session, ...]:
    """Include the prior NYSE session as the signal and opening-wealth base."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    schedule = get_calendar("NYSE").schedule(first - timedelta(days=10), last)
    evaluated = schedule.loc[start:end]
    if evaluated.empty or (evaluated.index[0].date(), evaluated.index[-1].date()) != (first, last):
        raise CaptureError("evaluation bounds must both be NYSE sessions")
    offset = schedule.index.get_loc(evaluated.index[0])
    return tuple(
        Session(day.date(), row.market_open.to_pydatetime(), row.market_close.to_pydatetime())
        for day, row in schedule.iloc[offset - 1 :].iterrows()
    )


def fixture_sessions(start: str, end: str) -> tuple[Session, ...]:
    """Return the exchange calendar for the frozen fixture."""
    return nyse_sessions(start, end)


def fixture_quotes(sessions: tuple[Session, ...], case: str) -> Quotes:
    """Build fictional quotes from fixed paths with explicit expense and financing legs."""
    if case == "main":
        closes = MAIN_CLOSES
    else:
        severity = STRESS_WINDOWS[case][-1]
        closes = tuple(
            tuple(100 + severity * (price - 100) for price in pair) for pair in STRESS_CLOSES
        )
    base = (100.0, 100.0)
    quotes = {}
    for index, (session, close) in enumerate(zip(sessions, (base, *closes), strict=True)):
        opening = base if index == 0 else closes[index - 2] if index > 1 else base
        if session.day == date(2026, 1, 2):
            opening = (81.0, 34.0)
        day_quotes = {}
        for symbol, open_price, close_price in zip(SYMBOLS, opening, close, strict=True):
            expense, financing = EXPENSE[symbol] / TRADING_DAYS, FINANCING[symbol] / TRADING_DAYS
            times = (max(index - 1, 0), index)
            gross = (float(open_price), float(close_price))
            expense_leg = tuple(
                price * (1 - expense) ** elapsed
                for price, elapsed in zip(gross, times, strict=True)
            )
            raw = tuple(
                price * (1 - financing) ** elapsed
                for price, elapsed in zip(expense_leg, times, strict=True)
            )
            day_quotes[symbol] = Quote(gross, expense_leg, raw)
        quotes[session.day] = day_quotes
    return quotes


def verified_sessions(
    root: Path, sessions: tuple[Session, ...], quotes: Quotes
) -> tuple[VerifiedSessionBundle, ...]:
    """Write and resolve synthetic Option A records against a single capture head."""
    for session in sessions:
        if session.day not in quotes or set(quotes[session.day]) != set(SYMBOLS):
            raise CaptureError(f"missing fixture session or instrument for {session.day}")
    records = []
    for session in sessions:
        day = session.day.isoformat()
        for symbol in SYMBOLS:
            opening, close = quotes[session.day][symbol].raw
            price = {"adjusted": False, "session_date": day, "o": opening, "c": close}
            rows = [("price", day, price)]
            for stream in ("distribution", "split"):
                claim = {
                    "stream": stream,
                    "start_date": day,
                    "end_date": day,
                    "complete": True,
                    "events": [],
                }
                rows.append(("action_coverage", f"{stream}:{day}", claim))
            for kind, source_id, payload in rows:
                records.append(
                    capture_raw(
                        root,
                        instrument=symbol,
                        record_kind=kind,
                        source="massive",
                        source_id=source_id,
                        observed_at=session.market_close + timedelta(hours=1),
                        raw=json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(),
                    )
                )
    pin = ledger_pin(records)
    return tuple(
        resolve_c8_session_bundle(
            root,
            expected_pin=pin,
            instruments=SYMBOLS,
            session_date=session.day,
            decision_at=session.market_close + timedelta(hours=2),
        )
        for session in sessions
    )


def require_prior_close(
    signal: VerifiedSessionBundle, previous: Session, execution: Session
) -> dict[str, float]:
    """Reject a same-day, stale or late close before constructing an order."""
    if (
        signal.session_date != previous.day
        or previous.day >= execution.day
        or not previous.market_close <= signal.decision_at < execution.market_open
    ):
        raise CaptureError(
            f"signal must use the prior fixture session close before {execution.day}"
        )
    return {symbol: prices[1] for symbol, prices in signal.prices.items()}


def _opening(arm: Arm, policy: Policy, start: date, source_pin: str) -> dict[str, Any]:
    """Pin the common cash or inherited lot book before any allocation."""
    opening = {
        "cash": 0.0 if arm.existing else CAPITAL,
        "source_pin": source_pin,
        "tax_rates": {"st_rate": policy.st_rate, "lt_rate": policy.lt_rate},
    }
    if arm.existing:
        opening.update(
            kind="lots",
            start=start.isoformat(),
            lots=list(OPENING_LOTS),
            complete_opening=True,
            no_prior_tax_or_pending_wash=True,
            no_prior_wash_adjustments=True,
        )
    return opening


def _orders(
    arm: Arm,
    policy: Policy,
    prior_close: dict[str, float],
    opens: dict[str, float],
    shares: dict[str, float],
    cash: float,
    *,
    transition: bool,
    reserve: float = 0.0,
) -> tuple[list[dict[str, Any]], float]:
    """Set share ceilings at the prior close and cap opening buys by portfolio cash."""
    equity = cash + fsum(shares[symbol] * prior_close[symbol] for symbol in SYMBOLS)
    targets = {
        symbol: max(0.0, equity) * weight / prior_close[symbol]
        for symbol, weight in zip(SYMBOLS, (1 - arm.sso, arm.sso), strict=True)
    }
    if not isfinite(policy.cost_per_share) or policy.cost_per_share <= 0:
        raise ValueError("Fixture execution cost must be positive and finite")
    unit_cost = policy.cost_per_share
    transition_tax = 0.0
    fills = []
    for side in ("sell", "buy"):
        for symbol in SYMBOLS:
            target_change = targets[symbol] - shares[symbol]
            price = opens[symbol]
            if side == "sell":
                qty = -target_change
                if qty <= 0:
                    continue
                cash += qty * (price - unit_cost)
                if transition and symbol == "SSO":
                    basis = OPENING_LOTS[1]["basis"]
                    transition_tax = max(0.0, qty * (price - unit_cost - basis)) * policy.lt_rate
                shares[symbol] -= qty
            else:
                qty = min(
                    target_change,
                    max(0.0, (cash - reserve - transition_tax - CASH_BUFFER) / (price + unit_cost)),
                )
                if qty <= 0:
                    continue
                cash -= qty * (price + unit_cost)
                shares[symbol] += qty
            fills.append(
                {
                    "side": side,
                    "symbol": symbol,
                    "qty": qty,
                    "price": price,
                    "cost": qty * unit_cost,
                }
            )
    return fills, transition_tax


@dataclass(frozen=True)
class FundingLot:
    """Track an outstanding share slice at its costed basis."""

    qty: float
    basis: float


Lots = dict[str, list[FundingLot]]


def _hifo_indices(held: list[FundingLot]) -> list[int]:
    """Order held lots highest basis first with insertion order as tie-breaker."""
    return sorted(range(len(held)), key=lambda idx: (-held[idx].basis, idx))


def apply_fill_to_lots(lots: Lots, fill: dict[str, Any]) -> None:
    """Add a costed purchase or consume held share slices in HIFO order."""
    symbol, qty = fill["symbol"], fill["qty"]
    if fill["side"] == "buy":
        lots.setdefault(symbol, []).append(
            FundingLot(qty, (qty * fill["price"] + fill["cost"]) / qty)
        )
        return
    remaining = qty
    held = lots[symbol]
    for idx in _hifo_indices(held):
        lot = held[idx]
        if remaining <= 0:
            break
        if remaining < lot.qty and not isclose(remaining, lot.qty, rel_tol=REL_TOL):
            held[idx] = FundingLot(lot.qty - remaining, lot.basis)
            remaining = 0.0
            break
        remaining -= lot.qty
        held[idx] = FundingLot(0.0, lot.basis)
    lots[symbol] = [lot for lot in held if lot.qty > 0]
    if remaining > REL_TOL * qty:
        raise CaptureError(f"HIFO lot quantity does not cover sale of {symbol}")


def journal_funding_lots(journal_path: Path, expected_head: str) -> Lots:
    """Read authoritative tax bases, including wash adjustments, at the caller's head."""
    _, owner, head = journal._load(journal_path)
    if head != expected_head:
        raise CaptureError("funding lot read does not match the caller's journal head")
    lots: Lots = {}
    for lot in owner._book._lots:
        lots.setdefault(lot.symbol, []).append(FundingLot(lot.qty, lot.per_share))
    return lots


def apply_split_to_lots(lots: Lots, symbol: str, ratio: float) -> None:
    """Carry the same total basis into the split share units."""
    lots[symbol] = [FundingLot(lot.qty * ratio, lot.basis / ratio) for lot in lots.get(symbol, ())]


def plan_funding_sales(
    lots: Lots,
    assessed_tax: float,
    cash: float,
    open_prices: dict[str, float],
    unit_cost: float,
    sale_date: date,
    *,
    execution_lots: Lots | None = None,
) -> list[dict[str, Any]]:
    """Cover tax with costed gain-only sales from each symbol's HIFO lot prefix."""
    if cash >= assessed_tax:
        return []
    if not isfinite(unit_cost) or unit_cost <= 0:
        raise CaptureError("funding cost per share must be positive and finite")
    remaining = assessed_tax - cash
    sales = []
    for symbol, held in lots.items():
        if not held:
            continue
        price = open_prices[symbol]
        net_price = price - unit_cost
        if net_price <= 0:
            continue
        if execution_lots is not None and any(
            lot.basis >= net_price for lot in execution_lots.get(symbol, ())
        ):
            # The v25 engine sells highest basis first, including wash adjustments.
            continue
        gain_quantities = []
        for idx in _hifo_indices(held):
            lot = held[idx]
            if lot.basis >= net_price:
                break
            gain_quantities.append(lot.qty)
        available = fsum(gain_quantities)
        if execution_lots is not None:
            available = min(available, sum(lot.qty for lot in execution_lots.get(symbol, ())))
        if not available:
            continue
        # Leave room for rounding of the separately costed v25 executions.
        qty = min(available, (remaining + CASH_BUFFER) / net_price)
        cost = qty * unit_cost
        sales.append(
            {
                "symbol": symbol,
                "qty": qty,
                "price": price,
                "cost": cost,
                "date": sale_date.isoformat(),
            }
        )
        remaining -= qty * price - cost
        if remaining <= 0:
            return sales
    raise CaptureError(f"gain-only HIFO funding shortfall on {sale_date}: ${remaining:.8f}")


def apply_funding_sales(
    lots: Lots, shares: dict[str, float], sales: list[dict[str, Any]], cash: float
) -> float:
    """Consume planned sales and credit their net proceeds before paying tax."""
    for sale in sales:
        symbol, qty = sale["symbol"], sale["qty"]
        apply_fill_to_lots(lots, {**sale, "side": "sell"})
        shares[symbol] = fsum(lot.qty for lot in lots[symbol])
        cash += qty * sale["price"] - sale["cost"]
    return cash


def _attribution(
    opening: dict[str, Any], quotes: Quotes, audit: list[dict[str, Any]], terminal_cash: float
) -> dict[str, float]:
    """Reprice journal-verified trades on the gross, expense and raw quote legs."""
    start, end = min(quotes).isoformat(), max(quotes).isoformat()
    flows = [(start, lot["symbol"], -lot["qty"], 1) for lot in opening.get("lots", [])]
    costs, taxes = [], []
    for index, event in enumerate(audit):
        payload = event["payload"]
        if event["kind"] == "execution_cost":
            buy = payload["side"] == "buy"
            day = event["date"]
            signed = -payload["qty"] if buy else payload["qty"]
            flows.append((day, payload["symbol"], signed, int(day == end)))
            costs.append(payload["cost"])
        if event["kind"] == "funding_cost":
            day = event["date"]
            symbol = audit[index - 1]["payload"]["symbol"]
            qty = payload["gross"] / quotes[date.fromisoformat(day)][symbol].raw[0]
            flows.append((day, symbol, qty, 0))
            costs.append(payload["cost"])
        if event["kind"] == "tax_payment":
            taxes.append(payload["amount"])
    pnls = [
        fsum(
            qty * getattr(quotes[date.fromisoformat(day)][symbol], leg)[edge]
            for day, symbol, qty, edge in flows
        )
        for leg in ("gross", "after_expense", "raw")
    ]
    return metrics.decompose(*pnls, fsum(costs), fsum(taxes), terminal_cash - CAPITAL)


@dataclass(frozen=True)
class Tape:
    """Keep the expected calendar, verified prices, and attribution legs together."""

    sessions: tuple[Session, ...]
    quotes: Quotes
    bundles: tuple[VerifiedSessionBundle, ...]


def _run_arm(root: Path, tape: Tape, arm: Arm, policy: Policy) -> dict[str, Any]:
    """Execute all of one arm's sessions atomically through the v25 journal."""
    sessions, quotes, bundles = tape.sessions, tape.quotes, tape.bundles
    source_pin = f"c8-offline-fixture:{bundles[0].ledger_pin['final_record_sha256']}"
    opening = _opening(arm, policy, sessions[0].day, source_pin)
    manifest = {
        "version": 25,
        "cost_required": True,
        "wash_scope": policy.wash_scope,
        "events": [],
    }
    root.mkdir(parents=True)
    state_path = root / "caller.json"
    journal_path = root / "journal.json"
    caller = DurableCaller.create(state_path, journal_path, journal, opening, manifest)
    shares = dict.fromkeys(SYMBOLS, 0.0)
    lots: Lots = {symbol: [] for symbol in SYMBOLS}
    for lot in opening.get("lots", []):
        shares[lot["symbol"]] += lot["qty"]
        lots[lot["symbol"]].append(FundingLot(lot["qty"], lot["basis"]))
    cash = opening["cash"]
    marks = {sessions[0].day: CAPITAL}
    interim_marks = []
    resets = []
    transition_reserve, liability = 0.0, 0.0
    first, end = sessions[1].day, sessions[-1].day
    result = caller.read()
    for previous, session, signal, bundle in zip(
        sessions[:-1], sessions[1:], bundles[:-1], bundles[1:], strict=True
    ):
        day = session.day.isoformat()
        if bundle.splits or bundle.distributions or bundle.classifications:
            raise CaptureError(f"unexpected action in the zero-action fixture on {day}")
        prior_close = require_prior_close(signal, previous, session)
        open_prices = {symbol: quote[0] for symbol, quote in bundle.prices.items()}
        close_prices = {symbol: quote[1] for symbol, quote in bundle.prices.items()}

        def command(kind: str, **inputs: Any) -> dict[str, Any]:
            return {"kind": kind, "inputs": {"source_pin": source_pin, **inputs}}

        commands = []
        year_turn = previous.day.year != session.day.year
        reserve = liability
        if year_turn:
            sales = plan_funding_sales(
                lots,
                liability,
                cash,
                open_prices,
                policy.cost_per_share,
                session.day,
                execution_lots=(
                    journal_funding_lots(journal_path, result["head"]) if cash < liability else None
                ),
            )
            commands.append(
                command("close_and_fund", year=previous.day.year, payment_date=day, sales=sales)
            )
            cash = apply_funding_sales(lots, shares, sales, cash) - liability
            reserve = 0.0
        if session.day == end:
            held = {symbol: qty for symbol, qty in shares.items() if qty > 0}
            commands.extend(
                [
                    command(
                        "terminal_liquidate",
                        day=day,
                        prices={symbol: close_prices[symbol] for symbol in held},
                        costs={symbol: qty * policy.cost_per_share for symbol, qty in held.items()},
                    ),
                    command("audit", day=day),
                ]
            )
        else:
            held_value = fsum(shares[symbol] * prior_close[symbol] for symbol in SYMBOLS)
            sso_weight = shares["SSO"] * prior_close["SSO"] / held_value if held_value else 0.0
            reset = (
                session.day != first
                and previous.day.month != session.day.month
                and arm.band is not None
                and not arm.band[0] <= sso_weight <= arm.band[1]
            )
            if reset or (session.day == first and (arm.transition or not arm.existing)):
                fills, reserved = _orders(
                    arm,
                    policy,
                    prior_close,
                    open_prices,
                    shares,
                    cash - reserve,
                    transition=session.day == first and arm.transition,
                )
                transition_reserve += reserved
                if reset:
                    resets.append(day)
                for fill in fills:
                    apply_fill_to_lots(lots, fill)
                    commands.append(command("fill", day=day, **fill))
            commands.append(
                command(
                    "mark",
                    day=day,
                    prices={
                        symbol: close_prices[symbol] for symbol, qty in shares.items() if qty > 0
                    },
                )
            )

        try:
            result = apply_c8_session_to_caller(caller, bundle, commands)
        except (CaptureError, journal.JournalBlocked) as exc:
            exc.add_note(f"Fixture arm {root.name}, session {day}")
            raise
        cash = result["cash"]
        if session.day != end:
            liability = result["mark"]["tax_liability"]
            marks[session.day] = result["mark"]["value"]
            interim_marks.append(result["mark"])
    reopened = DurableCaller(state_path, journal).read()
    if reopened != result or result["terminal_pending"] or result["close_mark"]["provisional"]:
        raise ValueError(f"Fixture terminal settlement or durable replay failed on {end}")
    scoring = result["scoring_mark"]
    marks[end] = scoring["value"]
    audit = result["audit"]
    attribution = _attribution(opening, quotes, audit, cash)
    return {
        "target_exposure": 1 + arm.sso,
        "opening_lots": opening.get("lots", []),
        "manifest_version": manifest["version"],
        "journal_head": result["head"],
        "reopened_head": reopened["head"],
        "terminal_cash": cash,
        "net_return": (cash - CAPITAL) / CAPITAL,
        "transition_tax_reserved": transition_reserve,
        "tax_payments": {
            event["date"]: event["payload"]["amount"]
            for event in audit
            if event["kind"] == "tax_payment"
        },
        "wash_disallowed": fsum(
            event["payload"]["disallowed"] for event in audit if event["kind"] == "wash_adjustment"
        ),
        "switches": len(resets),
        "switch_dates": resets,
        "realized_short_term_gains": fsum(
            event["payload"]["gain"]
            for event in audit
            if event["kind"] == "sell"
            and event["date"] != end.isoformat()
            and event["payload"]["term"] == "ST"
        ),
        "decomposition": attribution,
        "interim_marks": interim_marks,
        "scoring_mark": scoring,
        "settled_close_mark": result["close_mark"],
        "audit": audit,
        **metrics.path_metrics(marks),
    }


def _tape(root: Path, start: str, end: str, case: str) -> Tape:
    """Construct one complete independent fixture window before making orders."""
    sessions = fixture_sessions(start, end)
    quotes = fixture_quotes(sessions, case)
    return Tape(sessions, quotes, verified_sessions(root, sessions, quotes))


def _ladder(
    root: Path, tape: Tape, arms: dict[str, Arm], policy: Policy, *, include_existing: bool
) -> dict[str, dict[str, Any]]:
    """Benchmark every arm against SPY and static 1.25x on identical dates and costs."""
    result = {
        name: _run_arm(root / name, tape, arm, policy)
        for name, arm in arms.items()
        if include_existing or not arm.existing
    }
    for arm in result.values():
        arm["excess_vs_spy"] = arm["net_return"] - result["spy"]["net_return"]
        arm["gap_vs_static_125"] = arm["net_return"] - result["static_125"]["net_return"]
    return result


def _tape_evidence(tape: Tape) -> dict[str, Any]:
    """Preserve the complete fictional quote legs, capture times and capture head."""
    return {
        "ledger_pin": tape.bundles[0].ledger_pin,
        "sessions": [
            {
                "day": session.day.isoformat(),
                "open_at": session.market_open.isoformat(),
                "close_at": session.market_close.isoformat(),
                "observed_at": (session.market_close + timedelta(hours=1)).isoformat(),
                "verified_at": bundle.decision_at.isoformat(),
                "quotes": {
                    symbol: asdict(quote) for symbol, quote in tape.quotes[session.day].items()
                },
            }
            for session, bundle in zip(tape.sessions, tape.bundles, strict=True)
        ],
    }


def _fixture_covariance(tape: Tape) -> dict[str, Any]:
    """Run the formula against a 2x daily-reset proxy and an invented observation series."""
    closes = [bundle.prices for bundle in tape.bundles]
    index, synthetic, observed = [], [], []
    for before, after in zip(closes[:-1], closes[1:], strict=True):
        index_return = after["SPY"][1] / before["SPY"][1] - 1
        index.append(index_return)
        synthetic.append(2 * index_return - (EXPENSE["SSO"] + FINANCING["SSO"]) / TRADING_DAYS)
        observed.append(after["SSO"][1] / before["SSO"][1] - 1)
    return {
        "status": "synthetic_fixture_only",
        "real_overlap_status": "blocked",
        "index_returns": index,
        "synthetic_fund_returns": synthetic,
        "fictional_observed_returns": observed,
        **metrics.covariance_gap(index, synthetic, observed),
    }


def run_study(root: Path, eval_start: str, eval_end: str) -> dict[str, Any]:
    """Run only the frozen fixture and explicitly retain the unavailable real checks."""
    if (eval_start, eval_end) != (EVAL_START, EVAL_END):
        raise CaptureError("only the frozen fixture dates are supported")
    arms = {name: Arm(*settings) for name, settings in ARM_SETTINGS.items()}
    policies = {name: Policy(**settings) for name, settings in POLICY_SETTINGS.items()}
    tape = _tape(root / "main-capture", eval_start, eval_end, "main")
    comparisons = {
        name: _ladder(root / name, tape, arms, policy, include_existing=True)
        for name, policy in policies.items()
    }
    stress = {}
    for label, (panel_start, panel_end, start, end, _) in STRESS_WINDOWS.items():
        fixture = _tape(root / label / "capture", start, end, label)
        stress[label] = {
            "eval_start": start,
            "eval_end": end,
            "historical_start": panel_start,
            "historical_end": panel_end,
            "historical_status": "blocked",
            "tape": _tape_evidence(fixture),
            "arms": _ladder(
                root / label / "arms", fixture, arms, policies["base"], include_existing=False
            ),
        }
    return {
        "policies": {name: asdict(policy) for name, policy in policies.items()},
        "arm_parameters": {name: asdict(arm) for name, arm in arms.items()},
        "tape": _tape_evidence(tape),
        "comparisons": comparisons,
        "stress": stress,
        "covariance": _fixture_covariance(tape),
        "checks": {
            "historical_raw_execution_opens": {
                "status": "blocked",
                "start": "2006-06-21",
                "end": "2026-09-29",
                "reason": "Option A leaves full-window execution opens unverified",
            },
            "matched_moc": {
                "status": "blocked",
                "reason": "licensed execution evidence unverified",
            },
            "real_sso_covariance": {
                "status": "blocked",
                "reason": "verified matched overlap unavailable",
            },
            "prospective_scoring": {
                "status": "pending",
                "end": "2027-09-30",
                "reason": "awaiting registration and authorized Option A capture",
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Publish only a completed offline fixture with code and input provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-start", default=EVAL_START, help="inclusive first main fixture date"
    )
    parser.add_argument("--eval-end", default=EVAL_END, help="inclusive last main fixture date")
    parser.add_argument("--out", type=Path, help="output JSON (defaults to the study folder)")
    args = parser.parse_args(argv)
    output = args.out or study_dir(__file__) / "_sso_allocation_fixture_results.json"
    with TemporaryDirectory(prefix="c8-allocation-fixture-") as work:
        result = run_study(Path(work), args.eval_start, args.eval_end)
    code = (
        Path(__file__).resolve(),
        Path(metrics.__file__).resolve(),
        Path(journal.__file__).resolve(),
        ROOT / "src/ggTrader/lab/research_accounting.py",
    )
    write_json(
        output,
        {
            "study": "sso-allocation-review",
            "kind": "synthetic_fixture_only",
            "eval_start": args.eval_start,
            "eval_end": args.eval_end,
            "result": result,
            "provenance": {
                **binding(ROOT),
                "code_sha256": {
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in code
                },
            },
        },
        strict=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
