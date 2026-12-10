"""Replay B5 and its two benchmarks through the offline v26 accounting journal."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from math import ceil, fsum, isfinite
from pathlib import Path
from typing import Any

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import (
    CaptureError,
    _select_matching_revision,
    _verified_blob,
    decision_available_at,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import (
    B5SessionBundle,
    SessionActions,
    apply_b5_session_to_caller,
    resolve_b5_session_bundles,
)
from ggTrader.lab.etf_provider_contract import raw_massive_prices
from ggTrader.lab.research_accounting import ResearchAccounting
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.utils.study import bootstrap, load_driver

bootstrap(__file__)

from opening_execution import CloseOrder, fill_next_open  # noqa: E402
from volatility_signal import (  # noqa: E402
    AMENDED_DECISION_TIME,
    EASTERN,
    FALLBACK_DECISION_TIME,
    DatedReturn,
    FrozenCalibrationPrefix,
    calculate_signal,
    next_nyse_session,
    nyse_close_time,
    nyse_sessions_between,
)

PAIR = ("SPY", "BIL")
ARMS = ("overlay", "monthly_75_25", "spy_buy_hold")
MANIFEST = {"version": 26, "events": [], "cost_required": True, "dynamic_actions": True}
TAX_RATES = {"st_rate": 0.37, "lt_rate": 0.20}
OPENING_WEALTH = 1000.0
SALE_PROCEEDS_ELIGIBLE = True
COST_RATE = Decimal("0.0005")
SELL_FACTOR = (1 - COST_RATE) ** 2
BUY_FACTOR = (1 + COST_RATE) ** 2
RESERVE_RATE = Decimal("0.005")
EMPTY_ACTIONS = SessionActions((), (), (), ())
Row = dict[str, Any]


@dataclass(frozen=True)
class CloseDecision:
    """Pin the prior raw closes and the cutoff used to select them."""

    session: date
    cutoff: datetime
    closes: tuple[Decimal, Decimal]
    available_at: datetime


def _at(day: date, clock: time) -> datetime:
    return datetime.combine(day, clock, EASTERN)


def _decimal(value: int | float | Decimal) -> Decimal:
    return Decimal(str(value))


def _prior_day(day: date) -> date:
    return nyse_sessions_between(day - timedelta(days=14), day - timedelta(days=1))[-1]


class CapturePrices:
    """Index exact pinned revisions and use the fallback only for missing prices."""

    def __init__(self, root: Path, pin: Row) -> None:
        self.root = root
        self.pin = pin
        self.records = verify_ledger(root, expected_pin=pin)
        self.prices: dict[tuple[str, str], list[Row]] = {}
        for row in self.records:
            if (
                row["record_kind"] == "price"
                and row["source"] == "massive"
                and row["instrument"] in PAIR
            ):
                self.prices.setdefault((row["source_id"], row["instrument"]), []).append(row)

    def _pair_at(self, session: date, cutoff: datetime) -> dict[str, tuple[Decimal, datetime]]:
        closing = _at(session, nyse_close_time(session))
        selected = {}
        for symbol in PAIR:
            candidates = self.prices.get((session.isoformat(), symbol), [])
            if not any(
                decision_available_at(row, prospective=True) <= cutoff for row in candidates
            ):
                continue
            revision = _select_matching_revision(candidates, cutoff, prospective=True)
            available = decision_available_at(revision, prospective=True)
            if available < closing:
                raise CaptureError(f"{symbol} price evidence precedes the close on {session}")
            _, close = raw_massive_prices(
                json.loads(_verified_blob(self.root, revision)), session_date=session
            )
            selected[symbol] = (_decimal(close), available)
        return selected

    def decision(self, session: date) -> CloseDecision:
        """Read both references at the first approved cutoff with a complete pair."""
        cutoff = _at(session, AMENDED_DECISION_TIME)
        pair = self._pair_at(session, cutoff)
        if len(pair) != len(PAIR):
            cutoff = _at(next_nyse_session(session), FALLBACK_DECISION_TIME)
            pair = self._pair_at(session, cutoff)
        if len(pair) != len(PAIR):
            raise CaptureError(f"SPY/BIL price evidence missing at both cutoffs on {session}")
        spy, bil = pair["SPY"], pair["BIL"]
        return CloseDecision(session, cutoff, (spy[0], bil[0]), max(spy[1], bil[1]))

    def bundles(self, decisions: Sequence[CloseDecision]) -> tuple[B5SessionBundle, ...]:
        """Bind verified prices separately from the morning and evening actions."""
        return resolve_b5_session_bundles(
            self.root,
            expected_pin=self.pin,
            instruments=PAIR,
            sessions=[
                (
                    decision.session,
                    _at(decision.session, FALLBACK_DECISION_TIME),
                    _at(decision.session, AMENDED_DECISION_TIME),
                    decision.cutoff,
                )
                for decision in decisions
            ],
        )

    def ric_terms(self, bundles: Iterable[B5SessionBundle]) -> dict[str, Row]:
        """Read pinned declaration and record dates for cross-year entitlements."""
        by_hash = {row["record_sha256"]: row for row in self.records}
        result = {}
        for bundle in bundles:
            for action in bundle.morning_actions.distributions:
                ex, pay = (
                    date.fromisoformat(action["ex_date"]),
                    date.fromisoformat(action["pay_date"]),
                )
                if pay.year == ex.year:
                    continue
                raw = json.loads(_verified_blob(self.root, by_hash[action["record_sha256"]]))
                payable = json.loads(
                    _verified_blob(self.root, by_hash[action["payable_record_sha256"]])
                )
                declaration = raw.get("declaration_date") or payable.get("declaration_date")
                record = raw.get("record_date") or payable.get("record_date")
                if not declaration or not record:
                    raise CaptureError(f"Missing cross-year declaration or record date on {ex}")
                result[action["event_id"]] = {
                    "declaration": declaration,
                    "record": record,
                    "known_date": action["available_at"].astimezone(EASTERN).date().isoformat(),
                    "earliest_cash_date": pay.isoformat(),
                }
        return result


def resolve_close_decision(root: Path, pin: Row, session: date) -> CloseDecision:
    """Read the raw prior closing references from one pinned capture."""
    return CapturePrices(root, pin).decision(session)


def resolve_scoring_bundles(
    root: Path, pin: Row, sessions: Sequence[date]
) -> tuple[B5SessionBundle, ...]:
    """Resolve a common scored tape with the next-open price fallback when needed."""
    capture = CapturePrices(root, pin)
    return capture.bundles([capture.decision(session) for session in sessions])


def overlay_weight(
    prefix: FrozenCalibrationPrefix,
    returns: Sequence[DatedReturn],
    decision: CloseDecision,
    prior_cutoffs: Mapping[date, datetime],
) -> Decimal:
    """Compute the inverse-variance weight with each earlier cutoff held fixed."""
    signal = calculate_signal(
        (*prefix.sessions, *(row.session for row in returns)),
        returns,
        decision.session,
        decision.cutoff,
        decision_time=decision.cutoff.astimezone(EASTERN).time(),
        decision_cutoff=decision.cutoff,
        frozen_prefix=prefix,
        prior_cutoffs=prior_cutoffs,
    )
    return _decimal(signal.spy_weight)


def _command(owner: ResearchAccounting, kind: str, **inputs: Any) -> Row:
    return {"kind": kind, "inputs": {"source_pin": owner._source_pin, **inputs}}


class _PinnedCaller(DurableCaller):
    """Keep the preview's journal head fixed until the session is accepted."""

    def __init__(self, caller: DurableCaller, head: str) -> None:
        super().__init__(caller.path, caller.backend)
        self.head = head

    def transact(
        self,
        identifier: str,
        command: Row,
        *,
        preflight: Callable[[str, str, Row, str], None] | None = None,
    ) -> Row:
        """Reject intervening writes under the caller's transaction lock."""

        def check(path: str, ident: str, request: Row, current_head: str) -> None:
            if current_head != self.head:
                raise ValueError("B5 journal changed since the opening orders were frozen")
            if preflight is not None:
                preflight(path, ident, request, current_head)

        return super().transact(identifier, command, preflight=check)


def _preview(caller: DurableCaller) -> tuple[ResearchAccounting, _PinnedCaller]:
    """Replay an isolated owner so the sizing pass never changes durable state."""
    with caller._lock():
        state = caller._load()
        if state["pending"] is not None:
            raise ValueError("Recover the pending B5 journal request before sizing")
        path = journal._path(state["journal"])
        with journal._lock(path):
            data, owner, head = journal._load(path)
        if head != state["head"] or data["manifest"] != MANIFEST or owner._journal_blocked:
            raise ValueError("B5 requires a confirmed, unblocked v26 journal")
        if data["opening"].get("tax_rates") != TAX_RATES:
            raise ValueError("B5 requires the pinned 37% / 20% rates")
    return owner, _PinnedCaller(caller, head)


def _stage(owner: ResearchAccounting, commands: list[Row], command: Row) -> None:
    # The bridge validates the full session and replays these commands before appending.
    journal._execute(owner, command)
    commands.append(command)


def _entitle(owner: ResearchAccounting, item: Row, ric_terms: Mapping[str, Row]) -> Row:
    ident = item["event_id"]
    cross_year = item["ex_date"][:4] != item["pay_date"][:4]
    if cross_year and ident not in ric_terms:
        raise CaptureError(f"Missing cross-year declaration evidence for {ident}")
    return _command(
        owner,
        "entitle",
        ident=ident,
        economic_id=ident,
        symbol=item["instrument"],
        per_share=item["per_share"],
        ex_date=item["ex_date"],
        pay_date=item["pay_date"],
        issuer="ric" if cross_year else "ric_in_year",
        **({"ric_facts": ric_terms[ident]} if cross_year else {}),
    )


def _receipt(owner: ResearchAccounting, row: Row, item: Row, day: str) -> Row:
    ident = row["event_id"]
    if item["issuer"] == "ric":
        if "observed_per_share" in row:
            shares = sum(_decimal(lot["qty"]) for lot in item["lots"])
            observed_amount = float(shares * _decimal(row["observed_per_share"]))
        else:
            observed_amount = row["observed_amount"]
        return _command(
            owner,
            "observe_ric",
            ident=ident,
            observed_date=day,
            observed_amount=observed_amount,
            **{key: row[key] for key in ("actual_date", "receipt_id", "revision")},
        )
    return _command(
        owner, "receive", ident=ident, day=item["pay_date"].isoformat(), observed_date=day
    )


def _classification(owner: ResearchAccounting, row: Row, item: Row, session: date) -> Row | None:
    facts = row.get("classification")
    if not isinstance(facts, dict):
        raise CaptureError(f"Missing issuer tax-character facts for {row['event_id']}")
    ordinary = (
        type(facts.get("eligible_fraction")) in (int, float) and facts["eligible_fraction"] == 0
    )
    if not ordinary and session < item["ex_date"] + timedelta(days=60):
        return None
    if not isinstance(row.get("tax_year"), int):
        raise CaptureError(f"Missing issuer tax year for {row['event_id']}")
    day, ident = session.isoformat(), row["event_id"]
    if item["issuer"] == "ric":
        return _command(
            owner,
            "classify_ric",
            ident=ident,
            classification=facts,
            available_date=facts["available"],
            payment_date=day,
            character=row.get("character"),
            classification_source=row["source"],
            revision=row["revision"],
            sales=[],
        )
    if row["tax_year"] in owner._book._assessments:
        return _command(
            owner,
            "classify_in_year_ric",
            ident=ident,
            classification=facts,
            payment_date=day,
            sales=[],
        )
    return _command(
        owner,
        "classify",
        ident=ident,
        classification=facts,
        day=day,
        character=row.get("character"),
    )


def _settlements(
    owner: ResearchAccounting,
    commands: list[Row],
    actions: SessionActions,
    cutoff: datetime,
    session: date,
) -> None:
    """Stage earned cash and eligible issuer revisions visible at this cutoff."""
    for row in actions.receipts:
        item = owner._distributions.get(row["event_id"])
        if item and not item["received"] and row["available_at"] <= cutoff:
            _stage(owner, commands, _receipt(owner, row, item, session.isoformat()))
    for row in actions.classifications:
        item = owner._distributions.get(row["event_id"])
        if item and item["received"] and not item["classified"] and row["available_at"] <= cutoff:
            command = _classification(owner, row, item, session)
            if command is not None:
                _stage(owner, commands, command)


def _stage_actions(
    owner: ResearchAccounting, bundle: B5SessionBundle, ric_terms: Mapping[str, Row]
) -> list[Row]:
    """Apply morning actions in the same order used by the final journal session."""
    commands: list[Row] = []
    actions = bundle.morning_actions
    for item in (*actions.distributions, *actions.splits):
        if item.get("available_at", bundle.open_decision_at) > bundle.open_decision_at:
            raise ValueError("Corporate action was unavailable before the open")
    for item in actions.distributions:
        _stage(owner, commands, _entitle(owner, item, ric_terms))
    for split in actions.splits:
        if split.get("cash_in_lieu", False) is not False:
            raise ValueError("B5 cannot settle cash in lieu of shares")
        _stage(
            owner,
            commands,
            _command(
                owner,
                "split",
                symbol=split["instrument"],
                ratio=split["ratio"],
                day=bundle.session_date.isoformat(),
            ),
        )
    _settlements(owner, commands, actions, bundle.open_decision_at, bundle.session_date)
    return commands


def _holdings(owner: ResearchAccounting) -> dict[str, int]:
    held = dict.fromkeys(PAIR, 0)
    for lot in owner._book._lots:
        if lot.symbol not in held or not float(lot.qty).is_integer():
            raise ValueError("B5 requires whole SPY and BIL shares")
        held[lot.symbol] += int(lot.qty)
    return held


def _unpaid(owner: ResearchAccounting) -> Decimal:
    unpaid = owner._book.unpaid_tax
    return _decimal(unpaid) if unpaid > journal.PAYMENT_TOLERANCE else Decimal(0)


def _validate_decision(decision: CloseDecision, bundle: B5SessionBundle) -> None:
    session = bundle.session_date
    if (
        next_nyse_session(decision.session) != session
        or decision.cutoff
        not in (
            _at(decision.session, AMENDED_DECISION_TIME),
            _at(session, FALLBACK_DECISION_TIME),
        )
        or not _at(decision.session, nyse_close_time(decision.session))
        <= decision.available_at
        <= decision.cutoff
        <= bundle.open_decision_at
        or any(not price.is_finite() or price <= 0 for price in decision.closes)
    ):
        raise ValueError("Invalid prior-close decision evidence")


def _freeze(
    owner: ResearchAccounting,
    bundle: B5SessionBundle,
    decision: CloseDecision,
    spy_weight: Decimal | None,
) -> CloseOrder:
    """Compute net share ceilings using only prior closes and the staged morning book."""
    _validate_decision(decision, bundle)
    references = {
        symbol: Fraction(price) for symbol, price in zip(PAIR, decision.closes, strict=True)
    }
    for split in bundle.morning_actions.splits:
        references[split["instrument"]] /= Fraction(_decimal(split["ratio"]))
    held = _holdings(owner)
    cash = Fraction(_decimal(owner._book.cash))
    due = Fraction(_unpaid(owner))
    gross = cash + sum(held[symbol] * references[symbol] for symbol in PAIR)
    gross += sum(
        Fraction(_decimal(item["amount"]))
        for item in owner._distributions.values()
        if not item["received"]
    )
    # Splits can produce repeating decimal reference prices. Multiply the exact
    # fractions by whole shares before converting the net portfolio value.
    net_equity = max(Fraction(0), gross - due)
    reserve = net_equity * Fraction(RESERVE_RATE)
    quantities = dict.fromkeys(PAIR, 0)
    if spy_weight is not None:
        if not spy_weight.is_finite() or not 0 <= spy_weight <= 1:
            raise ValueError("SPY weight must be between zero and one")
        investable = net_equity - reserve
        for symbol, weight in zip(PAIR, (spy_weight, 1 - spy_weight), strict=True):
            quantities[symbol] = (investable * Fraction(weight)) // references[symbol] - held[
                symbol
            ]
    if spy_weight is not None or due:
        proceeds = {symbol: references[symbol] * Fraction(SELL_FACTOR) for symbol in PAIR}
        cash += sum(max(0, -qty) * proceeds[symbol] for symbol, qty in quantities.items())
        for symbol in reversed(PAIR):
            if cash >= due + reserve:
                break
            reduced = min(0, quantities[symbol])
            extra = min(held[symbol] + reduced, ceil((due + reserve - cash) / proceeds[symbol]))
            if extra:
                quantities[symbol] = reduced - extra
                cash += extra * proceeds[symbol]
        if cash < due + reserve:
            raise ValueError("Prior-close holdings cannot cover unpaid tax and the reserve")
    return CloseOrder(
        bundle.session_date,
        (quantities["SPY"], quantities["BIL"]),
        Decimal(reserve.numerator) / Decimal(reserve.denominator),
    )


def _cost(shares: int, price: Decimal, side: str) -> float:
    factor = BUY_FACTOR - 1 if side == "buy" else 1 - SELL_FACTOR
    return float(shares * price * factor)


def _execute_open(
    owner: ResearchAccounting, commands: list[Row], bundle: B5SessionBundle, order: CloseOrder
) -> dict[str, int]:
    """Settle the fixed opening sells and tax, then cap purchases at spendable cash."""
    day = bundle.session_date.isoformat()
    opens = {symbol: _decimal(bundle.prices[symbol][0]) for symbol in PAIR}
    frozen = dict(zip(PAIR, order.quantities, strict=True))
    sales = [
        {
            "symbol": symbol,
            "qty": -frozen[symbol],
            "price": float(opens[symbol]),
            "cost": _cost(-frozen[symbol], opens[symbol], "sell"),
            "date": day,
        }
        for symbol in reversed(PAIR)
        if frozen[symbol] < 0
    ]
    due = _unpaid(owner)
    cash = _decimal(owner._book.cash)
    cash += sum(sale["qty"] * opens[sale["symbol"]] * SELL_FACTOR for sale in sales)
    if cash < due:
        raise ValueError("Frozen opening sales cannot cover unpaid tax")
    if due:
        _stage(owner, commands, _command(owner, "settle_tax", day=day, sales=sales))
    else:
        for sale in sales:
            inputs = {key: value for key, value in sale.items() if key != "date"}
            _stage(owner, commands, _command(owner, "fill", day=day, side="sell", **inputs))
    filled = {symbol: min(0, qty) for symbol, qty in frozen.items()}
    if cash < due + order.reserve or not any(qty > 0 for qty in order.quantities):
        return filled
    buys = replace(order, quantities=(max(0, frozen["SPY"]), max(0, frozen["BIL"])))
    fill = fill_next_open(
        buys,
        _at(bundle.session_date, time(9, 30)),
        (opens["SPY"], opens["BIL"]),
        _decimal(owner._book.cash),
        SALE_PROCEEDS_ELIGIBLE,
        split_pending=False,
    )
    for trade in fill.trades:
        symbol, qty = trade.symbol, trade.shares
        _stage(
            owner,
            commands,
            _command(
                owner,
                "fill",
                day=day,
                symbol=symbol,
                qty=qty,
                side="buy",
                price=float(opens[symbol]),
                cost=_cost(qty, opens[symbol], "buy"),
            ),
        )
        filled[symbol] = qty
    return filled


def _pending_distributions(owner: ResearchAccounting) -> bool:
    return any(not item["classified"] for item in owner._distributions.values())


def _prices_held(owner: ResearchAccounting, bundle: B5SessionBundle) -> dict[str, float]:
    return {symbol: bundle.prices[symbol][1] for symbol, qty in _holdings(owner).items() if qty}


def _evening_settlement_actions(bundle: B5SessionBundle) -> SessionActions:
    """Keep morning classifications eligible if their receipts first arrive in the evening."""
    return replace(
        bundle.evening_actions,
        classifications=(
            *bundle.morning_actions.classifications,
            *bundle.evening_actions.classifications,
        ),
    )


def _validate_opening_wealth(opening_wealth: float) -> float:
    """Require positive finite starting cash per arm."""
    if (
        isinstance(opening_wealth, bool)
        or not isinstance(opening_wealth, (int, float))
        or not isfinite(opening_wealth)
        or opening_wealth <= 0
    ):
        raise ValueError("Opening wealth must be a positive finite number")
    return float(opening_wealth)


def execute_session(
    caller: DurableCaller,
    bundle: B5SessionBundle,
    decision: CloseDecision,
    *,
    spy_weight: Decimal | None,
    liquidate: bool = False,
    ric_terms: Mapping[str, Row] | None = None,
) -> Row:
    """Preview and submit a complete scored session as one v26 journal transaction."""
    owner, pinned = _preview(caller)
    day = bundle.session_date
    commands = _stage_actions(owner, bundle, ric_terms or {})
    order = _freeze(owner, bundle, decision, spy_weight)
    opening = _execute_open(owner, commands, bundle, order)
    _settlements(
        owner, commands, _evening_settlement_actions(bundle), bundle.close_decision_at, day
    )
    if (day.month, day.day) == (12, 31):
        _stage(owner, commands, _command(owner, "assess_year", year=day.year, day=day.isoformat()))
    held = _holdings(owner)
    prices = _prices_held(owner, bundle)
    _stage(owner, commands, _command(owner, "mark", day=day.isoformat(), prices=prices))
    if liquidate:
        kind = "begin_terminal" if _pending_distributions(owner) else "terminal_liquidate"
        costs = {
            symbol: _cost(held[symbol], _decimal(price), "sell") for symbol, price in prices.items()
        }
        _stage(
            owner, commands, _command(owner, kind, day=day.isoformat(), prices=prices, costs=costs)
        )
    result = apply_b5_session_to_caller(pinned, bundle, commands)
    mark = result["scoring_mark"] if liquidate else result["mark"]
    gross = mark["gross_value"]
    return {
        **result,
        "audit": _audit(owner),
        "frozen_quantities": dict(zip(PAIR, order.quantities, strict=True)),
        "opening_quantities": opening,
        "spy_exposure": held["SPY"] * bundle.prices["SPY"][1] / gross if gross else 0.0,
    }


def _audit(owner: ResearchAccounting) -> list[Row]:
    return [
        {"kind": event.kind, "date": event.date.date().isoformat(), "payload": event.payload}
        for event in owner.audit_events()
    ]


def _non_session_year_end_preflight(
    path: str, identifier: str, command: Row, expected_head: str
) -> None:
    """Validate non-session year-end assessment through the public journal preflight."""
    if command.get("kind") != "assess_year":
        raise ValueError("Non-session boundary permits assess_year only")
    journal.validate_command(path, identifier, command, expected_head)


def _assess_non_session_year_end(caller: DurableCaller, day: date) -> None:
    """Post the prescribed calendar year boundary when NYSE has no December 31 session."""
    if (day.month, day.day) != (12, 31) or nyse_sessions_between(day, day):
        raise ValueError(f"{day} requires a scheduled session year-end assessment")
    owner, pinned = _preview(caller)
    pinned.transact(
        f"b5-assess:{day}",
        _command(owner, "assess_year", year=day.year, day=day.isoformat()),
        preflight=_non_session_year_end_preflight,
    )


def settle_terminal(caller: DurableCaller, bundles: Iterable[B5SessionBundle]) -> Row:
    """Continue only receipts, tax and classification after the scored terminal sales."""
    result = caller.read()
    if not result.get("terminal_pending"):
        return result
    for bundle in bundles:
        owner, pinned = _preview(caller)
        day = bundle.session_date
        if owner._date is not None and day.year > owner._date.year:
            prior_end = date(owner._date.year, 12, 31)
            if owner._date.year not in owner._book._assessments:
                _assess_non_session_year_end(caller, prior_end)
                owner, pinned = _preview(caller)
        commands: list[Row] = []
        _settlements(owner, commands, bundle.morning_actions, bundle.open_decision_at, day)
        if _unpaid(owner):
            _stage(owner, commands, _command(owner, "settle_tax", day=day.isoformat(), sales=[]))
        _settlements(
            owner, commands, _evening_settlement_actions(bundle), bundle.close_decision_at, day
        )
        if (day.month, day.day) == (12, 31) and day.year not in owner._book._assessments:
            _stage(
                owner, commands, _command(owner, "assess_year", year=day.year, day=day.isoformat())
            )
        if not _pending_distributions(owner) and not _unpaid(owner):
            commands.append(
                _command(owner, "terminal_liquidate", day=day.isoformat(), prices={}, costs={})
            )
        if commands:
            # A flat portfolio earns no distributions and has no shares to split.
            settlement_bundle = replace(
                bundle,
                morning_actions=replace(bundle.morning_actions, splits=(), distributions=()),
            )
            result = apply_b5_session_to_caller(pinned, settlement_bundle, commands)
            if "settled_terminal_cash" in result:
                return result
    raise ValueError("B5 terminal settlement is incomplete at the pinned cutoff")


@dataclass(frozen=True)
class StudyTape:
    """Hold the identical dated inputs used by all three arms."""

    decisions: Mapping[date, CloseDecision]
    scored: tuple[B5SessionBundle, ...]
    settlements: Iterable[B5SessionBundle]
    overlay_weights: Mapping[date, Decimal]
    settlement_cutoff: datetime
    input_provenance: Row
    ric_terms: Mapping[str, Row]
    opening_wealth: float = OPENING_WEALTH


def _window(
    eval_start: str, eval_end: str, settlement_cutoff: str
) -> tuple[tuple[date, ...], datetime]:
    start, end = date.fromisoformat(eval_start), date.fromisoformat(eval_end)
    days = nyse_sessions_between(start, end)
    if not days or days[0] != start or days[-1] != end:
        raise ValueError("Evaluation bounds must be ordered NYSE sessions")
    if "T" not in settlement_cutoff:
        cutoff = _at(date.fromisoformat(settlement_cutoff), time(23, 59, 59))
    else:
        cutoff = datetime.fromisoformat(settlement_cutoff)
        if cutoff.utcoffset() is None:
            raise ValueError("Settlement cutoff timestamp requires an offset")
        cutoff = cutoff.astimezone(EASTERN)
    if cutoff < _at(end, AMENDED_DECISION_TIME):
        raise ValueError("Settlement cutoff precedes the evaluation-end decision")
    return days, cutoff


def _weight(arm: str, session: date, prior: date, first: bool, tape: StudyTape) -> Decimal | None:
    if arm == "overlay":
        return tape.overlay_weights[prior]
    if arm == "monthly_75_25" and (first or session.month != prior.month):
        return Decimal("0.75")
    if arm == "spy_buy_hold" and first:
        return Decimal(1)
    return None


def _run_arm(root: Path, tape: StudyTape, arm: str) -> Row:
    source_pin = journal._hash(tape.input_provenance)
    opening_wealth = _validate_opening_wealth(tape.opening_wealth)
    caller = DurableCaller.create(
        root / f"{arm}-caller.json",
        root / f"{arm}-journal.json",
        journal,
        {"kind": "cash", "cash": opening_wealth, "source_pin": source_pin, "tax_rates": TAX_RATES},
        MANIFEST,
    )
    marks, exposures = [], []
    prior = _prior_day(tape.scored[0].session_date)
    for index, bundle in enumerate(tape.scored):
        session = bundle.session_date
        prior_year_end = date(prior.year, 12, 31)
        if index and prior.year != session.year and prior != prior_year_end:
            _assess_non_session_year_end(caller, prior_year_end)
        result = execute_session(
            caller,
            bundle,
            tape.decisions[prior],
            spy_weight=_weight(arm, session, prior, index == 0, tape),
            liquidate=index == len(tape.scored) - 1,
            ric_terms=tape.ric_terms,
        )
        marks.append(result.get("scoring_mark", result.get("mark")))
        exposures.append(result["spy_exposure"])
        prior = session
    final = settle_terminal(caller, tape.settlements)
    owner, _ = _preview(caller)
    audit = _audit(owner)
    trade_rows = [event["payload"] for event in audit if event["kind"] == "execution_cost"]
    taxes = fsum(event["payload"]["amount"] for event in audit if event["kind"] == "tax_payment")
    return {
        "daily_marks": marks,
        "spy_exposures": exposures,
        "scoring_mark": final["scoring_mark"],
        "settled_terminal_cash": final["settled_terminal_cash"],
        "settlement_day": final["close_mark"]["day"],
        "unpaid_tax": final["unpaid_tax"],
        "head": final["head"],
        "metrics": {
            "turnover": fsum(row["gross"] for row in trade_rows) / opening_wealth,
            "costs": fsum(row["cost"] for row in trade_rows),
            "taxes": taxes,
        },
    }


def _run_arms(root: Path, tape: StudyTape) -> Row:
    opening_wealth = _validate_opening_wealth(tape.opening_wealth)
    root.mkdir(parents=True, exist_ok=True)
    arms = {arm: _run_arm(root, tape, arm) for arm in ARMS}
    metrics = load_driver(Path(__file__).with_name("b5_overlay_metrics.py"))
    for name in ("monthly_75_25", "spy_buy_hold", "overlay"):
        arm = arms[name]
        comparator = arms["monthly_75_25"]["metrics"].get("mean_spy_exposure")
        arm["metrics"] = metrics.summarize_arm(
            [mark["value"] for mark in arm["daily_marks"]],
            arm["spy_exposures"],
            opening_wealth=opening_wealth,
            comparator_exposure=comparator if name == "overlay" else None,
            **arm["metrics"],
        )
    comparison = arms["overlay"]["metrics"]
    scored_end = tape.scored[-1].session_date
    return {
        "pair": list(PAIR),
        "manifest_version": MANIFEST["version"],
        "tax_rates": TAX_RATES,
        "opening_wealth": opening_wealth,
        "sale_proceeds_eligible": SALE_PROCEEDS_ELIGIBLE,
        "eval_start": tape.scored[0].session_date.isoformat(),
        "eval_end": scored_end.isoformat(),
        "settlement_cutoff": tape.settlement_cutoff.isoformat(),
        "input_provenance": tape.input_provenance,
        "price_cutoffs": {
            **{day.isoformat(): item.cutoff.isoformat() for day, item in tape.decisions.items()},
            scored_end.isoformat(): (
                tape.scored[-1].price_decision_at or tape.scored[-1].close_decision_at
            ).isoformat(),
        },
        "exposure_mismatch_pp": comparison["exposure_mismatch_pp"],
        "descriptive_only": comparison["descriptive_only"],
        "arms": arms,
    }


def _fixture_bundle(
    day: date, *, prices: dict[str, tuple[float, float]], actions: SessionActions = EMPTY_ACTIONS
) -> B5SessionBundle:
    return B5SessionBundle(
        day,
        _at(day, FALLBACK_DECISION_TIME),
        _at(day, AMENDED_DECISION_TIME),
        {"fixture": "b5-v26-hand-case-h"},
        prices,
        actions,
        EMPTY_ACTIONS,
    )


def _fixture_actions(day: date) -> SessionActions:
    distributions, receipts, classifications = [], [], []
    for symbol, ex, pay, amount, eligible in (
        ("SPY", date(2027, 8, 2), date(2027, 8, 3), 2, 0.5),
        ("BIL", date(2027, 9, 1), date(2027, 9, 2), 1, 0.0),
    ):
        ident = f"h-{symbol}"
        row = {"instrument": symbol, "event_id": ident, "available_at": _at(day, time(8, 45))}
        if day == ex:
            distributions.append(
                {**row, "ex_date": ex.isoformat(), "pay_date": pay.isoformat(), "per_share": amount}
            )
        if day == pay:
            receipts.append(
                {**row, "actual_date": pay.isoformat(), "receipt_id": f"{ident}-receipt"}
            )
        if day == date(2028, 1, 10):
            facts = {
                "source": "state_street",
                "revision": f"{ident}-ici",
                "available": day.isoformat(),
                "ordinary": True,
                "eligible_fraction": eligible,
                "complete_holding_history": True,
                "no_diminished_risk": True,
            }
            classifications.append(
                {
                    **row,
                    "source": facts["source"],
                    "revision": facts["revision"],
                    "tax_year": 2027,
                    "classification": facts,
                }
            )
    return SessionActions((), tuple(distributions), tuple(receipts), tuple(classifications))


def _fixture_prices(day: date) -> dict[str, tuple[float, float]]:
    july_end, eval_end = date(2027, 7, 30), date(2027, 9, 30)
    spy_open = 100 if day <= july_end else 120
    spy_close = 100 if day < july_end else (120 if day < eval_end else 130)
    return {"SPY": (spy_open, spy_close), "BIL": (50, 50 if day < eval_end else 52)}


def run_fixture_study(
    root: Path,
    eval_start: str,
    eval_end: str,
    settlement_cutoff: str,
    *,
    opening_wealth: float = OPENING_WEALTH,
) -> Row:
    """Replay precommitted hand case (h), with its pinned scoring dates."""
    wealth = _validate_opening_wealth(opening_wealth)
    days, cutoff = _window(eval_start, eval_end, settlement_cutoff)
    if days[0] != date(2027, 7, 29) or days[-1] != date(2027, 9, 30):
        raise ValueError("The B5 hand fixture requires 2027-07-29 through 2027-09-30")
    scored = tuple(
        _fixture_bundle(day, prices=_fixture_prices(day), actions=_fixture_actions(day))
        for day in days
    )
    priors = (date(2027, 7, 28), *days[:-1])
    decisions = {
        day: CloseDecision(
            day,
            _at(day, AMENDED_DECISION_TIME),
            (_decimal(_fixture_prices(day)["SPY"][1]), Decimal(50)),
            _at(day, time(20, 15)),
        )
        for day in priors
    }
    settle = tuple(
        _fixture_bundle(day, prices=_fixture_prices(day), actions=_fixture_actions(day))
        for day in (date(2027, 12, 31), date(2028, 1, 3), date(2028, 1, 10))
        if _at(day, AMENDED_DECISION_TIME) <= cutoff
    )
    weights = {day: Decimal("0.5" if day < date(2027, 7, 30) else "0.25") for day in priors}
    return _run_arms(
        root,
        StudyTape(
            decisions,
            scored,
            settle,
            weights,
            cutoff,
            {"fixture": "b5-v26-hand-case-h"},
            {},
            opening_wealth=wealth,
        ),
    )


def _total_return(prior: CloseDecision, bundle: B5SessionBundle) -> float:
    """Build one SPY total return from its frozen raw close and covered actions."""
    actions = bundle.morning_actions
    ratio = next(
        (_decimal(row["ratio"]) for row in actions.splits if row["instrument"] == "SPY"), 1
    )
    dividend = sum(
        _decimal(row["per_share"]) for row in actions.distributions if row["instrument"] == "SPY"
    )
    current = _decimal(bundle.prices["SPY"][1])
    return float((current * ratio + dividend) / prior.closes[0] - 1)


class CapturedSettlement:
    """Resolve each post-sale session on demand and share it across the three arms."""

    def __init__(self, capture: CapturePrices, eval_end: date, cutoff: datetime) -> None:
        self.capture = capture
        self.cutoff = cutoff
        start = next_nyse_session(eval_end)
        self.days = nyse_sessions_between(start, cutoff.date()) if start <= cutoff.date() else ()
        self.bundles: dict[date, B5SessionBundle] = {}

    def __iter__(self) -> Iterator[B5SessionBundle]:
        for day in self.days:
            if _at(day, AMENDED_DECISION_TIME) > self.cutoff:
                break
            if day not in self.bundles:
                decision = self.capture.decision(day)
                if decision.cutoff > self.cutoff:
                    break
                self.bundles[day] = self.capture.bundles((decision,))[0]
            yield self.bundles[day]


def run_study(
    root: Path,
    eval_start: str,
    eval_end: str,
    settlement_cutoff: str,
    *,
    fixture: bool = False,
    ledger_root: Path | None = None,
    pin: Row | None = None,
    frozen_prefix: FrozenCalibrationPrefix | None = None,
    opening_wealth: float = OPENING_WEALTH,
) -> Row:
    """Replay pinned capture evidence offline, or replay the fixture when explicitly requested."""
    wealth = _validate_opening_wealth(opening_wealth)
    has_capture = (ledger_root is not None, pin is not None, frozen_prefix is not None)
    if fixture:
        if any(has_capture):
            raise ValueError("Fixture replay cannot be combined with capture arguments")
        return run_fixture_study(
            root, eval_start, eval_end, settlement_cutoff, opening_wealth=wealth
        )
    if not all(has_capture):
        raise ValueError("A capture replay requires a ledger, ledger pin and frozen SPY prefix")
    scored_days, cutoff = _window(eval_start, eval_end, settlement_cutoff)
    first_prior = _prior_day(scored_days[0])
    if not frozen_prefix.sessions or frozen_prefix.sessions[-1] > first_prior:
        raise ValueError("The frozen prefix must end by the first prior close")
    prefix_end = frozen_prefix.sessions[-1]
    days = nyse_sessions_between(prefix_end, scored_days[-1])
    capture = CapturePrices(ledger_root, pin)
    decisions = {day: capture.decision(day) for day in days}
    if decisions[days[-1]].cutoff > cutoff:
        raise ValueError("Evaluation-end price evidence arrives after the settlement cutoff")
    bundles = capture.bundles(tuple(decisions[day] for day in days[1:]))
    scored = tuple(bundle for bundle in bundles if bundle.session_date >= scored_days[0])
    priors = {first_prior, *scored_days[:-1]}
    returns: list[DatedReturn] = []
    prior_cutoffs: dict[date, datetime] = {}
    weights: dict[date, Decimal] = {}
    previous = decisions[prefix_end]
    if prefix_end == first_prior:
        weights[prefix_end] = overlay_weight(frozen_prefix, returns, previous, prior_cutoffs)
    for bundle in bundles:
        decision = decisions[bundle.session_date]
        returns.append(
            DatedReturn(decision.session, decision.available_at, _total_return(previous, bundle))
        )
        if decision.session in priors:
            weights[decision.session] = overlay_weight(
                frozen_prefix, returns, decision, prior_cutoffs
            )
        prior_cutoffs[decision.session] = decision.cutoff
        previous = decision
    return _run_arms(
        root,
        StudyTape(
            decisions,
            scored,
            CapturedSettlement(capture, scored_days[-1], cutoff),
            weights,
            cutoff,
            {"ledger_pin": pin, "frozen_prefix_sha256": frozen_prefix.sha256},
            capture.ric_terms(scored),
            opening_wealth=wealth,
        ),
    )
