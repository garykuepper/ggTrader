"""Capture or dry-run C8 SPY and SSO with pinned Option A evidence and v25 accounting."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from math import fsum, isclose, isfinite
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import (
    CaptureError,
    _canonical,
    _utc,
    _verified_blob,
    _verify_ledger,
    capture_raw,
    decision_available_at,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import (
    VerifiedSessionBundle,
    apply_c8_session_to_caller,
    resolve_c8_session_bundles,
)
from ggTrader.lab.etf_provider_contract import (
    parse_proshares_sso_distributions_json,
    parse_proshares_sso_splits_csv,
    parse_ssga_spy_distributions_xlsx,
)
from ggTrader.lab.massive_c8_client import (
    MassiveBasicClient,
    capture_option_a_window,
    fetch_proshares_distributions,
    fetch_proshares_splits,
    fetch_ssga_workbook,
    reconcile_option_a_window,
)
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, load_driver

ROOT = bootstrap(__file__)

MARKET_ZONE = ZoneInfo("America/New_York")
ISSUERS = {"SPY": "state_street", "SSO": "proshares"}
ARMS = ("spy", "70_30", "85_15", "static_125", "static_150", "sso")
BENCHMARKS = ("spy", "static_125")
STUB = "conservative_unqualified_dry_run_stub"
REPLAY_CLOCK_HMS = (20, 30)
SESSION_CUTOFF_HMS = (23, 59, 59)

Row = dict[str, Any]


@lru_cache(maxsize=1)
def _run() -> Any:
    """Load this study's fixture driver by path to avoid ``sys.modules['run']`` collisions."""
    return load_driver(Path(__file__).with_name("run.py"))


@lru_cache(maxsize=1)
def _metrics() -> Any:
    """Load this study's metrics module by path to avoid sibling module collisions."""
    return load_driver(Path(__file__).with_name("metrics.py"))


def _market_time(day: date) -> datetime:
    """Put simulated historical inputs after the daily aggregate release."""
    return datetime.combine(day, time(*REPLAY_CLOCK_HMS), MARKET_ZONE)


def _market_bounds(records: list[Row]) -> tuple[date, date]:
    """Find the first and last dates shared by the two Massive price feeds."""
    dates = {
        symbol: {
            date.fromisoformat(row["source_id"])
            for row in records
            if (row["instrument"], row["record_kind"], row["source"])
            == (symbol, "price", "massive")
        }
        for symbol in _run().SYMBOLS
    }
    common = dates["SPY"] & dates["SSO"]
    if not common:
        raise CaptureError("Option A ledger has no common SPY and SSO price sessions")
    return min(common), max(common)


def _copy_ledger(source: Path, dest: Path, records: list[Row]) -> None:
    """Copy verified bytes to a fresh destination before adding any dry-run data."""
    if dest.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(
        dest.resolve()
    ):
        raise CaptureError("dry-run ledger must use a separate directory")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise CaptureError("dry-run ledger destination must be empty")
    (dest / "blobs").mkdir()
    for name in {"manifest.json", "observations.jsonl", *(row["raw_blob"] for row in records)}:
        copy2(source / name, dest / name)


def build_conservative_dry_run_ledger(
    source_ledger: Path,
    dest_ledger: Path,
    *,
    expected_pin: Row,
    start: date,
    end: date,
    observed_at: datetime,
) -> Row:
    """Add explicitly simulated unqualified cash settlements to a verified ledger copy.

    Existing receipt and classification identities take precedence. Stub observations
    use the payable session's after-close clock and retain the actual generation time.
    """
    observed_at = _utc(observed_at)
    if start > end:
        raise CaptureError("dry-run start must not follow end")
    records = verify_ledger(source_ledger, expected_pin=expected_pin)
    _, last = _market_bounds(records)
    sessions = {
        session.day
        for session in _run().nyse_sessions(start.isoformat(), max(end, last).isoformat())
    }
    actions: dict[tuple[str, str], Row] = {}
    existing = set()
    for record in records:
        kind, symbol = record["record_kind"], record["instrument"]
        if symbol not in ISSUERS or kind not in {
            "distribution",
            "declaration",
            "receipt",
            "classification",
        }:
            continue
        payload = json.loads(_verified_blob(source_ledger, record))
        ident = payload.get("event_id", record["source_id"])
        if kind == "distribution" and record["source"] == "massive":
            actions[symbol, ident] = payload
        elif record["source"] in ("massive", ISSUERS[symbol]):
            existing.add((symbol, ident, kind))

    stub_rows = []
    for (symbol, ident), payload in actions.items():
        ex = date.fromisoformat(payload["ex_dividend_date"])
        pay = date.fromisoformat(payload["pay_date"])
        if not start <= ex <= end or pay > last:
            continue
        if pay not in sessions:
            raise CaptureError(f"cannot simulate {ident} receipt off the exchange calendar: {pay}")
        simulated = _market_time(pay)
        if simulated > observed_at:
            continue
        shared = {
            "event_id": ident,
            "revision": STUB,
            "evidence_kind": STUB,
            "stub_generated_at": observed_at.isoformat(),
        }
        if (
            (symbol, ident, "declaration") not in existing
            and pay.year == ex.year + 1
            and pay.month == 1
        ):
            record_day = date.fromisoformat(payload.get("record_date") or str(ex))
            raw_decl = payload.get("declaration_date")
            decl_day = date.fromisoformat(raw_decl) if raw_decl else None
            if (
                (decl_day is None or decl_day.year != ex.year or decl_day.month not in (10, 11, 12))
                and ex.month in (10, 11, 12)
                and record_day.year == ex.year
                and record_day.month in (10, 11, 12)
            ):
                oct_first = date(ex.year, 10, 1)
                bounded_decl = max(oct_first, min(ex, record_day) - timedelta(days=1))
                stub_rows.append(
                    (
                        symbol,
                        "declaration",
                        STUB,
                        ident,
                        _market_time(bounded_decl),
                        {**shared, "declaration_date": bounded_decl.isoformat()},
                    )
                )
        for kind, source, fields in (
            (
                "receipt",
                "massive",
                {"actual_date": pay.isoformat(), "receipt_id": f"{STUB}:{ident}"},
            ),
            (
                "classification",
                ISSUERS[symbol],
                {
                    "character": "unqualified",
                    "eligible_fraction": 0.0,
                    "tax_year": ex.year,
                    "classification": None,
                },
            ),
        ):
            if (symbol, ident, kind) not in existing:
                stub_rows.append((symbol, kind, source, ident, simulated, {**shared, **fields}))
    _copy_ledger(source_ledger, dest_ledger, records)
    for symbol, kind, source, ident, simulated, raw in stub_rows:
        records.append(
            capture_raw(
                dest_ledger,
                instrument=symbol,
                record_kind=kind,
                source=source,
                source_id=f"{STUB}:{ident}",
                observed_at=simulated,
                raw=_canonical(raw),
            )
        )
    pin = ledger_pin(records)
    verify_ledger(dest_ledger, expected_pin=pin)
    return pin


def _find_declaration_record(
    ledger_root: Path,
    verified_records: list[Row],
    symbol: str,
    ident: str,
    cutoff: datetime,
) -> tuple[date, bool] | None:
    """Return an attested issuer (or dry-run stub) declaration date and stub flag."""
    candidates = [
        record
        for record in verified_records
        if record["instrument"] == symbol
        and record["record_kind"] == "declaration"
        and record["source"] in (ISSUERS[symbol], STUB)
        and decision_available_at(record, prospective=True) <= cutoff
    ]
    matched: list[tuple[int, datetime, date, bool]] = []
    for record in candidates:
        payload = json.loads(_verified_blob(ledger_root, record))
        if record["source"] == ISSUERS[symbol] and "event_id" not in payload:
            raise CaptureError("issuer declaration requires an explicit economic event ID")
        if payload.get("event_id", record["source_id"]) != ident:
            continue
        decl_text = payload.get("declaration_date")
        if not isinstance(decl_text, str) or not decl_text.strip():
            raise CaptureError(f"invalid declaration_date in declaration supplement for {ident}")
        parsed = date.fromisoformat(decl_text)
        if parsed.isoformat() != decl_text:
            raise CaptureError(f"invalid declaration_date format for {ident}")
        is_stub = record["source"] == STUB or payload.get("evidence_kind") == STUB
        matched.append(
            (
                1 if is_stub else 0,
                decision_available_at(record, prospective=True),
                parsed,
                is_stub,
            )
        )
    if not matched:
        return None
    matched.sort(key=lambda item: (item[0], -item[1].timestamp()))
    best_priority, best_time, best_day, best_stub = matched[0]
    for priority, available, day, _ in matched[1:]:
        if priority == best_priority and available == best_time and day != best_day:
            raise CaptureError(f"conflicting declaration dates for {symbol}:{ident}")
    return best_day, best_stub


def _entitlement(
    ledger_root: Path,
    records: dict[str, Row],
    verified_records: list[Row],
    action: Row,
    source_pin: str,
) -> Row:
    """Freeze v25 entitlement facts to the action and payable records at the ex-date."""
    ex = date.fromisoformat(action["ex_date"])
    pay = date.fromisoformat(action["pay_date"])
    known = min(ex, action["available_at"].astimezone(MARKET_ZONE).date())
    ident = action["event_id"]
    inputs = {
        "ident": ident,
        "economic_id": ident,
        "symbol": action["instrument"],
        "per_share": action["per_share"],
        "ex_date": ex.isoformat(),
        "pay_date": pay.isoformat(),
        "source_pin": source_pin,
    }
    declaration_stub = False
    if pay.year == ex.year:
        inputs["issuer"] = "ric_in_year"
    elif pay.year == ex.year + 1 and pay.month == 1:
        action_record = records[action["record_sha256"]]
        payable_record = records[action["payable_record_sha256"]]
        # The resolver verified the chain, then selected these exact records by hash.
        for record in (action_record, payable_record):
            payload = {key: value for key, value in record.items() if key != "record_sha256"}
            if hashlib.sha256(_canonical(payload)).hexdigest() != record["record_sha256"]:
                raise CaptureError("distribution metadata changed after ledger verification")
        raw = json.loads(_verified_blob(ledger_root, action_record))
        payable = json.loads(_verified_blob(ledger_root, payable_record))
        record_day = date.fromisoformat(
            raw.get("record_date") or payable.get("record_date") or str(ex)
        )
        ex_cutoff = _utc(datetime.combine(ex, time(*SESSION_CUTOFF_HMS), MARKET_ZONE))
        supplemental = _find_declaration_record(
            ledger_root, verified_records, action["instrument"], ident, ex_cutoff
        )
        if supplemental is not None:
            declaration, declaration_stub = supplemental
        else:
            raw_decl = raw.get("declaration_date")
            if not isinstance(raw_decl, str) or not raw_decl.strip():
                raise CaptureError(
                    f"RIC distribution {ident} requires an attested declaration_date"
                )
            declaration = date.fromisoformat(raw_decl)
        if declaration.year != ex.year or declaration.month not in (10, 11, 12):
            raise CaptureError(
                f"RIC distribution {ident} declaration_date {declaration} is outside Oct-Dec "
                "of ex-year (vendor annual schedule requires issuer declaration supplement)"
            )
        if not declaration <= min(record_day, ex) or record_day > pay:
            raise CaptureError(f"invalid declaration or record date for RIC {ident}")
        known = max(declaration, known)
        inputs.update(
            issuer="ric",
            ric_facts={
                "declaration": declaration.isoformat(),
                "record": record_day.isoformat(),
                "known_date": known.isoformat(),
                "earliest_cash_date": pay.isoformat(),
            },
        )
    else:
        raise CaptureError(f"unsupported Option A distribution payable date for {ident}: {pay}")
    return {
        "revision": action["record_sha256"],
        "known_date": known.isoformat(),
        "inputs": inputs,
        "stub": declaration_stub,
    }


@dataclass
class Distribution:
    """Track one modeled entitlement until both cash and character reconcile."""

    amount: float
    issuer: str
    ex: date
    pay: date
    received: bool = False
    classified: bool = False


@dataclass
class ReplayState:
    """Keep spending capacity and share units for planning verified commands."""

    cash: float = field(default_factory=lambda: _run().CAPITAL)
    liability: float = 0.0
    shares: dict[str, float] = field(default_factory=lambda: dict.fromkeys(_run().SYMBOLS, 0.0))
    lots: dict[str, list[Any]] = field(
        default_factory=lambda: {symbol: [] for symbol in _run().SYMBOLS}
    )
    distributions: dict[str, Distribution] = field(default_factory=dict)
    switches: list[str] = field(default_factory=list)
    terminal_pending: bool = False
    conservative_settlements: bool = False

    def dividend_reserve(self, policy: Any) -> float:
        """Keep received but unclassified dividends available for their tax."""
        return fsum(
            item.amount * policy.st_rate
            for item in self.distributions.values()
            if item.received and not item.classified
        )


def _command(source_pin: str, kind: str, **inputs: Any) -> Row:
    """Bind a command to this arm's immutable capture pin."""
    return {"kind": kind, "inputs": {"source_pin": source_pin, **inputs}}


def _open_actions(
    state: ReplayState,
    bundle: VerifiedSessionBundle,
    events: dict[str, Row],
    source_pin: str,
    funding: FundingContext | None = None,
) -> list[Row]:
    """Register each ex-date position before applying split-adjusted share units."""
    commands = []
    for row in bundle.distributions:
        if row["record_kind"] == "receipt":
            continue
        event = events[row["event_id"]]
        terms = event["inputs"]
        state.distributions[terms["ident"]] = Distribution(
            state.shares[terms["symbol"]] * terms["per_share"],
            terms["issuer"],
            date.fromisoformat(terms["ex_date"]),
            date.fromisoformat(terms["pay_date"]),
        )
        state.conservative_settlements |= bool(event.get("stub"))
        commands.append(
            {"kind": "entitle", "inputs": {**terms, "manifest_revision": event["revision"]}}
        )
    for row in bundle.splits:
        symbol, ratio = row["instrument"], row["ratio"]
        _run().apply_split_to_lots(state.lots, symbol, ratio)
        if funding is not None:
            funding.apply_split(symbol, ratio)
        state.shares[symbol] *= ratio
        commands.append(
            _command(
                source_pin,
                "split",
                symbol=symbol,
                ratio=ratio,
                day=bundle.session_date.isoformat(),
            )
        )
    return commands


@dataclass
class FundingContext:
    """Keep verified sale prices and authoritative bases tied to a payment session."""

    journal_path: Path
    head: str
    day: date
    opens: dict[str, float]
    unit_cost: float
    execution_lots: dict[str, list[Any]] | None = None
    pending_splits: list[tuple[str, float]] = field(default_factory=list)

    def apply_split(self, symbol: str, ratio: float) -> None:
        """Keep the in-session authoritative lot mirror aligned across split actions."""
        if self.execution_lots is not None:
            _run().apply_split_to_lots(self.execution_lots, symbol, ratio)
        else:
            self.pending_splits.append((symbol, ratio))

    def plan(self, state: ReplayState, amount: float) -> list[Row]:
        """Fund a liability without dipping into loss lots or external cash."""
        run_mod = _run()
        if state.cash < amount and self.execution_lots is None:
            self.execution_lots = run_mod.journal_funding_lots(self.journal_path, self.head)
            for symbol, ratio in self.pending_splits:
                run_mod.apply_split_to_lots(self.execution_lots, symbol, ratio)
            self.pending_splits.clear()
        sales = run_mod.plan_funding_sales(
            state.lots,
            amount,
            state.cash,
            self.opens,
            self.unit_cost,
            self.day,
            execution_lots=self.execution_lots,
        )
        state.cash = (
            run_mod.apply_funding_sales(state.lots, state.shares, sales, state.cash) - amount
        )
        if self.execution_lots is not None:
            for sale in sales:
                run_mod.apply_fill_to_lots(self.execution_lots, {**sale, "side": "sell"})
        return sales


def _classification_command(
    row: Row, item: Distribution, day: date, source_pin: str, sales: list[Row]
) -> Row:
    """Select the v25 operation for an unassessed dividend or a prior-year revision."""
    terms = {"ident": row["event_id"], "classification": row.get("classification")}
    if item.issuer == "ric":
        return _command(
            source_pin,
            "classify_ric",
            **terms,
            payment_date=day.isoformat(),
            character=row.get("character"),
            available_date=row["available_at"].astimezone(MARKET_ZONE).date().isoformat(),
            classification_source=row["source"],
            revision=row["revision"],
            sales=sales,
        )
    if item.issuer == "ric_in_year" and item.pay.year < day.year:
        return _command(
            source_pin,
            "classify_in_year_ric",
            **terms,
            payment_date=day.isoformat(),
            sales=sales,
        )
    return _command(
        source_pin, "classify", **terms, day=day.isoformat(), character=row["character"]
    )


def _settlements(
    state: ReplayState,
    bundle: VerifiedSessionBundle,
    source_pin: str,
    funding: FundingContext,
    policy: Any,
    market_open: datetime,
) -> tuple[VerifiedSessionBundle, list[Row]]:
    """Apply only dated evidence available at this session's cutoff."""
    commands = []
    receipts = []
    day = bundle.session_date
    for row in bundle.distributions:
        item = state.distributions.get(row["event_id"])
        if row["record_kind"] == "receipt" and item and not item.received:
            actual = date.fromisoformat(row["actual_date"])
            if actual == day or (item.issuer == "ric" and actual < day):
                stub = row.get("evidence_kind") == STUB
                if item.issuer == "ric":
                    if stub:
                        # A dry-run receipt attests the payable date. Each arm simulates its cash.
                        row = {**row, "observed_amount": item.amount}
                    commands.append(
                        _command(
                            source_pin,
                            "observe_ric",
                            ident=row["event_id"],
                            observed_date=day.isoformat(),
                            **{
                                key: row[key]
                                for key in (
                                    "actual_date",
                                    "observed_amount",
                                    "receipt_id",
                                    "revision",
                                )
                            },
                        )
                    )
                else:
                    commands.append(
                        _command(
                            source_pin,
                            "receive",
                            ident=row["event_id"],
                            day=day.isoformat(),
                        )
                    )
                item.received = True
                state.cash += item.amount
                state.conservative_settlements |= stub
        receipts.append(row)
    for row in bundle.classifications:
        item = state.distributions.get(row["event_id"])
        if not item or not item.received or item.classified:
            continue
        facts = row.get("classification")
        if facts is not None and day < item.ex + timedelta(days=60):
            continue
        if item.issuer == "ric_in_year" and item.pay.year < day.year and facts is None:
            raise CaptureError(
                f"prior-year in-year RIC classification requires facts: {row['event_id']}"
            )
        # Ordinary-rate tax is a cash ceiling for the verified amendment.
        tax = item.amount * policy.st_rate
        sales = []
        if item.pay.year < day.year or item.issuer == "ric":
            if state.cash < tax and row["available_at"] > market_open:
                raise CaptureError(
                    f"tax funding shortfall for {row['event_id']} after the verified open"
                )
            sales = funding.plan(state, tax)
        else:
            state.liability += tax
        commands.append(_classification_command(row, item, day, source_pin, sales))
        item.classified = True
        state.conservative_settlements |= row.get("evidence_kind") == STUB
    return replace(bundle, distributions=tuple(receipts)), commands


def _rebalance(
    state: ReplayState,
    market: tuple[Any, Any],
    signal: VerifiedSessionBundle,
    bundle: VerifiedSessionBundle,
    arm: Any,
    policy: Any,
    first: bool,
    source_pin: str,
    opening_cash: float,
) -> list[Row]:
    """Size at a prior verified close and execute only at the next raw open."""
    run_mod = _run()
    previous, session = market
    prior = run_mod.require_prior_close(signal, previous, session)
    for row in bundle.splits:
        prior[row["instrument"]] /= row["ratio"]
    held = fsum(state.shares[symbol] * prior[symbol] for symbol in run_mod.SYMBOLS)
    weight = state.shares["SSO"] * prior["SSO"] / held if held else 0.0
    reset = (
        not first
        and previous.day.month != session.day.month
        and arm.band is not None
        and not arm.band[0] <= weight <= arm.band[1]
    )
    if not (first or reset):
        return []
    opens = {symbol: quote[0] for symbol, quote in bundle.prices.items()}
    reserve = state.liability + state.dividend_reserve(policy)
    spendable = max(0.0, min(state.cash, opening_cash) - reserve)
    fills, _ = run_mod._orders(
        arm,
        policy,
        prior,
        opens,
        state.shares,
        spendable,
        transition=False,
    )
    if reset and fills:
        state.switches.append(session.day.isoformat())
    for fill in fills:
        run_mod.apply_fill_to_lots(state.lots, fill)
    return [_command(source_pin, "fill", day=session.day.isoformat(), **fill) for fill in fills]


def _summarize_arm(
    state: ReplayState,
    result: Row,
    reopened: Row,
    marks: dict[date, float],
    arm: Any,
) -> Row:
    """Reconcile verified cash flows and report only portfolio-level values."""
    capital = _run().CAPITAL
    if result != reopened or result["terminal_pending"] or result["close_mark"]["provisional"]:
        raise CaptureError("Option A terminal settlement or durable journal replay failed")
    flows, costs, payments = [], [], []
    counts: Counter[str] = Counter()
    for event in result["audit"]:
        kind, payload = event["kind"], event["payload"]
        counts[kind] += 1
        if kind in {"execution_cost", "funding_cost"}:
            flows.append(-payload["gross"] if payload.get("side") == "buy" else payload["gross"])
            costs.append(payload["cost"])
        elif kind in {"distribution_receipt", "ric_receipt_observed"}:
            flows.append(payload["amount"])
        elif kind == "tax_payment":
            payments.append((event["date"], payload["amount"]))
    pnl, cost, tax = fsum(flows), fsum(costs), fsum(amount for _, amount in payments)
    terminal = result["cash"]
    net = fsum((pnl, -cost, -tax))
    if not isclose(net, terminal - capital, abs_tol=1e-8, rel_tol=0.0):
        raise CaptureError(
            f"Option A wealth bridge did not reconcile: {net} vs {terminal - capital}"
        )
    scoring, settled = result["scoring_mark"], result["close_mark"]
    marks[date.fromisoformat(scoring["day"])] = scoring["value"]
    return {
        "manifest_version": 25,
        "target_exposure": 1 + arm.sso,
        "journal_head": result["head"],
        "reopened_head": reopened["head"],
        "terminal_cash": terminal,
        "settlement_date": settled["day"],
        "net_return": (terminal - capital) / capital,
        "scoring_mark": scoring,
        "settled_close_mark": settled,
        "tax_payments": {
            day: fsum(amount for when, amount in payments if when == day) for day in dict(payments)
        },
        "switches": len(state.switches),
        "switch_dates": state.switches,
        "event_counts": dict(counts),
        "conservative_settlements": state.conservative_settlements,
        "decomposition": {
            "realized_net_before_costs_and_taxes": pnl,
            "trading_costs": cost,
            "taxes_paid": tax,
            "net_pnl": net,
            "residual": net - (terminal - capital),
        },
        **_metrics().path_metrics(marks),
    }


@dataclass(frozen=True)
class ReplayWindow:
    """Share the calendar and single resolved bundle sequence across every arm."""

    sessions: tuple[Any, ...]
    bundles: tuple[VerifiedSessionBundle, ...]
    events: dict[str, Row]
    eval_end: date
    source_pin: str


def _replay_arm(root: Path, window: ReplayWindow, arm: Any, policy: Any) -> Row:
    """Execute one arm's actions, trading, tax funding, and terminal settlement."""
    run_mod = _run()
    root.mkdir(parents=True)
    path, journal_path = root / "caller.json", root / "journal.json"
    source_pin = window.source_pin
    state = ReplayState()
    manifest = {
        "version": 25,
        "cost_required": True,
        "wash_scope": policy.wash_scope,
        "events": [
            {k: v for k, v in event.items() if k != "stub"} for event in window.events.values()
        ],
    }
    initial = window.sessions[0].day
    opening = run_mod._opening(arm, policy, initial, source_pin)
    caller = DurableCaller.create(path, journal_path, journal, opening, manifest)
    result = caller.read()
    if any(event["inputs"]["issuer"] == "ric" for event in window.events.values()):
        result = caller.transact(
            "enable-conservative-ric",
            _command(source_pin, "enable_conservative_ric", day=initial.isoformat()),
        )
    marks = {initial: run_mod.CAPITAL}
    for index, (previous, session, signal, bundle) in enumerate(
        zip(
            window.sessions[:-1],
            window.sessions[1:],
            window.bundles[:-1],
            window.bundles[1:],
            strict=True,
        )
    ):
        day = session.day.isoformat()
        opens = {symbol: prices[0] for symbol, prices in bundle.prices.items()}
        funding = FundingContext(
            journal_path, result["head"], session.day, opens, policy.cost_per_share
        )
        commands = []
        if state.terminal_pending:
            # These later ex-dates have no exposure after the verified terminal sale.
            bundle = replace(
                bundle,
                splits=(),
                distributions=tuple(
                    row for row in bundle.distributions if row["record_kind"] == "receipt"
                ),
            )
        else:
            commands.extend(_open_actions(state, bundle, window.events, source_pin, funding))

        if previous.day.year != session.day.year:
            if commands:
                raise CaptureError(
                    f"v25 cannot combine year-turn funding and ex-date actions on {day}"
                )
            sales = funding.plan(state, state.liability)
            commands.append(
                _command(
                    source_pin,
                    "close_and_fund",
                    year=previous.day.year,
                    payment_date=day,
                    sales=sales,
                )
            )
            state.liability = 0.0
        # Same-session settlements may be learned after the opening fill.
        opening_cash = state.cash
        bundle, settlements = _settlements(
            state, bundle, source_pin, funding, policy, session.market_open
        )
        commands.extend(settlements)
        pending = any(not item.classified for item in state.distributions.values())
        if session.day < window.eval_end or index == 0:
            commands.extend(
                _rebalance(
                    state,
                    (previous, session),
                    signal,
                    bundle,
                    arm,
                    policy,
                    index == 0,
                    source_pin,
                    opening_cash,
                )
            )
        if session.day < window.eval_end:
            commands.append(
                _command(
                    source_pin,
                    "mark",
                    day=day,
                    prices={
                        symbol: bundle.prices[symbol][1]
                        for symbol, qty in state.shares.items()
                        if qty > 0
                    },
                )
            )
        elif session.day == window.eval_end or not pending:
            held = {symbol: qty for symbol, qty in state.shares.items() if qty > 0}
            kind = "begin_terminal" if pending else "terminal_liquidate"
            commands.append(
                _command(
                    source_pin,
                    kind,
                    day=day,
                    prices={symbol: bundle.prices[symbol][1] for symbol in held},
                    costs={symbol: qty * policy.cost_per_share for symbol, qty in held.items()},
                )
            )
            if pending:
                state.terminal_pending = True
                state.shares = dict.fromkeys(_run().SYMBOLS, 0.0)
                state.lots = {symbol: [] for symbol in _run().SYMBOLS}
            else:
                commands.append(_command(source_pin, "audit", day=day))
        if not commands:
            continue
        try:
            result = apply_c8_session_to_caller(caller, bundle, commands)
        except (CaptureError, journal.JournalBlocked) as exc:
            exc.add_note(f"Option A {root.parent.name}/{root.name}, session {day}")
            raise
        state.cash = result["cash"]
        if "mark" in result:
            marks[session.day] = result["mark"]["value"]
            state.liability = result["mark"]["tax_liability"]
        if "audit" in result:
            return _summarize_arm(state, result, DurableCaller(path, journal).read(), marks, arm)
        if session.day == window.eval_end:
            state.liability = result["scoring_mark"]["tax_liability"]
    outstanding = sorted(
        ident for ident, item in state.distributions.items() if not item.classified
    )
    raise CaptureError(f"Option A settlement evidence exhausted with pending events: {outstanding}")


def replay_option_a_window(
    work_root: Path,
    ledger_root: Path,
    *,
    ledger_pin: Row,
    eval_start: str,
    eval_end: str,
    arms: tuple[str, ...] = ARMS,
    policies: tuple[str, ...] = ("base",),
    unit_cost: float | None = None,
) -> Row:
    """Dry-run fresh-cash arms against one externally pinned capture without vendor access."""
    run_mod = _run()
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("Option A arms must be unique fresh-cash arm names")
    if (
        not policies
        or len(set(policies)) != len(policies)
        or set(policies) - run_mod.POLICY_SETTINGS.keys()
    ):
        raise ValueError("Option A policies must be unique supported policy names")
    if unit_cost is not None and (not isfinite(unit_cost) or unit_cost <= 0):
        raise ValueError("unit_cost must be positive and finite")
    end = date.fromisoformat(eval_end)
    records = verify_ledger(ledger_root, expected_pin=ledger_pin)
    _, captured_end = _market_bounds(records)
    sessions = run_mod.nyse_sessions(eval_start, eval_end)
    if captured_end > end:
        sessions = run_mod.nyse_sessions(eval_start, captured_end.isoformat())
    bundles = resolve_c8_session_bundles(
        ledger_root,
        expected_pin=ledger_pin,
        instruments=run_mod.SYMBOLS,
        sessions=[
            (session.day, datetime.combine(session.day, time(*SESSION_CUTOFF_HMS), MARKET_ZONE))
            for session in sessions
        ],
    )
    source_pin = f"c8-option-a:{ledger_pin['final_record_sha256']}"
    by_hash = {record["record_sha256"]: record for record in records}
    evaluated = [bundle for bundle in bundles[1:] if bundle.session_date <= end]
    actions = [
        row
        for bundle in evaluated
        for row in bundle.distributions
        if row["record_kind"] != "receipt"
    ]
    events = {
        row["event_id"]: _entitlement(ledger_root, by_hash, records, row, source_pin)
        for row in actions
    }
    if len(events) != len(actions):
        raise CaptureError("duplicate economic identities in the Option A evaluation window")
    window = ReplayWindow(sessions, bundles, events, end, source_pin)
    comparisons = {}
    for name in policies:
        policy = run_mod.Policy(**run_mod.POLICY_SETTINGS[name])
        if unit_cost is not None:
            policy = replace(policy, cost_per_share=unit_cost)
        ladder = {
            arm_name: _replay_arm(
                work_root / name / arm_name,
                window,
                run_mod.Arm(*run_mod.ARM_SETTINGS[arm_name]),
                policy,
            )
            for arm_name in dict.fromkeys((*arms, *BENCHMARKS))
        }
        for row in ladder.values():
            row["excess_vs_spy"] = row["net_return"] - ladder["spy"]["net_return"]
            row["gap_vs_static_125"] = row["net_return"] - ladder["static_125"]["net_return"]
        comparisons[name] = {arm: ladder[arm] for arm in arms}
    return {
        "ledger_pin": ledger_pin,
        "eval_start": eval_start,
        "eval_end": eval_end,
        "signal_session": sessions[0].day.isoformat(),
        "event_counts": {
            "sessions": len(evaluated),
            "splits": sum(len(bundle.splits) for bundle in evaluated),
            "distributions": len(events),
            "year_turns": sum(
                left.day.year != right.day.year
                for left, right in zip(sessions, sessions[1:])
                if right.day <= end
            ),
        },
        "checks": {
            "reopened_journals": True,
            "wealth_bridge": True,
            "conservative_settlements": any(
                row["conservative_settlements"]
                for policy in comparisons.values()
                for row in policy.values()
            ),
        },
        "comparisons": comparisons,
    }


def _historical_market_ledger(
    source: Path, dest: Path, expected_pin: Row, records: list[Row]
) -> tuple[Row, int]:
    """Re-clock downloaded market data for a clearly labeled retrospective pilot copy."""
    _copy_ledger(source, dest, records)
    ex_dates = {
        (row["instrument"], row["source_id"]): date.fromisoformat(
            json.loads(_verified_blob(dest, row))["ex_dividend_date"]
        )
        for row in records
        if row["record_kind"] == "distribution"
    }
    rebased = 0
    replay_records = []
    previous = "0" * 64
    with (dest / "observations.jsonl").open("wb") as stream:
        for row in records:
            kind = row["record_kind"]
            day = None
            if kind in {"price", "action_coverage"}:
                day = date.fromisoformat(row["source_id"].rsplit(":", 1)[-1])
            elif kind == "payable":
                payable_id = json.loads(_verified_blob(dest, row)).get("event_id", row["source_id"])
                day = ex_dates.get((row["instrument"], payable_id))
            elif kind in {"distribution", "split"}:
                day = date.fromisoformat(json.loads(_verified_blob(dest, row))["effective_date"])
            record = {key: value for key, value in row.items() if key != "record_sha256"}
            record["previous_record_sha256"] = previous
            if day is not None:
                replay_clock = _market_time(day).astimezone(timezone.utc)
                if datetime.fromisoformat(record["observed_at_utc"]) > replay_clock:
                    # Published revisions are separate evidence and retain their actual clocks.
                    if record["published_at_utc"] is None:
                        record["observed_at_utc"] = replay_clock.isoformat()
                        rebased += 1
            previous = hashlib.sha256(_canonical(record)).hexdigest()
            record["record_sha256"] = previous
            stream.write(_canonical(record) + b"\n")
            replay_records.append(record)
    pin = ledger_pin(replay_records)
    verify_ledger(dest, expected_pin=pin)
    if rebased == 0 and pin != expected_pin:
        raise CaptureError("unchanged historical observation times must preserve the capture pin")
    return pin, rebased


def _capture(
    root: Path, start: date, end: date, client: MassiveBasicClient, expected_pin: Row | None
) -> tuple[Row, Row, datetime]:
    """Fetch each Option A input once, reconcile both vendors, then retain the capture."""
    symbols = _run().SYMBOLS
    bars = {symbol: client.fetch_daily_bars(symbol, start, end) for symbol in symbols}
    dividends = {
        symbol: client.fetch_dividends(symbol, ex_date_gte=start, ex_date_lte=end)
        for symbol in symbols
    }
    splits = {symbol: client.fetch_splits(symbol) for symbol in symbols}
    ssga = parse_ssga_spy_distributions_xlsx(fetch_ssga_workbook())
    proshares = [
        row
        for year in range(start.year, end.year + 1)
        for row in parse_proshares_sso_distributions_json(fetch_proshares_distributions(year))
    ]
    issuer_splits = parse_proshares_sso_splits_csv(fetch_proshares_splits())
    reconciliation = reconcile_option_a_window(
        start=start,
        end=end,
        bars_by_ticker=bars,
        dividends_by_ticker=dividends,
        splits_by_ticker=splits,
        ssga_distributions=ssga,
        proshares_distributions=proshares,
        proshares_splits=issuer_splits,
        strict=True,
    )
    observed_at = datetime.now(timezone.utc)
    capture = capture_option_a_window(
        root,
        start=start,
        end=end,
        bars_by_ticker=bars,
        dividends_by_ticker=dividends,
        splits_by_ticker=splits,
        observed_at=observed_at,
        expected_pin=expected_pin,
        issuer_distributions={"SPY": ssga, "SSO": proshares},
        issuer_splits=issuer_splits,
    )
    return capture["ledger_pin"], reconciliation, observed_at


def _clean_window(root: Path, records: list[Row], start: str, end: str) -> tuple[str, str]:
    """Choose the latest distribution-free subwindow for a receipt-free smoke replay."""
    ex_dates = {
        json.loads(_verified_blob(root, row))["ex_dividend_date"]
        for row in records
        if row["record_kind"] == "distribution"
    }
    days = [session.day.isoformat() for session in _run().nyse_sessions(start, end)[1:]]
    clean = []
    for day in reversed(days):
        if day in ex_dates:
            if clean:
                break
        else:
            clean.append(day)
    if not clean:
        raise CaptureError("no distribution-free Option A smoke window in the requested dates")
    return clean[-1], clean[0]


def _cli_replay(
    work: Path, source: Path, pin: Row, options: argparse.Namespace, observed_at: datetime
) -> tuple[Row, Row | None, int]:
    """Run a smoke window and, when requested, a separate conservative lifecycle replay."""
    records = verify_ledger(source, expected_pin=pin)
    first, last = _market_bounds(records)
    run_mod = _run()
    sessions = run_mod.nyse_sessions(first.isoformat(), last.isoformat())
    if len(sessions) < 3:
        raise CaptureError("dry-run requires at least one signal and one evaluation session")
    start = options.dry_run_start or (
        options.start.isoformat()
        if options.mode == "dry-run" and options.start
        else sessions[2].day.isoformat()
    )
    end = options.dry_run_end or (
        options.end.isoformat() if options.mode == "dry-run" and options.end else last.isoformat()
    )
    if run_mod.nyse_sessions(start, end)[0].day < first:
        raise CaptureError("Option A evaluation requires a captured prior NYSE signal session")
    source_pin = pin
    rebased = 0
    if options.mode == "capture-and-dry-run" or options.historical_market_clock:
        clock_ledger = work / "historical-market-ledger"
        pin, rebased = _historical_market_ledger(source, clock_ledger, source_pin, records)
        source = clock_ledger

    clean_bounds = (start, end)
    conservative = None
    if options.dry_run_with_conservative_settlements or options.mode == "capture-and-dry-run":
        clean_bounds = _clean_window(source, records, start, end)
    if options.dry_run_with_conservative_settlements:
        dry_ledger = work / "conservative-ledger"
        dry_pin = build_conservative_dry_run_ledger(
            source,
            dry_ledger,
            expected_pin=pin,
            start=date.fromisoformat(start),
            end=date.fromisoformat(end),
            observed_at=observed_at,
        )
        conservative = replay_option_a_window(
            work / "conservative",
            dry_ledger,
            ledger_pin=dry_pin,
            eval_start=start,
            eval_end=end,
        )
    live = replay_option_a_window(
        work / "clean",
        source,
        ledger_pin=pin,
        eval_start=clean_bounds[0],
        eval_end=clean_bounds[1],
    )
    return live, conservative, rebased


def main(argv: list[str] | None = None) -> int:
    """Capture authenticated Option A data or publish a quote-free dry-run summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("capture", "dry-run", "capture-and-dry-run"), required=True
    )
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument(
        "--ledger-pin", type=Path, help="previous pilot summary or external pin JSON"
    )
    parser.add_argument("--start", type=date.fromisoformat, help="first captured session")
    parser.add_argument("--end", type=date.fromisoformat, help="last captured session")
    parser.add_argument("--dry-run-start", help="first evaluated session after a captured signal")
    parser.add_argument("--dry-run-end", help="last evaluated session")
    parser.add_argument(
        "--historical-market-clock",
        action="store_true",
        help="use a disposable clock for retrospective market snapshots in dry-run mode",
    )
    parser.add_argument(
        "--dry-run-with-conservative-settlements",
        action="store_true",
        help="replay the full requested window with disposable, explicitly simulated settlements",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--env-file", type=Path, default=Path(".env"), help="capture-only key source"
    )
    args = parser.parse_args(argv)
    reconciliation = None
    observed = datetime.now(timezone.utc)
    pin = None
    pin_source = "self_derived"
    if args.ledger_pin is not None:
        supplied = json.loads(args.ledger_pin.read_bytes())
        pin = supplied.get("ledger_pin", supplied)
        pin_source = "supplied"
    if args.mode != "dry-run":
        if not args.start or not args.end or args.start > args.end:
            parser.error("capture requires --start and --end in chronological order")
        key = os.environ.get("MASSIVE_API_KEY") or dotenv_values(
            args.env_file, interpolate=False
        ).get("MASSIVE_API_KEY")
        if not key:
            parser.error("capture requires MASSIVE_API_KEY")
        pin, reconciliation, observed = _capture(
            args.ledger_root,
            args.start,
            args.end,
            MassiveBasicClient(key),
            pin,
        )
        pin_source = "captured"
    elif pin is None:
        pin = ledger_pin(_verify_ledger(args.ledger_root))

    with TemporaryDirectory(prefix="c8-option-a-pilot-") as work:
        live, conservative, rebased = (None, None, 0)
        if args.mode != "capture":
            live, conservative, rebased = _cli_replay(
                Path(work), args.ledger_root, pin, args, observed
            )
    write_json(
        args.out,
        {
            "study": "sso-allocation-review",
            "kind": "pre_registration_option_a_pilot",
            "ledger_pin": pin,
            "reconciliation": reconciliation,
            "live_clean_window": live,
            "conservative_split_dividend_dry_run": conservative,
            "provenance": {
                **binding(ROOT),
                "pin_source": pin_source,
                "observed_at": observed.isoformat(),
                "historical_market_records_reclocked": rebased,
                "code_sha256": {
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (
                        Path(__file__).resolve(),
                        Path(_run().__file__).resolve(),
                        Path(_metrics().__file__).resolve(),
                        ROOT / "src/ggTrader/lab/etf_provider_adapter.py",
                        ROOT / "src/ggTrader/lab/massive_c8_client.py",
                        ROOT / "src/ggTrader/lab/research_accounting.py",
                        ROOT / "src/ggTrader/lab/research_accounting_journal.py",
                    )
                },
            },
        },
        strict=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
