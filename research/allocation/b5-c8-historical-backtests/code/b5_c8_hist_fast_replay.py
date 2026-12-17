"""In-memory O(N) ResearchAccounting v26 historical replay for C8 (SPY/SSO) and B5 (SPY/BIL)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from bisect import bisect_left, insort
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction
from functools import lru_cache
from math import ceil, fsum, isclose, isfinite
from pathlib import Path
from statistics import mean
from sys import float_info
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from numpy.lib.stride_tricks import sliding_window_view

from ggTrader.engine import stats
from ggTrader.lab.etf_capture import (
    CaptureError,
    _verify_ledger,
    decision_available_at,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.research_accounting import (
    ResearchAccounting,
    _check_cost_cash,
    _check_cost_precision,
    _check_share_totals,
    _check_tax_totals,
)
from ggTrader.lab.research_tax_lots_v1 import (
    PAYMENT_TOLERANCE,
    REL_TOL,
    TaxLotBook,
    TaxParams,
)
from ggTrader.utils.study import bootstrap

ROOT = bootstrap(__file__)

from b5_c8_hist_ledger import (  # noqa: E402
    DEFAULT_ISSUERS,
    HistoricalBar,
    HistoricalDividend,
    HistoricalSplit,
)

MODE_LABEL = "in_memory_research_accounting_v26"
MARKET_ZONE = ZoneInfo("America/New_York")
AMENDED_DECISION_TIME = time(20, 30)
FALLBACK_DECISION_TIME = time(9, 0)
MORNING_ACTION_TIME = time(8, 45)
TRADING_DAYS_PER_YEAR = 252.0

# C8 constants matching sso-allocation-review contracts.
C8_SYMBOLS: tuple[str, str] = ("SPY", "SSO")
C8_DEFAULT_ARMS: tuple[str, ...] = ("spy", "70_30", "85_15", "static_125", "static_150", "sso")
C8_BENCHMARKS: tuple[str, ...] = ("spy", "static_125")
C8_CASH_BUFFER = 1e-8
C8_STUB = "conservative_unqualified_dry_run_stub"
C8_ARM_SPECS: dict[str, tuple[float, tuple[float, float] | None]] = {
    "spy": (0.0, None),
    "70_30": (0.30, (0.22, 0.38)),
    "85_15": (0.15, (0.07, 0.23)),
    "static_125": (0.25, (0.17, 0.33)),
    "static_150": (0.50, (0.40, 0.60)),
    "sso": (1.0, None),
}

# B5 constants matching b5-volatility-overlay contracts.
B5_PAIR: tuple[str, str] = ("SPY", "BIL")
B5_ARMS: tuple[str, ...] = ("overlay", "monthly_75_25", "spy_buy_hold")
B5_TAX_RATES: dict[str, float] = {"st_rate": 0.37, "lt_rate": 0.20}
B5_RETURN_COUNT = 21
B5_MIN_ESTIMATES = 252
B5_SESSIONS_PER_YEAR = 252
B5_COST_RATE = Decimal("0.0005")
B5_SELL_FACTOR = (Decimal(1) - B5_COST_RATE) ** 2
B5_BUY_FACTOR = (Decimal(1) + B5_COST_RATE) ** 2
B5_RESERVE_RATE = Decimal("0.005")
B5_QUALIFIED_HOLDING_DAYS = 60
_B5_EXACT = Context(prec=128, traps=[DivisionByZero, Inexact, InvalidOperation, Overflow])

Row = dict[str, Any]


@dataclass(frozen=True)
class _IndexedPrice:
    """One verified raw open/close session bar and its decision availability timestamp."""

    open_price: float
    close_price: float
    available_at: datetime


@dataclass(frozen=True)
class _IndexedSplit:
    """One verified corporate share split event."""

    event_id: str
    symbol: str
    effective_date: date
    ratio: float
    available_at: datetime
    cash_in_lieu: bool = False


@dataclass(frozen=True)
class _IndexedDistribution:
    """One verified distribution entitlement and optional cross-year RIC metadata."""

    event_id: str
    symbol: str
    ex_date: date
    pay_date: date
    per_share: float
    issuer_name: str
    accounting_issuer: str
    ric_facts: dict[str, str] | None
    available_at: datetime


@dataclass(frozen=True)
class _IndexedReceipt:
    """One verified cash receipt observation for a distribution event."""

    event_id: str
    symbol: str
    actual_date: date
    receipt_id: str
    revision: str
    available_at: datetime
    observed_per_share: float | None = None
    observed_amount: float | None = None
    is_stub: bool = False


@dataclass(frozen=True)
class _IndexedClassification:
    """One verified tax-character classification observation for a distribution event."""

    event_id: str
    symbol: str
    source: str
    revision: str
    tax_year: int
    character: str | None
    classification: dict[str, Any] | None
    available_at: datetime
    is_stub: bool = False


@dataclass(frozen=True)
class IndexedHistoricalTape:
    """Single-pass O(N) indexed market prices, actions, and settlements for replay."""

    instruments: tuple[str, ...]
    ledger_pin: dict[str, Any]
    source_pin: str
    sessions: tuple[date, ...]
    prices: dict[tuple[str, date], list[_IndexedPrice]]
    splits_by_day: dict[date, tuple[_IndexedSplit, ...]]
    distributions_by_day: dict[date, tuple[_IndexedDistribution, ...]]
    distributions_by_id: dict[str, _IndexedDistribution]
    receipts_by_id: dict[str, tuple[_IndexedReceipt, ...]]
    classifications_by_id: dict[str, tuple[_IndexedClassification, ...]]


class _FastResearchAccounting(ResearchAccounting):
    """In-memory v26 ResearchAccounting with O(1) structural staging and C8 split support."""

    def __init__(
        self,
        cash: float,
        source_pin: str,
        *,
        tax_params: TaxParams,
        allow_fractional_splits: bool = False,
    ) -> None:
        super().__init__(cash, source_pin, tax_params=tax_params)
        self._manifest_version = 26
        self._allow_fractional_splits = allow_fractional_splits

    def _staged(self, day: date) -> TaxLotBook:
        """Clone book containers without deep-copying immutable frozen LedgerEvent chains."""
        src = self._book
        book = TaxLotBook.__new__(TaxLotBook)
        book.params = src.params
        book.cash = src.cash
        book._lots = [replace(lot) for lot in src._lots]
        book._sales = [replace(sale) for sale in src._sales]
        book._income = list(src._income)
        book._events = list(src._events)
        book._next_lot = src._next_lot
        book._original_assessments = dict(src._original_assessments)
        book._assessments = dict(src._assessments)
        book._assessment_seqs = dict(src._assessment_seqs)
        book._paid = src._paid
        if not book._events:
            book._append(
                "opening_cash",
                pd.Timestamp(day),
                {
                    "cash": book.cash,
                    "source": self._source_pin,
                    "tax_params": {
                        "st_rate": book.params.st_rate,
                        "lt_rate": book.params.lt_rate,
                    },
                },
            )
        return book

    def split(self, symbol: str, ratio: float, day: str, source_pin: str) -> None:
        """Apply v26 split rules, optionally permitting C8's continuous fractional shares."""
        if not self._allow_fractional_splits:
            super().split(symbol, ratio, day, source_pin)
            return
        parsed = self._check(day, source_pin)
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
            raise ValueError("Invalid split symbol")
        if any(
            item["symbol"] == symbol and item["ex_date"] == parsed
            for item in self._distributions.values()
        ):
            raise ValueError("Same-day split and dividend are unsupported")
        if any(
            event.kind == "split"
            and event.date.date() == parsed
            and event.payload["symbol"] == symbol
            for event in self._book.events
        ):
            raise ValueError("Duplicate split for symbol and session")
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            raise ValueError("Invalid split ratio")
        book = self._staged(parsed)
        book.split(symbol, ratio, pd.Timestamp(parsed))
        _check_share_totals(book)
        if any(lot.qty <= 0 for lot in book._lots):
            raise ValueError("Split would underflow a holding")
        if any(
            old.per_share > 0 and new.per_share == 0
            for old, new in zip(self._book._lots, book._lots, strict=True)
        ):
            raise ValueError("Split would underflow per-share basis")
        if any(
            old.remaining > 0 and new.remaining == 0
            for old, new in zip(self._book._sales, book._sales, strict=True)
        ):
            raise ValueError("Split would underflow an unresolved sale")
        if any(
            not math.isfinite(value)
            for lot in book._lots
            for value in (lot.qty, lot.per_share, lot.qty * lot.per_share)
        ) or any(not math.isfinite(sale.remaining) for sale in book._sales):
            raise ValueError("Split would produce nonfinite account state")
        self._book, self._date = book, parsed

    def terminal_liquidate(
        self,
        prices: dict[str, float],
        day: str,
        source_pin: str,
        *,
        costs: dict[str, float] | None = None,
    ) -> float:
        """Liquidate all positions, allowing 1e-12 IEEE-754 dust on 20y fractional C8 lots."""
        if not self._allow_fractional_splits:
            return super().terminal_liquidate(prices, day, source_pin, costs=costs)
        try:
            return super().terminal_liquidate(prices, day, source_pin, costs=costs)
        except ValueError as exc:
            if "Terminal sale underfill is unsupported" not in str(exc):
                raise
        parsed = self._check(day, source_pin, settlement=True)
        symbols = {lot.symbol for lot in self._book._lots}
        book = self._staged(parsed)
        for symbol in sorted(symbols):
            sym_lots = [lot for lot in book._lots if lot.symbol == symbol]
            quantity = sum(lot.qty for lot in sym_lots)
            price = prices[symbol]
            cost = costs[symbol] if costs is not None else 0.0
            gross = quantity * price
            if costs is not None:
                price = (gross - cost) / quantity
                _check_cost_precision(quantity, prices[symbol], cost, price, "sell")
            cash_before = book.cash
            sales = book.sell(symbol, quantity, price, pd.Timestamp(parsed))
            if costs is not None:
                _check_cost_cash(cash_before, book.cash, quantity, prices[symbol], cost, "sell")
                book._append(
                    "execution_cost",
                    pd.Timestamp(parsed),
                    {
                        "side": "sell",
                        "symbol": symbol,
                        "qty": quantity,
                        "gross": gross,
                        "cost": cost,
                    },
                )
            sold_qty = sum(sale.qty for sale in sales)
            if not math.isclose(sold_qty, quantity, rel_tol=REL_TOL, abs_tol=1e-12):
                raise ValueError("Terminal sale underfill is unsupported")
            # Clear IEEE-754 residual below REL_TOL left in TaxLotBook.sell after full exit.
            book._lots = [
                lot
                for lot in book._lots
                if not (lot.symbol == symbol and lot.qty <= REL_TOL * quantity)
            ]
        _check_tax_totals(book)
        book.year_end(parsed.year, pd.Timestamp(parsed))
        _check_tax_totals(book)
        book.pay_tax(book.unpaid_tax, pd.Timestamp(parsed))
        if not math.isfinite(book.cash):
            raise ValueError("Nonfinite terminal cash")
        self._book, self._date, self._closed = book, parsed, True
        if self._terminal_sale_date is None:
            self._terminal_sale_date = parsed
        return book.cash


@lru_cache(maxsize=1)
def _nyse_calendar() -> mcal.MarketCalendar:
    """Return the cached NYSE calendar instance."""
    return mcal.get_calendar("NYSE")


@lru_cache(maxsize=64)
def _nyse_year_schedule(year: int) -> tuple[tuple[date, time], ...]:
    """Return ordered (session_date, market_close_et) pairs for one calendar year."""
    schedule = _nyse_calendar().schedule(start_date=f"{year}-01-01", end_date=f"{year}-12-31")
    if schedule.empty:
        return ()
    closes_et = schedule["market_close"].dt.tz_convert(MARKET_ZONE)
    return tuple(
        (ts.date(), close_dt.time()) for ts, close_dt in zip(schedule.index, closes_et, strict=True)
    )


@lru_cache(maxsize=64)
def _nyse_year_map(year: int) -> dict[date, time]:
    """Return a date-to-close-time lookup for one NYSE calendar year."""
    return dict(_nyse_year_schedule(year))


def _nyse_close_time(session: date) -> time:
    """Return the scheduled NYSE market close time in America/New_York."""
    close_time = _nyse_year_map(session.year).get(session)
    if close_time is None:
        raise ValueError(f"{session} is not an NYSE trading session")
    return close_time


def _nyse_sessions_between(start: date, end: date) -> tuple[date, ...]:
    """Return consecutive NYSE session dates from start through end inclusive."""
    if end < start:
        return ()
    return tuple(
        session
        for year in range(start.year, end.year + 1)
        for session, _ in _nyse_year_schedule(year)
        if start <= session <= end
    )


def _next_nyse_session(session: date) -> date:
    """Return the next consecutive NYSE trading session strictly after session."""
    year_sessions = [day for day, _ in _nyse_year_schedule(session.year)]
    try:
        idx = year_sessions.index(session)
    except ValueError as exc:
        raise ValueError(f"{session} is not an NYSE trading session") from exc
    if idx + 1 < len(year_sessions):
        return year_sessions[idx + 1]
    next_year = _nyse_year_schedule(session.year + 1)
    if not next_year:
        raise ValueError(f"No NYSE session available after {session}")
    return next_year[0][0]


def _prior_nyse_session(session: date) -> date:
    """Return the consecutive NYSE trading session strictly preceding session."""
    days = _nyse_sessions_between(session - timedelta(days=14), session - timedelta(days=1))
    if not days:
        raise ValueError(f"No NYSE session available before {session}")
    return days[-1]


def _at_et(day: date, clock: time) -> datetime:
    """Combine a calendar date with an Eastern wall-clock time."""
    return datetime.combine(day, clock, MARKET_ZONE)


def _to_date(value: date | str) -> date:
    """Normalize an ISO string or date into a calendar date."""
    if isinstance(value, datetime):
        return value.date()
    return date.fromisoformat(value) if isinstance(value, str) else value


def _decimal(value: int | float | Decimal) -> Decimal:
    """Convert numeric inputs cleanly via exact string representation."""
    return Decimal(str(value))


def _unwrap_pin(pin: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Accept either a flat ledger pin or a sidecar dict containing a ledger_pin key."""
    if pin is None:
        return None
    inner = pin.get("ledger_pin", pin)
    return dict(inner) if isinstance(inner, Mapping) else dict(pin)


def _after_tax_mark(owner: ResearchAccounting, day: date, gross: float) -> dict[str, Any]:
    """Compute after-tax mark matching research_accounting_journal._after_tax_mark."""
    years = owner._book._taxes({day.year: (0.0, 0.0)})
    liability = sum(result.total for result in years.values()) - owner._book._paid
    if not isfinite(liability) or liability < -PAYMENT_TOLERANCE:
        raise ValueError("Invalid modeled tax liability")
    if liability < 0.0:
        liability = 0.0
    net_val = gross - liability
    if not isfinite(net_val):
        raise ValueError("Invalid modeled tax liability")
    return {
        "day": day.isoformat(),
        "gross_value": gross,
        "tax_liability": liability,
        "value": net_val,
    }


def _unpaid_tax(owner: ResearchAccounting) -> float:
    """Return unpaid tax above PAYMENT_TOLERANCE or exact zero."""
    unpaid = owner._book.unpaid_tax
    return unpaid if unpaid > PAYMENT_TOLERANCE else 0.0


def _pending_distributions(owner: ResearchAccounting) -> bool:
    """Return True if any entitled distribution has not yet been classified."""
    return any(not item["classified"] for item in owner._distributions.values())


def _cagr_from_total_return(net_return: float, sessions: int) -> float | None:
    """Annualize total return over 252 trading sessions per year."""
    if sessions <= 0 or 1.0 + net_return <= 0.0:
        return None
    return float((1.0 + net_return) ** (TRADING_DAYS_PER_YEAR / sessions) - 1.0)


def _ric_dates(
    ex_date: date,
    pay_date: date,
    record_date: date | None,
    declaration_date: date | None,
    available_at: datetime,
    *,
    earliest_cash_date: date | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Derive v26 accounting issuer type and cross-year RIC facts."""
    if pay_date.year == ex_date.year:
        return "ric_in_year", None
    if pay_date.year != ex_date.year + 1 or pay_date.month != 1:
        raise CaptureError(f"Unsupported cross-year payable date {pay_date} for ex-date {ex_date}")
    rec_day = min(record_date or ex_date, ex_date)
    if (
        declaration_date is not None
        and declaration_date.year == ex_date.year
        and declaration_date.month in (10, 11, 12)
        and declaration_date <= rec_day
    ):
        decl_day = declaration_date
    else:
        decl_day = max(date(ex_date.year, 10, 1), min(ex_date, rec_day) - timedelta(days=1))
    avail_day = available_at.astimezone(MARKET_ZONE).date()
    known_day = min(ex_date, max(decl_day, avail_day))
    earliest = earliest_cash_date or pay_date
    if earliest < ex_date or earliest > pay_date:
        earliest = pay_date
    return (
        "ric",
        {
            "declaration": decl_day.isoformat(),
            "record": rec_day.isoformat(),
            "known_date": known_day.isoformat(),
            "earliest_cash_date": earliest.isoformat(),
        },
    )


def index_verified_ledger(
    ledger_root: Path,
    *,
    instruments: tuple[str, ...],
    pin: Mapping[str, Any] | None = None,
    source_pin_prefix: str = "fast-replay",
) -> IndexedHistoricalTape:
    """Verify a hash-chained capture ledger once and index all records in O(N) time."""
    expected_pin = _unwrap_pin(pin)
    if expected_pin is not None:
        records = verify_ledger(ledger_root, expected_pin=expected_pin)
        resolved_pin = expected_pin
    else:
        records = _verify_ledger(ledger_root)
        if not records:
            raise CaptureError(f"Ledger is empty or missing: {ledger_root}")
        resolved_pin = ledger_pin(records)

    allowed = set(instruments)
    issuers = {sym: DEFAULT_ISSUERS[sym] for sym in instruments}
    blob_cache: dict[str, dict[str, Any]] = {}

    def _read_blob(record: Row) -> dict[str, Any]:
        digest = record["raw_sha256"]
        cached = blob_cache.get(digest)
        if cached is not None:
            return cached
        raw_bytes = (ledger_root / record["raw_blob"]).read_bytes()
        parsed = json.loads(raw_bytes)
        if not isinstance(parsed, dict):
            raise CaptureError(f"Expected JSON object in blob {digest}")
        blob_cache[digest] = parsed
        return parsed

    prices: dict[tuple[str, date], list[_IndexedPrice]] = defaultdict(list)
    splits_raw: dict[tuple[str, str], _IndexedSplit] = {}
    dist_raw: dict[tuple[str, str], tuple[dict[str, Any], datetime]] = {}
    payables: dict[tuple[str, str], tuple[dict[str, Any], datetime]] = {}
    declarations: dict[tuple[str, str], tuple[date, datetime, bool]] = {}
    receipts: dict[str, list[_IndexedReceipt]] = defaultdict(list)
    classifications: dict[str, list[_IndexedClassification]] = defaultdict(list)

    for record in records:
        symbol = record["instrument"]
        if symbol not in allowed:
            continue
        kind = record["record_kind"]
        source = record["source"]
        issuer = issuers[symbol]
        avail = decision_available_at(record, prospective=True)

        if kind == "price" and source == "massive":
            blob = _read_blob(record)
            session_day = date.fromisoformat(str(blob.get("session_date") or record["source_id"]))
            prices[(symbol, session_day)].append(
                _IndexedPrice(
                    open_price=float(blob["o"]),
                    close_price=float(blob["c"]),
                    available_at=avail,
                )
            )
        elif kind == "split" and source == "massive":
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            eff_day = date.fromisoformat(str(blob.get("effective_date") or blob["execution_date"]))
            ratio = (
                float(blob["ratio"])
                if "ratio" in blob
                else float(blob["split_to"]) / float(blob["split_from"])
            )
            splits_raw[(symbol, ident)] = _IndexedSplit(
                event_id=ident,
                symbol=symbol,
                effective_date=eff_day,
                ratio=ratio,
                available_at=avail,
                cash_in_lieu=bool(blob.get("cash_in_lieu", False)),
            )
        elif kind == "distribution" and source == "massive":
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            dist_raw[(symbol, ident)] = (blob, avail)
        elif kind == "payable" and source in ("massive", issuer):
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            payables[(symbol, ident)] = (blob, avail)
        elif kind == "declaration" and source in ("massive", issuer, C8_STUB):
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            decl_text = blob.get("declaration_date")
            if isinstance(decl_text, str) and decl_text.strip():
                is_stub = source == C8_STUB or blob.get("evidence_kind") == C8_STUB
                prev = declarations.get((symbol, ident))
                cand = (date.fromisoformat(decl_text), avail, is_stub)
                if prev is None or (int(is_stub), -avail.timestamp()) < (
                    int(prev[2]),
                    -prev[1].timestamp(),
                ):
                    declarations[(symbol, ident)] = cand
        elif kind == "receipt" and source in ("massive", issuer):
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            actual_str = blob.get("actual_date") or blob.get("pay_date")
            if actual_str is None:
                raise CaptureError(f"Receipt missing actual_date for {ident}")
            receipts[ident].append(
                _IndexedReceipt(
                    event_id=ident,
                    symbol=symbol,
                    actual_date=date.fromisoformat(str(actual_str)),
                    receipt_id=str(blob.get("receipt_id") or f"receipt:{ident}"),
                    revision=str(blob.get("revision") or "historical_modeled"),
                    available_at=avail,
                    observed_per_share=(
                        float(blob["observed_per_share"]) if "observed_per_share" in blob else None
                    ),
                    observed_amount=(
                        float(blob["observed_amount"]) if "observed_amount" in blob else None
                    ),
                    is_stub=blob.get("evidence_kind") == C8_STUB,
                )
            )
        elif kind == "classification" and source == issuer:
            blob = _read_blob(record)
            ident = str(blob.get("event_id") or record["source_id"])
            cls_facts = blob.get("classification")
            classifications[ident].append(
                _IndexedClassification(
                    event_id=ident,
                    symbol=symbol,
                    source=str(blob.get("source") or source),
                    revision=str(blob.get("revision") or "historical_modeled"),
                    tax_year=int(blob["tax_year"]),
                    character=blob.get("character"),
                    classification=dict(cls_facts) if isinstance(cls_facts, dict) else None,
                    available_at=avail,
                    is_stub=blob.get("evidence_kind") == C8_STUB,
                )
            )

    for rows in prices.values():
        rows.sort(key=lambda item: item.available_at)

    common_days: set[date] | None = None
    for sym in instruments:
        sym_days = {day for (s, day) in prices if s == sym}
        common_days = sym_days if common_days is None else common_days & sym_days
    if not common_days:
        raise CaptureError(f"No common price sessions for {instruments} in {ledger_root}")
    sorted_sessions = tuple(sorted(common_days))

    splits_by_day_mut: dict[date, list[_IndexedSplit]] = defaultdict(list)
    for split in sorted(
        splits_raw.values(), key=lambda item: (item.effective_date, item.symbol, item.event_id)
    ):
        splits_by_day_mut[split.effective_date].append(split)

    dists_by_day_mut: dict[date, list[_IndexedDistribution]] = defaultdict(list)
    dists_by_id: dict[str, _IndexedDistribution] = {}
    for (symbol, ident), (blob, dist_avail) in sorted(
        dist_raw.items(),
        key=lambda item: (
            str(item[1][0].get("ex_dividend_date") or item[1][0]["effective_date"]),
            item[0][0],
            item[0][1],
        ),
    ):
        ex_day = date.fromisoformat(str(blob.get("ex_dividend_date") or blob["effective_date"]))
        pay_entry = payables.get((symbol, ident))
        pay_blob = pay_entry[0] if pay_entry is not None else {}
        pay_raw = blob.get("pay_date") or pay_blob.get("pay_date")
        if not pay_raw:
            raise CaptureError(f"Distribution {ident} missing pay_date")
        pay_day = date.fromisoformat(str(pay_raw))
        rec_raw = blob.get("record_date") or pay_blob.get("record_date")
        rec_day = date.fromisoformat(str(rec_raw)) if rec_raw else None
        decl_entry = declarations.get((symbol, ident))
        if decl_entry is not None:
            decl_day: date | None = decl_entry[0]
        else:
            decl_raw = pay_blob.get("declaration_date") or blob.get("declaration_date")
            decl_day = date.fromisoformat(str(decl_raw)) if decl_raw else None
        earliest_raw = blob.get("earliest_cash_date") or pay_blob.get("earliest_cash_date")
        earliest_day = date.fromisoformat(str(earliest_raw)) if earliest_raw else None
        avail = dist_avail
        if pay_entry is not None and (
            blob.get("pay_date") is None or blob.get("record_date") is None
        ):
            avail = max(avail, pay_entry[1])
        accounting_issuer, ric_facts = _ric_dates(
            ex_day,
            pay_day,
            rec_day,
            decl_day,
            avail,
            earliest_cash_date=earliest_day,
        )
        per_share = float(blob.get("cash_amount", blob["amount"]))
        indexed_dist = _IndexedDistribution(
            event_id=ident,
            symbol=symbol,
            ex_date=ex_day,
            pay_date=pay_day,
            per_share=per_share,
            issuer_name=issuers[symbol],
            accounting_issuer=accounting_issuer,
            ric_facts=ric_facts,
            available_at=avail,
        )
        dists_by_day_mut[ex_day].append(indexed_dist)
        dists_by_id[ident] = indexed_dist

    receipts_by_id = {
        ident: tuple(sorted(items, key=lambda item: item.available_at))
        for ident, items in receipts.items()
    }
    classifications_by_id = {
        ident: tuple(sorted(items, key=lambda item: item.available_at))
        for ident, items in classifications.items()
    }

    source_pin = f"{source_pin_prefix}:{resolved_pin['final_record_sha256']}"
    return IndexedHistoricalTape(
        instruments=instruments,
        ledger_pin=resolved_pin,
        source_pin=source_pin,
        sessions=sorted_sessions,
        prices=dict(prices),
        splits_by_day={day: tuple(items) for day, items in splits_by_day_mut.items()},
        distributions_by_day={day: tuple(items) for day, items in dists_by_day_mut.items()},
        distributions_by_id=dists_by_id,
        receipts_by_id=receipts_by_id,
        classifications_by_id=classifications_by_id,
    )


def index_historical_series(
    *,
    prices: Mapping[str, Sequence[HistoricalBar]],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
    splits: Mapping[str, Sequence[HistoricalSplit]],
    instruments: tuple[str, ...],
    include_settlements: bool = True,
    source_pin: str = "in-memory-historical-series",
) -> IndexedHistoricalTape:
    """Index raw HistoricalBar/HistoricalDividend/HistoricalSplit sequences directly in O(N)."""
    issuers = {sym: DEFAULT_ISSUERS[sym] for sym in instruments}
    price_map: dict[tuple[str, date], list[_IndexedPrice]] = {}
    day_sets: list[set[date]] = []
    for sym in instruments:
        bars = prices.get(sym, ())
        if not bars:
            raise ValueError(f"Missing bars for {sym}")
        sym_days: set[date] = set()
        for bar in bars:
            avail = _at_et(bar.session_date, AMENDED_DECISION_TIME).astimezone(UTC)
            price_map[(sym, bar.session_date)] = [
                _IndexedPrice(float(bar.open_price), float(bar.close_price), avail)
            ]
            sym_days.add(bar.session_date)
        day_sets.append(sym_days)
    common = set.intersection(*day_sets)
    if not common:
        raise ValueError(f"No common sessions for {instruments}")
    sorted_sessions = tuple(sorted(common))
    first_session, last_session = sorted_sessions[0], sorted_sessions[-1]

    splits_by_day_mut: dict[date, list[_IndexedSplit]] = defaultdict(list)
    for sym in instruments:
        for split in splits.get(sym, ()):
            if not first_session <= split.effective_date <= last_session:
                continue
            ident = f"hist-split:{sym}:{split.effective_date.isoformat()}"
            avail = _at_et(split.effective_date, MORNING_ACTION_TIME).astimezone(UTC)
            splits_by_day_mut[split.effective_date].append(
                _IndexedSplit(
                    event_id=ident,
                    symbol=sym,
                    effective_date=split.effective_date,
                    ratio=float(split.split_to) / float(split.split_from),
                    available_at=avail,
                    cash_in_lieu=False,
                )
            )

    dists_by_day_mut: dict[date, list[_IndexedDistribution]] = defaultdict(list)
    dists_by_id: dict[str, _IndexedDistribution] = {}
    receipts_by_id: dict[str, tuple[_IndexedReceipt, ...]] = {}
    classifications_by_id: dict[str, tuple[_IndexedClassification, ...]] = {}

    for sym in instruments:
        issuer = issuers[sym]
        by_ex: dict[date, list[HistoricalDividend]] = defaultdict(list)
        for div in dividends.get(sym, ()):
            if div.cash_amount <= 0.0 or not first_session <= div.ex_date <= last_session:
                continue
            by_ex[div.ex_date].append(div)
        for ex_day in sorted(by_ex):
            for idx, div in enumerate(by_ex[ex_day]):
                ident = f"hist-div:{sym}:{ex_day.isoformat()}:{idx}"
                avail = _at_et(ex_day, MORNING_ACTION_TIME).astimezone(UTC)
                acc_issuer, ric_facts = _ric_dates(
                    ex_day, div.pay_date, div.record_date, div.declaration_date, avail
                )
                item = _IndexedDistribution(
                    event_id=ident,
                    symbol=sym,
                    ex_date=ex_day,
                    pay_date=div.pay_date,
                    per_share=float(div.cash_amount),
                    issuer_name=issuer,
                    accounting_issuer=acc_issuer,
                    ric_facts=ric_facts,
                    available_at=avail,
                )
                dists_by_day_mut[ex_day].append(item)
                dists_by_id[ident] = item
                if include_settlements:
                    pos = bisect_left(sorted_sessions, div.pay_date)
                    if pos < len(sorted_sessions):
                        settle_day = sorted_sessions[pos]
                        settle_avail = _at_et(settle_day, MORNING_ACTION_TIME).astimezone(UTC)
                        receipts_by_id[ident] = (
                            _IndexedReceipt(
                                event_id=ident,
                                symbol=sym,
                                actual_date=settle_day,
                                receipt_id=f"hist-receipt:{ident}",
                                revision="historical_modeled",
                                available_at=settle_avail,
                                observed_per_share=float(div.cash_amount),
                            ),
                        )
                        is_qual = div.eligible_fraction > 0.0 and div.stcg == 0.0
                        eff_frac = float(div.eligible_fraction) if is_qual else 0.0
                        rev = f"hist-cls-{ident}"
                        facts = {
                            "source": issuer,
                            "revision": rev,
                            "available": settle_day.isoformat(),
                            "ordinary": True,
                            "eligible_fraction": eff_frac,
                            "complete_holding_history": True,
                            "no_diminished_risk": True,
                        }
                        classifications_by_id[ident] = (
                            _IndexedClassification(
                                event_id=ident,
                                symbol=sym,
                                source=issuer,
                                revision=rev,
                                tax_year=ex_day.year,
                                character="qualified" if is_qual else "unqualified",
                                classification=facts,
                                available_at=settle_avail,
                            ),
                        )

    return IndexedHistoricalTape(
        instruments=instruments,
        ledger_pin={"record_count": 0, "final_record_sha256": "0" * 64},
        source_pin=source_pin,
        sessions=sorted_sessions,
        prices=price_map,
        splits_by_day={day: tuple(items) for day, items in splits_by_day_mut.items()},
        distributions_by_day={day: tuple(items) for day, items in dists_by_day_mut.items()},
        distributions_by_id=dists_by_id,
        receipts_by_id=receipts_by_id,
        classifications_by_id=classifications_by_id,
    )


def _select_latest_price(
    tape: IndexedHistoricalTape, symbol: str, session: date, cutoff: datetime | None = None
) -> _IndexedPrice:
    """Return the latest price revision available at or before cutoff (or latest overall)."""
    candidates = tape.prices.get((symbol, session), ())
    if not candidates:
        raise CaptureError(f"Missing price bar for {symbol} on {session}")
    if cutoff is None:
        return candidates[-1]
    cutoff_utc = cutoff.astimezone(UTC)
    eligible = [row for row in candidates if row.available_at <= cutoff_utc]
    if not eligible:
        raise CaptureError(f"No {symbol} price available by {cutoff_utc.isoformat()} on {session}")
    return eligible[-1]


# ---------------------------------------------------------------------------
# C8 (SPY / SSO) fast in-memory replay
# ---------------------------------------------------------------------------


def _c8_shares(owner: ResearchAccounting) -> dict[str, float]:
    """Read exact current share quantities per symbol directly from the tax lot book."""
    shares = dict.fromkeys(C8_SYMBOLS, 0.0)
    for lot in owner._book._lots:
        if lot.symbol in shares:
            shares[lot.symbol] += lot.qty
    return shares


def _c8_orders(
    sso_target: float,
    prior_close: dict[str, float],
    opens: dict[str, float],
    shares: dict[str, float],
    spendable_cash: float,
    unit_cost: float,
) -> list[dict[str, Any]]:
    """Compute C8 continuous-share orders sized at prior close and capped by spendable cash."""
    equity = spendable_cash + fsum(shares[sym] * prior_close[sym] for sym in C8_SYMBOLS)
    targets = {
        sym: max(0.0, equity) * weight / prior_close[sym]
        for sym, weight in zip(C8_SYMBOLS, (1.0 - sso_target, sso_target), strict=True)
    }
    cash = spendable_cash
    sim_shares = dict(shares)
    fills: list[dict[str, Any]] = []
    for side in ("sell", "buy"):
        for sym in C8_SYMBOLS:
            target_change = targets[sym] - sim_shares[sym]
            price = opens[sym]
            if side == "sell":
                qty = -target_change
                if qty <= 0.0:
                    continue
                cash += qty * (price - unit_cost)
                sim_shares[sym] -= qty
            else:
                qty = min(
                    target_change,
                    max(0.0, (cash - C8_CASH_BUFFER) / (price + unit_cost)),
                )
                if qty <= 0.0:
                    continue
                cash -= qty * (price + unit_cost)
                sim_shares[sym] += qty
            fills.append(
                {
                    "side": side,
                    "symbol": sym,
                    "qty": qty,
                    "price": price,
                    "cost": qty * unit_cost,
                }
            )
    return fills


def _c8_plan_funding_sales(
    owner: ResearchAccounting,
    assessed_tax: float,
    open_prices: dict[str, float],
    unit_cost: float,
    sale_date: date,
) -> tuple[list[dict[str, Any]], int]:
    """Plan HIFO gain-only funding sales, falling back to allow_loss sales if needed."""
    cash = owner._book.cash
    if cash >= assessed_tax:
        return [], 0
    remaining = assessed_tax - cash
    planned: dict[str, float] = {}
    day_str = sale_date.isoformat()

    # Pass 1: Gain-only symbols where every open lot is below net execution price (HIFO safe).
    for sym in C8_SYMBOLS:
        sym_lots = [lot for lot in owner._book._lots if lot.symbol == sym and lot.qty > 0.0]
        if not sym_lots:
            continue
        price = open_prices[sym]
        net_price = price - unit_cost
        if net_price <= 0.0:
            continue
        if any(lot.per_share >= net_price for lot in sym_lots):
            continue
        available = fsum(lot.qty for lot in sym_lots)
        if available <= 0.0:
            continue
        qty = min(available, (remaining + C8_CASH_BUFFER) / net_price)
        planned[sym] = qty
        remaining -= qty * price - qty * unit_cost
        if remaining <= 0.0:
            break

    loss_sales_used = 0
    # Pass 2: allow_loss=True fallback for bear markets (e.g., 2008-09, 2022) when no gain lots
    # cover assessed tax. v26 settle_tax natively supports allow_loss=True.
    if remaining > 0.0:
        for sym in C8_SYMBOLS:
            sym_lots = [lot for lot in owner._book._lots if lot.symbol == sym and lot.qty > 0.0]
            if not sym_lots:
                continue
            already = planned.get(sym, 0.0)
            available = fsum(lot.qty for lot in sym_lots) - already
            if available <= 1e-12:
                continue
            price = open_prices[sym]
            net_price = price - unit_cost
            if net_price <= 0.0:
                continue
            qty = min(available, (remaining + C8_CASH_BUFFER) / net_price)
            planned[sym] = already + qty
            loss_sales_used += 1
            remaining -= qty * price - qty * unit_cost
            if remaining <= 0.0:
                break

    if remaining > 1e-9:
        raise CaptureError(f"C8 tax funding shortfall on {day_str}: ${remaining:.8f}")

    sales = [
        {
            "symbol": sym,
            "qty": qty,
            "price": open_prices[sym],
            "cost": qty * unit_cost,
            "date": day_str,
        }
        for sym in C8_SYMBOLS
        if (qty := planned.get(sym, 0.0)) > 0.0
    ]
    return sales, loss_sales_used


def _c8_path_metrics(marks: Mapping[date, float]) -> dict[str, float | int | None]:
    """Compute C8 max drawdown, 252-day Sharpe, and recovery days from daily wealth marks."""
    wealth = pd.Series(marks, dtype=float).sort_index()
    if len(wealth) < 2 or not all(isfinite(val) and val > 0.0 for val in wealth):
        raise ValueError("C8 path requires at least two positive finite marks")
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    trough = drawdown.idxmin()
    recovery = wealth.loc[trough:]
    recovered = recovery[recovery >= peak.loc[trough]]
    returns = wealth.pct_change(fill_method=None)
    sharpe_val = float(stats.sharpe(returns.dropna()))
    return {
        "max_drawdown": float(stats.max_drawdown(returns.fillna(0.0))),
        "sharpe": sharpe_val if isfinite(sharpe_val) else None,
        "recovery_days": None if recovered.empty else int((recovered.index[0] - trough).days),
    }


def _c8_apply_settlements(
    owner: _FastResearchAccounting,
    tape: IndexedHistoricalTape,
    session_day: date,
    source_pin: str,
) -> tuple[float, bool]:
    """Apply conservative unqualified C8 receipts and classifications due on session_day."""
    day_str = session_day.isoformat()
    received_today = 0.0
    used_stub = False

    # 1. Receipts due on or before session_day.
    for ident, item in list(owner._distributions.items()):
        if item["received"]:
            continue
        pay_day: date = item["pay_date"]
        if session_day < pay_day:
            continue
        receipt_revs = tape.receipts_by_id.get(ident, ())
        receipt_row = receipt_revs[-1] if receipt_revs else None
        if item["issuer"] == "ric":
            actual_str = (
                receipt_row.actual_date.isoformat()
                if receipt_row is not None and receipt_row.actual_date >= pay_day
                else pay_day.isoformat()
            )
            receipt_id = receipt_row.receipt_id if receipt_row is not None else f"{C8_STUB}:{ident}"
            revision = receipt_row.revision if receipt_row is not None else C8_STUB
            if receipt_row is None or receipt_row.is_stub:
                used_stub = True
            owner.observe_ric(
                ident,
                actual_str,
                day_str,
                source_pin,
                observed_amount=item["amount"],
                receipt_id=receipt_id,
                revision=revision,
            )
        else:
            if receipt_row is None or receipt_row.is_stub:
                used_stub = True
            owner.receive(ident, pay_day.isoformat(), source_pin, observed_date=day_str)
        received_today += item["amount"]

    # 2. Conservative unqualified classification (eligible_fraction=0.0, no 60-day wait).
    for ident, item in list(owner._distributions.items()):
        if not item["received"] or item["classified"]:
            continue
        dist_meta = tape.distributions_by_id[ident]
        issuer_source = dist_meta.issuer_name
        cls_facts = {
            "eligible_fraction": 0.0,
            "available": day_str,
            "source": issuer_source,
            "revision": C8_STUB,
            "ordinary": True,
        }
        used_stub = True
        if item["issuer"] == "ric":
            owner.classify_ric(
                ident,
                day_str,
                day_str,
                source_pin,
                character="unqualified",
                classification_source=issuer_source,
                revision=C8_STUB,
                classification=cls_facts,
                sales=[],
            )
        elif item["pay_date"].year in owner._book._assessments:
            owner.classify_in_year_ric(
                ident,
                cls_facts,
                day_str,
                source_pin,
                [],
            )
        else:
            owner.classify(
                ident,
                "unqualified",
                day_str,
                source_pin,
                classification=cls_facts,
            )

    return received_today, used_stub


def _replay_c8_arm(  # noqa: C901, PLR0912, PLR0915
    tape: IndexedHistoricalTape,
    *,
    arm_name: str,
    eval_start: date,
    eval_end: date,
    sessions: tuple[date, ...],
    st_rate: float,
    lt_rate: float,
    cost_per_share: float,
    opening_cash: float,
) -> dict[str, Any]:
    """Replay a single C8 arm in memory through v26 ResearchAccounting."""
    sso_target, band = C8_ARM_SPECS[arm_name]
    source_pin = tape.source_pin
    owner = _FastResearchAccounting(
        opening_cash,
        source_pin,
        tax_params=TaxParams(st_rate=st_rate, lt_rate=lt_rate),
        allow_fractional_splits=True,
    )
    signal_session = sessions[0]
    marks: dict[date, float] = {signal_session: opening_cash}
    switches: list[str] = []
    conservative_used = False
    loss_funding_sales = 0
    liability = 0.0
    terminal_pending = False
    settlement_date: date | None = None

    for idx in range(1, len(sessions)):
        previous = sessions[idx - 1]
        session = sessions[idx]
        day_str = session.isoformat()

        # Assess prior year on Dec 31 if crossing a year boundary without a Dec 31 session.
        if (
            idx > 1
            and previous.year != session.year
            and previous.year not in owner._book._assessments
        ):
            owner.assess_year(previous.year, f"{previous.year}-12-31", source_pin)

        opens = {sym: _select_latest_price(tape, sym, session).open_price for sym in C8_SYMBOLS}
        closes = {sym: _select_latest_price(tape, sym, session).close_price for sym in C8_SYMBOLS}

        # 1. Morning corporate actions (ex-date entitlements before splits, skipped once terminal).
        if not terminal_pending:
            for dist in tape.distributions_by_day.get(session, ()):
                owner.entitle(
                    dist.event_id,
                    dist.symbol,
                    dist.per_share,
                    dist.ex_date.isoformat(),
                    dist.pay_date.isoformat(),
                    source_pin,
                    issuer=dist.accounting_issuer,
                    ric_facts=dist.ric_facts,
                    economic_id=dist.event_id,
                )
            for split in tape.splits_by_day.get(session, ()):
                owner.split(split.symbol, split.ratio, day_str, source_pin)

        # 2. Receipts and conservative unqualified classifications due on session.
        received_today, stub_hit = _c8_apply_settlements(owner, tape, session, source_pin)
        conservative_used |= stub_hit

        # 3. Tax settlement if any assessed tax (year-end or prior-year RIC revision) is unpaid.
        due = _unpaid_tax(owner)
        if due > 0.0:
            sales, loss_used = _c8_plan_funding_sales(owner, due, opens, cost_per_share, session)
            loss_funding_sales += loss_used
            owner.settle_tax(day_str, source_pin, sales)
            liability = 0.0

        # Same-session dividend receipts arrive after the 09:30 open in C8; exclude them from
        # same-day open rebalance spending capacity.
        opening_cash_available = max(0.0, owner._book.cash - received_today)

        # 4. Rebalance at opening prices on eval_start or month-end band breach (not on eval_end).
        if not terminal_pending and (session < eval_end or idx == 1):
            prior_close = {
                sym: _select_latest_price(tape, sym, previous).close_price for sym in C8_SYMBOLS
            }
            for split in tape.splits_by_day.get(session, ()):
                prior_close[split.symbol] /= split.ratio
            shares = _c8_shares(owner)
            held_value = fsum(shares[sym] * prior_close[sym] for sym in C8_SYMBOLS)
            sso_weight = shares["SSO"] * prior_close["SSO"] / held_value if held_value else 0.0
            reset = (
                idx > 1
                and previous.month != session.month
                and band is not None
                and not (band[0] <= sso_weight <= band[1])
            )
            if idx == 1 or reset:
                div_reserve = fsum(
                    item["amount"] * st_rate
                    for item in owner._distributions.values()
                    if item["received"] and not item["classified"]
                )
                reserve = liability + div_reserve
                spendable = max(0.0, min(owner._book.cash, opening_cash_available) - reserve)
                fills = _c8_orders(
                    sso_target, prior_close, opens, shares, spendable, cost_per_share
                )
                if reset and fills:
                    switches.append(day_str)
                for fill in fills:
                    owner.fill(
                        fill["side"],
                        fill["symbol"],
                        fill["qty"],
                        fill["price"],
                        day_str,
                        source_pin,
                        cost=fill["cost"],
                    )

        # 5. Year-end assessment on Dec 31 trading sessions (before mark / terminal).
        if (
            (session.month, session.day) == (12, 31)
            and session < eval_end
            and session.year not in owner._book._assessments
        ):
            owner.assess_year(session.year, day_str, source_pin)

        # 6. Mark or terminal liquidation.
        pending = _pending_distributions(owner)
        if session < eval_end:
            held_prices = {sym: closes[sym] for sym, qty in _c8_shares(owner).items() if qty > 0.0}
            gross = owner.mark(held_prices, day_str, source_pin)
            after_tax = _after_tax_mark(owner, session, gross)
            marks[session] = after_tax["value"]
            liability = after_tax["tax_liability"]
        elif session == eval_end:
            held = {sym: qty for sym, qty in _c8_shares(owner).items() if qty > 0.0}
            held_prices = {sym: closes[sym] for sym in held}
            held_costs = {sym: qty * cost_per_share for sym, qty in held.items()}
            if pending:
                owner.begin_terminal(held_prices, day_str, source_pin, costs=held_costs)
                terminal_pending = True
                if (session.month, session.day) == (12, 31):
                    owner.assess_year(session.year, day_str, source_pin)
                gross = owner._book.cash + sum(
                    item["amount"] for item in owner._distributions.values() if not item["received"]
                )
                after_tax = _after_tax_mark(owner, session, gross)
                marks[session] = after_tax["value"]
                liability = after_tax["tax_liability"]
            else:
                owner.terminal_liquidate(held_prices, day_str, source_pin, costs=held_costs)
                marks[session] = _after_tax_mark(owner, session, owner._book.cash)["value"]
                settlement_date = session
                break
        else:
            # Post-eval_end settlement session while terminal_pending is True.
            if (session.month, session.day) == (12, 31) and session.year not in (
                owner._book._assessments
            ):
                owner.assess_year(session.year, day_str, source_pin)
            if not pending and _unpaid_tax(owner) == 0.0:
                owner.terminal_liquidate({}, day_str, source_pin, costs={})
                settlement_date = session
                break

    if not owner._closed or settlement_date is None:
        outstanding = sorted(
            ident for ident, item in owner._distributions.items() if not item["classified"]
        )
        raise CaptureError(
            f"C8 settlement evidence exhausted on {arm_name} with pending events: {outstanding}"
        )

    # Reconcile wealth bridge from audit events.
    flows: list[float] = []
    costs_list: list[float] = []
    taxes_list: list[float] = []
    counts: Counter[str] = Counter()
    for event in owner.audit_events():
        kind, payload = event.kind, event.payload
        counts[kind] += 1
        if kind in {"execution_cost", "funding_cost"}:
            flows.append(-payload["gross"] if payload.get("side") == "buy" else payload["gross"])
            costs_list.append(payload["cost"])
        elif kind in {"distribution_receipt", "ric_receipt_observed"}:
            flows.append(payload["amount"])
        elif kind == "tax_payment":
            taxes_list.append(payload["amount"])

    pnl = fsum(flows)
    total_costs = fsum(costs_list)
    total_taxes = fsum(taxes_list)
    terminal_cash = owner._book.cash
    net_pnl = fsum((pnl, -total_costs, -total_taxes))
    if not isclose(net_pnl, terminal_cash - opening_cash, abs_tol=1e-7, rel_tol=0.0):
        raise CaptureError(
            f"C8 wealth bridge mismatch for {arm_name}: {net_pnl} vs {terminal_cash - opening_cash}"
        )

    evaluated_count = sum(1 for day in sessions[1:] if day <= eval_end)
    net_return = (terminal_cash - opening_cash) / opening_cash
    path_stats = _c8_path_metrics(marks)
    return {
        "net_return": net_return,
        "cagr": _cagr_from_total_return(net_return, evaluated_count),
        "terminal_cash": terminal_cash,
        "max_drawdown": path_stats["max_drawdown"],
        "sharpe": path_stats["sharpe"],
        "recovery_days": path_stats["recovery_days"],
        "taxes_paid": total_taxes,
        "costs": total_costs,
        "switches": len(switches),
        "switch_dates": switches,
        "conservative_settlements": conservative_used,
        "settlement_date": settlement_date.isoformat(),
        "loss_funding_sales": loss_funding_sales,
        "event_counts": dict(counts),
    }


def _run_c8_on_tape(  # noqa: PLR0913
    tape: IndexedHistoricalTape,
    *,
    eval_start: date,
    eval_end: date,
    arms: tuple[str, ...],
    st_rate: float,
    lt_rate: float,
    cost_per_share: float,
    opening_cash: float,
) -> dict[str, Any]:
    """Run all requested C8 arms on an indexed historical tape."""
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(C8_ARM_SPECS):
        raise ValueError(f"Unsupported C8 arms: {arms}")
    if not isfinite(cost_per_share) or cost_per_share <= 0.0:
        raise ValueError("cost_per_share must be positive and finite")
    if not isfinite(opening_cash) or opening_cash <= 0.0:
        raise ValueError("opening_cash must be positive and finite")
    if eval_start > eval_end:
        raise ValueError("eval_start must not follow eval_end")

    captured_end = tape.sessions[-1]
    nyse_end = max(eval_end, captured_end)
    prior_day = _prior_nyse_session(eval_start)
    expected_sessions = _nyse_sessions_between(prior_day, nyse_end)
    if (
        not expected_sessions
        or expected_sessions[0] != prior_day
        or eval_start not in expected_sessions
    ):
        raise CaptureError("C8 evaluation bounds must be valid NYSE sessions")
    if eval_end not in expected_sessions:
        raise CaptureError(f"C8 eval_end {eval_end} is not an NYSE session")
    session_set = set(tape.sessions)
    missing = [day for day in expected_sessions if day <= eval_end and day not in session_set]
    if missing:
        raise CaptureError(f"C8 ledger missing NYSE price sessions: {missing[:5]}")
    sessions = tuple(day for day in expected_sessions if day in session_set)

    evaluated = tuple(day for day in sessions[1:] if day <= eval_end)
    run_order = tuple(dict.fromkeys((*arms, *C8_BENCHMARKS)))
    ladder: dict[str, dict[str, Any]] = {}
    for arm_name in run_order:
        ladder[arm_name] = _replay_c8_arm(
            tape,
            arm_name=arm_name,
            eval_start=eval_start,
            eval_end=eval_end,
            sessions=sessions,
            st_rate=st_rate,
            lt_rate=lt_rate,
            cost_per_share=cost_per_share,
            opening_cash=opening_cash,
        )

    spy_ret = ladder["spy"]["net_return"]
    static_125_ret = ladder["static_125"]["net_return"]
    for row in ladder.values():
        row["excess_vs_spy"] = row["net_return"] - spy_ret
        row["gap_vs_static_125"] = row["net_return"] - static_125_ret

    output_arms = {arm_name: ladder[arm_name] for arm_name in arms}
    splits_count = sum(len(tape.splits_by_day.get(day, ())) for day in evaluated)
    dists_count = sum(len(tape.distributions_by_day.get(day, ())) for day in evaluated)
    year_turns = sum(
        left.year != right.year for left, right in zip(sessions, sessions[1:]) if right <= eval_end
    )
    return {
        "mode": MODE_LABEL,
        "eval_start": eval_start.isoformat(),
        "eval_end": eval_end.isoformat(),
        "signal_session": sessions[0].isoformat(),
        "sessions": len(evaluated),
        "opening_cash": float(opening_cash),
        "tax_rates": {"st_rate": float(st_rate), "lt_rate": float(lt_rate)},
        "cost_per_share": float(cost_per_share),
        "ledger_pin": tape.ledger_pin,
        "checks": {
            "wealth_bridge": True,
            "conservative_settlements": any(
                row["conservative_settlements"] for row in output_arms.values()
            ),
        },
        "event_counts": {
            "sessions": len(evaluated),
            "splits": splits_count,
            "distributions": dists_count,
            "year_turns": year_turns,
        },
        "arms": output_arms,
    }


def run_fast_c8_replay(  # noqa: PLR0913
    ledger_root: Path,
    *,
    eval_start: date,
    eval_end: date,
    pin: Mapping[str, Any] | None = None,
    arms: tuple[str, ...] = C8_DEFAULT_ARMS,
    st_rate: float = 0.24,
    lt_rate: float = 0.15,
    cost_per_share: float = 0.03,
    opening_cash: float = 10_000.0,
) -> dict[str, Any]:
    """Run an O(N) in-memory C8 SPY/SSO replay on a verified historical ledger."""
    tape = index_verified_ledger(
        Path(ledger_root),
        instruments=C8_SYMBOLS,
        pin=pin,
        source_pin_prefix="c8-fast-v26",
    )
    return _run_c8_on_tape(
        tape,
        eval_start=_to_date(eval_start),
        eval_end=_to_date(eval_end),
        arms=arms,
        st_rate=st_rate,
        lt_rate=lt_rate,
        cost_per_share=cost_per_share,
        opening_cash=opening_cash,
    )


def run_fast_c8_from_series(  # noqa: PLR0913
    *,
    prices: Mapping[str, Sequence[HistoricalBar]],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
    splits: Mapping[str, Sequence[HistoricalSplit]],
    eval_start: date,
    eval_end: date,
    arms: tuple[str, ...] = C8_DEFAULT_ARMS,
    st_rate: float = 0.24,
    lt_rate: float = 0.15,
    cost_per_share: float = 0.03,
    opening_cash: float = 10_000.0,
) -> dict[str, Any]:
    """Run an O(N) in-memory C8 SPY/SSO replay directly from raw Historical* sequences."""
    tape = index_historical_series(
        prices=prices,
        dividends=dividends,
        splits=splits,
        instruments=C8_SYMBOLS,
        include_settlements=False,
        source_pin="c8-fast-v26:in-memory",
    )
    return _run_c8_on_tape(
        tape,
        eval_start=_to_date(eval_start),
        eval_end=_to_date(eval_end),
        arms=arms,
        st_rate=st_rate,
        lt_rate=lt_rate,
        cost_per_share=cost_per_share,
        opening_cash=opening_cash,
    )


# ---------------------------------------------------------------------------
# B5 (SPY / BIL) fast in-memory replay
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FrozenPrefix:
    """Validated 273-close SPY calibration prefix with canonical SHA-256."""

    sessions: tuple[date, ...]
    returns: tuple[float, ...]
    sha256: str


def _load_frozen_prefix(prefix_file: Path) -> _FrozenPrefix:
    """Load and cryptographically verify a 273-close SPY calibration prefix JSON."""
    payload = json.loads(Path(prefix_file).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not {"sessions", "returns", "sha256"} <= set(payload):
        raise ValueError(f"Invalid SPY calibration prefix JSON: {prefix_file}")
    session_strs = payload["sessions"]
    raw_returns = payload["returns"]
    expected_sha = str(payload["sha256"])
    sessions = tuple(date.fromisoformat(str(day)) for day in session_strs)
    returns = tuple(float(val) for val in raw_returns)
    if len(sessions) != B5_RETURN_COUNT + B5_MIN_ESTIMATES or len(returns) != len(sessions) - 1:
        raise ValueError(
            f"Frozen calibration prefix requires {B5_RETURN_COUNT + B5_MIN_ESTIMATES} closes"
        )
    if any(not isfinite(val) or not -1.0 < val <= float_info.max for val in returns):
        raise ValueError("Invalid return value in frozen calibration prefix")
    expected_sessions = _nyse_sessions_between(sessions[0], sessions[-1])
    if sessions != expected_sessions:
        raise ValueError("Frozen calibration prefix sessions must be consecutive NYSE sessions")
    canonical = json.dumps(
        {"sessions": [day.isoformat() for day in sessions], "returns": list(returns)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    actual_sha = hashlib.sha256(canonical).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Frozen calibration prefix SHA-256 mismatch: {actual_sha} != {expected_sha}"
        )
    return _FrozenPrefix(sessions=sessions, returns=returns, sha256=actual_sha)


@dataclass(frozen=True)
class _B5CloseDecision:
    """Prior-session raw close pair and verified causal cutoff."""

    session: date
    cutoff: datetime
    closes: tuple[Decimal, Decimal]
    available_at: datetime


def _b5_close_decision(tape: IndexedHistoricalTape, session: date) -> _B5CloseDecision:
    """Select the SPY/BIL closing pair at 20:30 ET or the 09:00 ET next-session fallback."""
    closing = _at_et(session, _nyse_close_time(session)).astimezone(UTC)
    for cutoff in (
        _at_et(session, AMENDED_DECISION_TIME),
        _at_et(_next_nyse_session(session), FALLBACK_DECISION_TIME),
    ):
        try:
            spy = _select_latest_price(tape, "SPY", session, cutoff)
            bil = _select_latest_price(tape, "BIL", session, cutoff)
        except CaptureError:
            continue
        if spy.available_at < closing or bil.available_at < closing:
            raise CaptureError(f"SPY/BIL price evidence precedes close on {session}")
        return _B5CloseDecision(
            session=session,
            cutoff=cutoff,
            closes=(_decimal(spy.close_price), _decimal(bil.close_price)),
            available_at=max(spy.available_at, bil.available_at),
        )
    raise CaptureError(f"SPY/BIL price evidence missing at both cutoffs on {session}")


def _b5_compute_overlay_weights(
    tape: IndexedHistoricalTape,
    prefix: _FrozenPrefix,
    decisions: Mapping[date, _B5CloseDecision],
    days: tuple[date, ...],
    priors: set[date],
) -> dict[date, Decimal]:
    """Compute exact B5 inverse-variance overlay weights in O(N log N) time."""
    all_returns: list[float] = list(prefix.returns)
    day_to_return_len: dict[date, int] = {}
    prefix_end = prefix.sessions[-1]
    if prefix_end in priors:
        day_to_return_len[prefix_end] = len(all_returns)

    prev_spy_close = decisions[prefix_end].closes[0]
    for day in days[1:]:
        morning_cutoff = _at_et(day, FALLBACK_DECISION_TIME).astimezone(UTC)
        spy_splits = [
            s
            for s in tape.splits_by_day.get(day, ())
            if s.symbol == "SPY" and s.available_at <= morning_cutoff
        ]
        ratio = _decimal(spy_splits[0].ratio) if spy_splits else Decimal(1)
        spy_divs = sum(
            (
                _decimal(d.per_share)
                for d in tape.distributions_by_day.get(day, ())
                if d.symbol == "SPY" and d.available_at <= morning_cutoff
            ),
            Decimal(0),
        )
        curr_spy_close = decisions[day].closes[0]
        total_ret = float((curr_spy_close * ratio + spy_divs) / prev_spy_close - 1)
        if not isfinite(total_ret) or not -1.0 < total_ret <= float_info.max:
            raise ValueError(f"Invalid SPY total return {total_ret!r} on {day}")
        all_returns.append(total_ret)
        if day in priors:
            day_to_return_len[day] = len(all_returns)
        prev_spy_close = curr_spy_close

    # Compute every 21-day annualized sample variance once with exact NumPy sliding_window_view.
    windows = sliding_window_view(np.asarray(all_returns, dtype=float), B5_RETURN_COUNT)
    with np.errstate(over="ignore", invalid="ignore"):
        estimates = windows.var(axis=1, ddof=1) * B5_SESSIONS_PER_YEAR
    if not np.all(np.isfinite(estimates) & (estimates > 0.0)):
        raise ValueError("Annualized variance must be finite and positive throughout calibration")

    # Maintain an incrementally sorted list for O(1) expanding median queries.
    sorted_estimates: list[float] = sorted(float(val) for val in estimates[:B5_MIN_ESTIMATES])
    cursor = B5_MIN_ESTIMATES
    weights: dict[date, Decimal] = {}
    for day in sorted(day_to_return_len):
        ret_len = day_to_return_len[day]
        est_count = ret_len - B5_RETURN_COUNT + 1
        if est_count < B5_MIN_ESTIMATES:
            raise ValueError(f"B5 signal requires {B5_MIN_ESTIMATES} variance estimates")
        while cursor < est_count:
            insort(sorted_estimates, float(estimates[cursor]))
            cursor += 1
        variance = float(estimates[est_count - 1])
        lower = sorted_estimates[(est_count - 1) // 2]
        upper = sorted_estimates[est_count // 2]
        median = lower + (upper - lower) / 2.0
        weights[day] = _decimal(min(median, variance) / variance)
    return weights


def _b5_holdings(owner: ResearchAccounting) -> dict[str, int]:
    """Return whole-share SPY and BIL holdings directly from the tax lot book."""
    held = dict.fromkeys(B5_PAIR, 0)
    for lot in owner._book._lots:
        if lot.symbol not in held or not float(lot.qty).is_integer():
            raise ValueError("B5 requires whole SPY and BIL shares")
        held[lot.symbol] += int(lot.qty)
    return held


def _b5_cost(shares: int, price: Decimal, side: str) -> float:
    """Return B5 execution cost (5 bps slippage + 5 bps fee) matching b5_volatility_overlay."""
    factor = B5_BUY_FACTOR - Decimal(1) if side == "buy" else Decimal(1) - B5_SELL_FACTOR
    return float(shares * price * factor)


def _b5_apply_settlements(
    owner: _FastResearchAccounting,
    tape: IndexedHistoricalTape,
    session_day: date,
    cutoff: datetime,
    source_pin: str,
) -> None:
    """Apply receipts and eligible classifications visible at cutoff on session_day."""
    cutoff_utc = cutoff.astimezone(UTC)
    day_str = session_day.isoformat()

    # 1. Receipts visible at or before cutoff.
    for ident, item in list(owner._distributions.items()):
        if item["received"]:
            continue
        revs = [r for r in tape.receipts_by_id.get(ident, ()) if r.available_at <= cutoff_utc]
        if not revs:
            continue
        row = revs[-1]
        if item["issuer"] == "ric":
            if row.observed_per_share is not None:
                shares = sum((_decimal(lot["qty"]) for lot in item["lots"]), Decimal(0))
                obs_amount = float(shares * _decimal(row.observed_per_share))
            elif row.observed_amount is not None:
                obs_amount = row.observed_amount
            else:
                obs_amount = item["amount"]
            owner.observe_ric(
                ident,
                row.actual_date.isoformat(),
                day_str,
                source_pin,
                observed_amount=obs_amount,
                receipt_id=row.receipt_id,
                revision=row.revision,
            )
        else:
            owner.receive(ident, item["pay_date"].isoformat(), source_pin, observed_date=day_str)

    # 2. Classifications visible at or before cutoff (respecting 60-day wait for QDI > 0).
    for ident, item in list(owner._distributions.items()):
        if not item["received"] or item["classified"]:
            continue
        revs = [
            c for c in tape.classifications_by_id.get(ident, ()) if c.available_at <= cutoff_utc
        ]
        if not revs:
            continue
        row = revs[-1]
        facts = row.classification
        if not isinstance(facts, dict):
            raise CaptureError(f"Missing issuer tax-character facts for {ident}")
        elig = facts.get("eligible_fraction")
        ordinary = type(elig) in (int, float) and elig == 0
        if not ordinary and session_day < item["ex_date"] + timedelta(
            days=B5_QUALIFIED_HOLDING_DAYS
        ):
            continue
        if item["issuer"] == "ric":
            owner.classify_ric(
                ident,
                facts["available"],
                day_str,
                source_pin,
                character=row.character or ("unqualified" if ordinary else "qualified"),
                classification_source=row.source,
                revision=row.revision,
                classification=facts,
                sales=[],
            )
        elif row.tax_year in owner._book._assessments:
            owner.classify_in_year_ric(ident, facts, day_str, source_pin, [])
        else:
            owner.classify(
                ident,
                row.character or ("unqualified" if ordinary else "qualified"),
                day_str,
                source_pin,
                classification=facts,
            )


def _b5_freeze_order(
    owner: _FastResearchAccounting,
    morning_splits: Sequence[_IndexedSplit],
    decision: _B5CloseDecision,
    spy_weight: Decimal | None,
) -> tuple[dict[str, int], Decimal]:
    """Compute exact whole-share B5 close order ceilings and 0.5% cash reserve."""
    references = {sym: Fraction(price) for sym, price in zip(B5_PAIR, decision.closes, strict=True)}
    for split in morning_splits:
        references[split.symbol] /= Fraction(_decimal(split.ratio))
    held = _b5_holdings(owner)
    cash = Fraction(_decimal(owner._book.cash))
    due = Fraction(_decimal(_unpaid_tax(owner)))
    gross = cash + sum(held[sym] * references[sym] for sym in B5_PAIR)
    gross += sum(
        (
            Fraction(_decimal(item["amount"]))
            for item in owner._distributions.values()
            if not item["received"]
        ),
        Fraction(0),
    )
    net_equity = max(Fraction(0), gross - due)
    reserve = net_equity * Fraction(B5_RESERVE_RATE)
    quantities = dict.fromkeys(B5_PAIR, 0)
    if spy_weight is not None:
        if not spy_weight.is_finite() or not 0 <= spy_weight <= 1:
            raise ValueError("SPY weight must be between zero and one")
        investable = net_equity - reserve
        for sym, weight in zip(B5_PAIR, (spy_weight, Decimal(1) - spy_weight), strict=True):
            quantities[sym] = int((investable * Fraction(weight)) // references[sym]) - held[sym]
    if spy_weight is not None or due:
        proceeds = {sym: references[sym] * Fraction(B5_SELL_FACTOR) for sym in B5_PAIR}
        cash += sum(max(0, -qty) * proceeds[sym] for sym, qty in quantities.items())
        for sym in reversed(B5_PAIR):
            if cash >= due + reserve:
                break
            reduced = min(0, quantities[sym])
            extra = min(held[sym] + reduced, ceil((due + reserve - cash) / proceeds[sym]))
            if extra:
                quantities[sym] = reduced - extra
                cash += extra * proceeds[sym]
        if cash < due + reserve:
            raise ValueError("Prior-close holdings cannot cover unpaid tax and the reserve")
    reserve_dec = Decimal(reserve.numerator) / Decimal(reserve.denominator)
    return quantities, reserve_dec


def _b5_execute_open(
    owner: _FastResearchAccounting,
    session_day: date,
    opens: dict[str, Decimal],
    frozen: dict[str, int],
    reserve: Decimal,
    source_pin: str,
) -> None:
    """Execute frozen B5 opening sells and tax settlement, then cash-capped SPY/BIL buys."""
    day_str = session_day.isoformat()
    sales = [
        {
            "symbol": sym,
            "qty": -frozen[sym],
            "price": float(opens[sym]),
            "cost": _b5_cost(-frozen[sym], opens[sym], "sell"),
            "date": day_str,
        }
        for sym in reversed(B5_PAIR)
        if frozen[sym] < 0
    ]
    due = _decimal(_unpaid_tax(owner))
    proj_cash = _decimal(owner._book.cash) + sum(
        (sale["qty"] * opens[sale["symbol"]] * B5_SELL_FACTOR for sale in sales), Decimal(0)
    )
    if proj_cash < due:
        raise ValueError("Frozen opening sales cannot cover unpaid tax")
    if due > 0:
        owner.settle_tax(day_str, source_pin, sales)
    else:
        for sale in sales:
            owner.fill(
                "sell",
                sale["symbol"],
                sale["qty"],
                sale["price"],
                day_str,
                source_pin,
                cost=sale["cost"],
            )
    if proj_cash < due + reserve or not any(qty > 0 for qty in frozen.values()):
        return

    buy_cash = _decimal(owner._book.cash)
    with localcontext(_B5_EXACT):
        for sym in B5_PAIR:
            qty = max(0, frozen[sym])
            if qty <= 0:
                continue
            slip_price = opens[sym] * (Decimal(1) + B5_COST_RATE)
            cost_per_share = slip_price * (Decimal(1) + B5_COST_RATE)
            shares = min(qty, int(max(Decimal(0), buy_cash - reserve) // cost_per_share))
            if shares > 0:
                buy_cash -= cost_per_share * shares
                owner.fill(
                    "buy",
                    sym,
                    shares,
                    float(opens[sym]),
                    day_str,
                    source_pin,
                    cost=_b5_cost(shares, opens[sym], "buy"),
                )


def _b5_arm_weight(
    arm: str,
    session: date,
    prior: date,
    first: bool,
    overlay_weights: Mapping[date, Decimal],
) -> Decimal | None:
    """Return the target SPY weight for one B5 arm on session (None = hold)."""
    if arm == "overlay":
        return overlay_weights[prior]
    if arm == "monthly_75_25" and (first or session.month != prior.month):
        return Decimal("0.75")
    if arm == "spy_buy_hold" and first:
        return Decimal(1)
    return None


def _b5_summarize_arm(
    daily_marks: Sequence[float],
    spy_exposures: Sequence[float],
    *,
    opening_wealth: float,
    comparator_exposure: float | None = None,
    turnover: float = 0.0,
    costs: float = 0.0,
    taxes: float = 0.0,
) -> dict[str, Any]:
    """Compute exact B5 metrics matching b5_overlay_metrics.summarize_arm."""
    if not daily_marks or len(daily_marks) != len(spy_exposures):
        raise ValueError("Marks and SPY exposures must cover the same nonempty window")
    if any(not isfinite(val) or val <= 0.0 for val in (opening_wealth, *daily_marks)):
        raise ValueError("B5 metrics require positive finite wealth")
    if any(not isfinite(val) or not 0.0 <= val <= 1.0 for val in spy_exposures):
        raise ValueError("B5 SPY exposures must be finite fractions between zero and one")
    wealth = pd.Series((opening_wealth, *daily_marks), dtype=float)
    returns = wealth.pct_change(fill_method=None).fillna(0.0)
    sharpe_val = float(stats.sharpe(returns.iloc[1:]))
    cagr_val = float(stats.cagr(returns.iloc[1:]))
    exposure = mean(spy_exposures)
    mismatch: Decimal | None = None
    if comparator_exposure is not None:
        mismatch = (Decimal(str(exposure)) - Decimal(str(comparator_exposure))) * 100
    return {
        "sessions": len(daily_marks),
        "cagr": cagr_val if isfinite(cagr_val) else None,
        "net_return": daily_marks[-1] / opening_wealth - 1.0,
        "sharpe": sharpe_val if isfinite(sharpe_val) else None,
        "max_drawdown": float(stats.max_drawdown(returns)),
        "turnover": turnover,
        "costs": costs,
        "taxes_paid": taxes,
        "mean_spy_exposure": exposure,
        "exposure_mismatch_pp": float(mismatch) if mismatch is not None else None,
        "descriptive_only": mismatch is not None and abs(mismatch) > 5,
    }


def _replay_b5_arm(  # noqa: C901, PLR0912, PLR0915
    tape: IndexedHistoricalTape,
    *,
    arm_name: str,
    scored_days: tuple[date, ...],
    settlement_days: tuple[date, ...],
    decisions: Mapping[date, _B5CloseDecision],
    overlay_weights: Mapping[date, Decimal],
    opening_wealth: float,
) -> dict[str, Any]:
    """Replay a single B5 arm in memory through v26 ResearchAccounting."""
    source_pin = tape.source_pin
    owner = _FastResearchAccounting(
        opening_wealth,
        source_pin,
        tax_params=TaxParams(**B5_TAX_RATES),
        allow_fractional_splits=False,
    )
    daily_marks: list[float] = []
    spy_exposures: list[float] = []
    prior = _prior_nyse_session(scored_days[0])
    settlement_day: date | None = None

    for idx, session in enumerate(scored_days):
        day_str = session.isoformat()
        prior_year_end = date(prior.year, 12, 31)
        if idx > 0 and prior.year != session.year and prior != prior_year_end:
            owner.assess_year(prior.year, prior_year_end.isoformat(), source_pin)

        morning_cutoff = _at_et(session, FALLBACK_DECISION_TIME)
        evening_cutoff = _at_et(session, AMENDED_DECISION_TIME)
        morning_utc = morning_cutoff.astimezone(UTC)

        # 1. Morning corporate actions and settlements available by 09:00 ET.
        morning_dists = [
            d for d in tape.distributions_by_day.get(session, ()) if d.available_at <= morning_utc
        ]
        morning_splits = [
            s for s in tape.splits_by_day.get(session, ()) if s.available_at <= morning_utc
        ]
        for dist in morning_dists:
            owner.entitle(
                dist.event_id,
                dist.symbol,
                dist.per_share,
                dist.ex_date.isoformat(),
                dist.pay_date.isoformat(),
                source_pin,
                issuer=dist.accounting_issuer,
                ric_facts=dist.ric_facts,
                economic_id=dist.event_id,
            )
        for split in morning_splits:
            if split.cash_in_lieu:
                raise ValueError("B5 cannot settle cash in lieu of shares")
            owner.split(split.symbol, split.ratio, day_str, source_pin)
        _b5_apply_settlements(owner, tape, session, morning_cutoff, source_pin)

        # 2. Freeze opening order ceilings at prior close and fill at next raw open.
        weight = _b5_arm_weight(arm_name, session, prior, idx == 0, overlay_weights)
        frozen, reserve = _b5_freeze_order(owner, morning_splits, decisions[prior], weight)
        price_cutoff = decisions[session].cutoff
        opens = {
            sym: _decimal(_select_latest_price(tape, sym, session, price_cutoff).open_price)
            for sym in B5_PAIR
        }
        closes = {
            sym: _select_latest_price(tape, sym, session, price_cutoff).close_price
            for sym in B5_PAIR
        }
        _b5_execute_open(owner, session, opens, frozen, reserve, source_pin)

        # 3. Evening settlements available by 20:30 ET.
        _b5_apply_settlements(owner, tape, session, evening_cutoff, source_pin)

        # 4. Calendar Dec 31 assessment before mark on non-terminal sessions.
        is_terminal = idx == len(scored_days) - 1
        if not is_terminal and (session.month, session.day) == (12, 31):
            owner.assess_year(session.year, day_str, source_pin)

        # 5. Pre-sale daily mark and SPY exposure.
        held = _b5_holdings(owner)
        held_prices = {sym: closes[sym] for sym, qty in held.items() if qty > 0}
        gross = owner.mark(held_prices, day_str, source_pin)
        after_tax = _after_tax_mark(owner, session, gross)
        daily_marks.append(after_tax["value"])
        spy_exposures.append(held["SPY"] * closes["SPY"] / gross if gross else 0.0)

        # 6. Terminal liquidation on eval_end (or begin_terminal if trailing settlements remain).
        if is_terminal:
            held_costs = {
                sym: _b5_cost(held[sym], _decimal(price), "sell")
                for sym, price in held_prices.items()
            }
            if _pending_distributions(owner):
                owner.begin_terminal(held_prices, day_str, source_pin, costs=held_costs)
                if (session.month, session.day) == (12, 31):
                    owner.assess_year(session.year, day_str, source_pin)
            else:
                owner.terminal_liquidate(held_prices, day_str, source_pin, costs=held_costs)
                settlement_day = session
        prior = session

    # Post-eval_end terminal settlement loop if trailing distributions remained on eval_end.
    if not owner._closed:
        for session in settlement_days:
            day_str = session.isoformat()
            if owner._date is not None and session.year > owner._date.year:
                prior_end = date(owner._date.year, 12, 31)
                if owner._date.year not in owner._book._assessments:
                    owner.assess_year(owner._date.year, prior_end.isoformat(), source_pin)
            morning_cutoff = _at_et(session, FALLBACK_DECISION_TIME)
            evening_cutoff = _at_et(session, AMENDED_DECISION_TIME)
            _b5_apply_settlements(owner, tape, session, morning_cutoff, source_pin)
            if _unpaid_tax(owner) > 0.0:
                owner.settle_tax(day_str, source_pin, [])
            _b5_apply_settlements(owner, tape, session, evening_cutoff, source_pin)
            if (session.month, session.day) == (12, 31) and session.year not in (
                owner._book._assessments
            ):
                owner.assess_year(session.year, day_str, source_pin)
            if not _pending_distributions(owner) and _unpaid_tax(owner) == 0.0:
                owner.terminal_liquidate({}, day_str, source_pin, costs={})
                settlement_day = session
                break

    if not owner._closed or settlement_day is None:
        outstanding = sorted(
            ident for ident, item in owner._distributions.items() if not item["classified"]
        )
        raise ValueError(
            f"B5 terminal settlement incomplete for {arm_name} at cutoff; pending: {outstanding}"
        )

    audit = owner.audit_events()
    trade_rows = [
        event.payload for event in audit if event.kind in {"execution_cost", "funding_cost"}
    ]
    taxes_paid = fsum(event.payload["amount"] for event in audit if event.kind == "tax_payment")
    total_costs = fsum(row["cost"] for row in trade_rows)
    turnover = fsum(row["gross"] for row in trade_rows) / opening_wealth
    return {
        "daily_marks": daily_marks,
        "spy_exposures": spy_exposures,
        "terminal_cash": owner._book.cash,
        "settlement_day": settlement_day.isoformat(),
        "unpaid_tax": _unpaid_tax(owner),
        "turnover": turnover,
        "costs": total_costs,
        "taxes": taxes_paid,
    }


def _run_b5_on_tape(
    tape: IndexedHistoricalTape,
    *,
    prefix: _FrozenPrefix,
    eval_start: date,
    eval_end: date,
    settlement_cutoff: date | datetime,
    opening_wealth: float,
) -> dict[str, Any]:
    """Run all three B5 arms on an indexed historical tape and validated SPY prefix."""
    if isinstance(opening_wealth, bool) or not isfinite(opening_wealth) or opening_wealth <= 0.0:
        raise ValueError("opening_wealth must be a positive finite number")
    scored_days = _nyse_sessions_between(eval_start, eval_end)
    if not scored_days or scored_days[0] != eval_start or scored_days[-1] != eval_end:
        raise ValueError("B5 evaluation bounds must be ordered NYSE sessions")
    if isinstance(settlement_cutoff, datetime):
        if settlement_cutoff.utcoffset() is None:
            raise ValueError("settlement_cutoff datetime requires a timezone offset")
        cutoff_et = settlement_cutoff.astimezone(MARKET_ZONE)
    else:
        cutoff_et = _at_et(settlement_cutoff, time(23, 59, 59))
    if cutoff_et < _at_et(eval_end, AMENDED_DECISION_TIME):
        raise ValueError("settlement_cutoff precedes evaluation-end decision")

    first_prior = _prior_nyse_session(eval_start)
    prefix_end = prefix.sessions[-1]
    if prefix_end > first_prior:
        raise ValueError("Frozen SPY prefix must end on or before the first prior close")

    days = _nyse_sessions_between(prefix_end, eval_end)
    decisions = {day: _b5_close_decision(tape, day) for day in days}
    if decisions[eval_end].cutoff > cutoff_et:
        raise ValueError("Evaluation-end price evidence arrives after settlement_cutoff")

    priors = {first_prior, *scored_days[:-1]}
    overlay_weights = _b5_compute_overlay_weights(tape, prefix, decisions, days, priors)

    next_after_end = _next_nyse_session(eval_end)
    raw_post = (
        _nyse_sessions_between(next_after_end, cutoff_et.date())
        if next_after_end <= cutoff_et.date()
        else ()
    )
    settlement_days = tuple(
        day for day in raw_post if _at_et(day, AMENDED_DECISION_TIME) <= cutoff_et
    )

    raw_arms = {
        arm_name: _replay_b5_arm(
            tape,
            arm_name=arm_name,
            scored_days=scored_days,
            settlement_days=settlement_days,
            decisions=decisions,
            overlay_weights=overlay_weights,
            opening_wealth=float(opening_wealth),
        )
        for arm_name in B5_ARMS
    }

    summarized: dict[str, dict[str, Any]] = {}
    for arm_name in ("monthly_75_25", "spy_buy_hold", "overlay"):
        raw = raw_arms[arm_name]
        comp = summarized["monthly_75_25"]["mean_spy_exposure"] if arm_name == "overlay" else None
        metrics = _b5_summarize_arm(
            raw["daily_marks"],
            raw["spy_exposures"],
            opening_wealth=float(opening_wealth),
            comparator_exposure=comp,
            turnover=raw["turnover"],
            costs=raw["costs"],
            taxes=raw["taxes"],
        )
        summarized[arm_name] = {
            "net_return": metrics["net_return"],
            "cagr": metrics["cagr"],
            "terminal_cash": raw["terminal_cash"],
            "max_drawdown": metrics["max_drawdown"],
            "sharpe": metrics["sharpe"],
            "taxes_paid": metrics["taxes_paid"],
            "costs": metrics["costs"],
            "turnover": metrics["turnover"],
            "mean_spy_exposure": metrics["mean_spy_exposure"],
            "exposure_mismatch_pp": metrics["exposure_mismatch_pp"],
            "descriptive_only": metrics["descriptive_only"],
            "settlement_day": raw["settlement_day"],
        }

    spy_net = summarized["spy_buy_hold"]["net_return"]
    ordered_arms: dict[str, dict[str, Any]] = {}
    for arm_name in B5_ARMS:
        row = summarized[arm_name]
        row["excess_vs_spy"] = row["net_return"] - spy_net
        ordered_arms[arm_name] = row

    overlay = ordered_arms["overlay"]
    return {
        "mode": MODE_LABEL,
        "eval_start": eval_start.isoformat(),
        "eval_end": eval_end.isoformat(),
        "settlement_cutoff": cutoff_et.isoformat(),
        "sessions": len(scored_days),
        "opening_wealth": float(opening_wealth),
        "tax_rates": dict(B5_TAX_RATES),
        "ledger_pin": tape.ledger_pin,
        "frozen_prefix_sha256": prefix.sha256,
        "descriptive_only": bool(overlay["descriptive_only"]),
        "exposure_mismatch_pp": overlay["exposure_mismatch_pp"],
        "arms": ordered_arms,
    }


def run_fast_b5_replay(  # noqa: PLR0913
    ledger_root: Path,
    *,
    prefix_file: Path,
    eval_start: date,
    eval_end: date,
    settlement_cutoff: date,
    pin: Mapping[str, Any] | None = None,
    opening_wealth: float = 1000.0,
) -> dict[str, Any]:
    """Run an O(N) in-memory B5 SPY/BIL replay on a verified historical ledger."""
    tape = index_verified_ledger(
        Path(ledger_root),
        instruments=B5_PAIR,
        pin=pin,
        source_pin_prefix="b5-fast-v26",
    )
    prefix = _load_frozen_prefix(Path(prefix_file))
    cutoff = (
        settlement_cutoff
        if isinstance(settlement_cutoff, datetime)
        else _to_date(settlement_cutoff)
    )
    return _run_b5_on_tape(
        tape,
        prefix=prefix,
        eval_start=_to_date(eval_start),
        eval_end=_to_date(eval_end),
        settlement_cutoff=cutoff,
        opening_wealth=opening_wealth,
    )


def run_fast_b5_from_series(  # noqa: PLR0913
    *,
    prices: Mapping[str, Sequence[HistoricalBar]],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
    splits: Mapping[str, Sequence[HistoricalSplit]],
    prefix_file: Path,
    eval_start: date,
    eval_end: date,
    settlement_cutoff: date,
    opening_wealth: float = 1000.0,
) -> dict[str, Any]:
    """Run an O(N) in-memory B5 SPY/BIL replay directly from raw Historical* sequences."""
    tape = index_historical_series(
        prices=prices,
        dividends=dividends,
        splits=splits,
        instruments=B5_PAIR,
        include_settlements=True,
        source_pin="b5-fast-v26:in-memory",
    )
    prefix = _load_frozen_prefix(Path(prefix_file))
    cutoff = (
        settlement_cutoff
        if isinstance(settlement_cutoff, datetime)
        else _to_date(settlement_cutoff)
    )
    return _run_b5_on_tape(
        tape,
        prefix=prefix,
        eval_start=_to_date(eval_start),
        eval_end=_to_date(eval_end),
        settlement_cutoff=cutoff,
        opening_wealth=opening_wealth,
    )
