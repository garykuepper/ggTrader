"""Build hash-chained historical ETF capture ledgers and B5 SPY calibration prefixes."""

from __future__ import annotations

import hashlib
import json
import math
import os
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal

from ggTrader.lab.etf_capture import (
    CAPTURE_SCHEMA,
    INSTRUMENTS,
    PublishedRevision,
    _canonical,
    _utc,
    capture_raw,
    ledger_pin,
    verify_ledger,
)
from ggTrader.utils.io import write_json

MARKET_ZONE = ZoneInfo("America/New_York")
MORNING_CLOCK = time(8, 45)
EVENING_CLOCK = time(20, 30)
DEFAULT_ISSUERS: dict[str, str] = {
    "SPY": "state_street",
    "SSO": "proshares",
    "BIL": "state_street",
}
FORBIDDEN_PROSPECTIVE_DIRS = frozenset({"b5_option_a", "c8_option_a"})


@dataclass(frozen=True)
class HistoricalBar:
    """One daily raw OHLC bar slice (open and close) for a historical capture ledger."""

    session_date: date
    open_price: float
    close_price: float
    source_tag: str


@dataclass(frozen=True)
class HistoricalDividend:
    """One historical cash distribution with explicit tax components and basis tag."""

    ex_date: date
    pay_date: date
    cash_amount: float
    issuer: str
    eligible_fraction: float
    ordinary: float
    tax_basis: str
    record_date: date | None = None
    declaration_date: date | None = None
    stcg: float = 0.0
    ltcg: float = 0.0


@dataclass(frozen=True)
class HistoricalSplit:
    """One historical share split expressed as split_from old shares to split_to new shares."""

    effective_date: date
    split_from: float
    split_to: float
    issuer: str


@runtime_checkable
class EodhdHistoricalSource(Protocol):
    """Protocol stub for a future paid EODHD historical adapter (never called in $0 runs)."""

    def fetch_bars(self, symbol: str, start: date, end: date) -> list[HistoricalBar]:
        """Fetch raw daily open/close bars for symbol over [start, end]."""

    def fetch_dividends(self, symbol: str, start: date, end: date) -> list[HistoricalDividend]:
        """Fetch historical cash distributions for symbol over [start, end]."""

    def fetch_splits(self, symbol: str, start: date, end: date) -> list[HistoricalSplit]:
        """Fetch historical share splits for symbol over [start, end]."""


@dataclass(frozen=True)
class _PlannedRecord:
    """One queued capture record awaiting append to the hash-chained ledger."""

    instrument: str
    record_kind: str
    source: str
    source_id: str
    observed_at: datetime
    payload: dict[str, Any]


def validate_safe_historical_path(path: Path) -> Path:
    """Reject paths targeting the live prospective Option A capture directories."""
    candidate = Path(path)
    normalized = Path(os.path.normpath(str(candidate)))
    resolved = candidate.resolve()
    for view in (candidate, normalized, resolved):
        if any(part in FORBIDDEN_PROSPECTIVE_DIRS for part in view.parts):
            raise ValueError(f"Refusing to target live prospective Option A directory: {candidate}")
    return candidate


def portable_path(path: Path, root: Path) -> str:
    """Return a repo-relative POSIX path when inside root, else the raw string."""
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved.is_relative_to(root_resolved):
        return resolved.relative_to(root_resolved).as_posix()
    return str(path)


@lru_cache(maxsize=1)
def _nyse_calendar() -> mcal.MarketCalendar:
    """Return the cached NYSE calendar instance."""
    return mcal.get_calendar("NYSE")


def _nyse_sessions_between(start: date, end: date) -> tuple[date, ...]:
    """Return consecutive NYSE session dates from start through end inclusive."""
    if end < start:
        return ()
    schedule = _nyse_calendar().schedule(start_date=start, end_date=end)
    if schedule.empty:
        return ()
    return tuple(ts.date() for ts in schedule.index)


def _require_positive(value: float, label: str) -> float:
    """Validate that a numeric value is finite and strictly positive."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be finite and positive, got {value!r}")
    return float(value)


def _require_nonnegative(value: float, label: str) -> float:
    """Validate that a numeric value is finite and nonnegative."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative, got {value!r}")
    return float(value)


def _resolve_issuers(
    instruments: tuple[str, ...], issuers: Mapping[str, str] | None
) -> dict[str, str]:
    """Validate instruments against the capture manifest and resolve their issuer names."""
    if not instruments or len(set(instruments)) != len(instruments):
        raise ValueError("instruments must be a non-empty tuple of unique symbols")
    unknown = [sym for sym in instruments if sym not in INSTRUMENTS]
    if unknown:
        raise ValueError(f"instruments outside capture manifest: {unknown}")
    if issuers is None:
        return {sym: DEFAULT_ISSUERS[sym] for sym in instruments}
    resolved: dict[str, str] = {}
    for sym in instruments:
        name = issuers.get(sym, "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"missing issuer mapping for instrument {sym}")
        resolved[sym] = name.strip()
    return resolved


def _index_prices(
    prices: Mapping[str, Sequence[HistoricalBar]], instruments: tuple[str, ...]
) -> tuple[list[date], dict[str, dict[date, HistoricalBar]]]:
    """Index bars by symbol and date and enforce identical session calendars across instruments."""
    indexed: dict[str, dict[date, HistoricalBar]] = {}
    reference_dates: set[date] | None = None
    for symbol in instruments:
        bars = prices.get(symbol)
        if not bars:
            raise ValueError(f"missing price bars for instrument {symbol}")
        by_day: dict[date, HistoricalBar] = {}
        for bar in bars:
            _require_positive(bar.open_price, f"{symbol} open_price on {bar.session_date}")
            _require_positive(bar.close_price, f"{symbol} close_price on {bar.session_date}")
            if bar.session_date in by_day:
                raise ValueError(f"duplicate price bar for {symbol} on {bar.session_date}")
            by_day[bar.session_date] = bar
        days = set(by_day)
        if reference_dates is None:
            reference_dates = days
        elif days != reference_dates:
            raise ValueError(f"price session dates disagree across instruments ({symbol})")
        indexed[symbol] = by_day
    assert reference_dates is not None
    return sorted(reference_dates), indexed


def _index_splits(
    splits: Mapping[str, Sequence[HistoricalSplit]],
    instruments: tuple[str, ...],
    first_session: date,
    last_session: date,
    session_set: set[date],
) -> dict[tuple[str, date], HistoricalSplit]:
    """Validate and index in-window splits by (symbol, effective_date)."""
    indexed: dict[tuple[str, date], HistoricalSplit] = {}
    for symbol in instruments:
        for split in splits.get(symbol, ()):
            _require_positive(split.split_from, f"{symbol} split_from")
            _require_positive(split.split_to, f"{symbol} split_to")
            if not split.issuer.strip():
                raise ValueError(f"empty split issuer for {symbol} on {split.effective_date}")
            if split.effective_date < first_session or split.effective_date > last_session:
                continue
            if split.effective_date not in session_set:
                raise ValueError(
                    f"split effective_date {split.effective_date} for {symbol} "
                    "is not a captured price session"
                )
            key = (symbol, split.effective_date)
            if key in indexed:
                raise ValueError(f"duplicate split for {symbol} on {split.effective_date}")
            indexed[key] = split
    return indexed


def _index_dividends(
    dividends: Mapping[str, Sequence[HistoricalDividend]],
    instruments: tuple[str, ...],
    first_session: date,
    last_session: date,
    session_set: set[date],
) -> dict[tuple[str, date], list[HistoricalDividend]]:
    """Validate and index positive in-window cash distributions by (symbol, ex_date)."""
    indexed: dict[tuple[str, date], list[HistoricalDividend]] = defaultdict(list)
    for symbol in instruments:
        for div in dividends.get(symbol, ()):
            amount = _require_nonnegative(div.cash_amount, f"{symbol} cash_amount")
            _require_nonnegative(div.ordinary, f"{symbol} ordinary")
            _require_nonnegative(div.stcg, f"{symbol} stcg")
            _require_nonnegative(div.ltcg, f"{symbol} ltcg")
            frac = _require_nonnegative(div.eligible_fraction, f"{symbol} eligible_fraction")
            if frac > 1.0:
                raise ValueError(f"{symbol} eligible_fraction must be <= 1.0, got {frac}")
            if not div.issuer.strip() or not div.tax_basis.strip():
                raise ValueError(f"empty issuer or tax_basis for {symbol} on {div.ex_date}")
            if div.pay_date < div.ex_date:
                raise ValueError(
                    f"{symbol} dividend pay_date {div.pay_date} precedes ex_date {div.ex_date}"
                )
            if amount == 0.0:
                continue
            if div.ex_date < first_session or div.ex_date > last_session:
                continue
            if div.ex_date not in session_set:
                raise ValueError(
                    f"dividend ex_date {div.ex_date} for {symbol} is not a captured price session"
                )
            indexed[(symbol, div.ex_date)].append(div)
    return indexed


def _declaration_and_record_dates(div: HistoricalDividend) -> tuple[date, date]:
    """Compute validated declaration_date and record_date consistent with v25/v26 rules."""
    rec_day = min(div.record_date or div.ex_date, div.ex_date)
    cross_year = div.pay_date.year != div.ex_date.year
    supplied = div.declaration_date
    if supplied is not None and supplied <= rec_day:
        if not cross_year or (supplied.year == div.ex_date.year and supplied.month in (10, 11, 12)):
            return supplied, rec_day
    if cross_year:
        decl_day = max(
            date(div.ex_date.year, 10, 1),
            min(div.ex_date, rec_day) - timedelta(days=1),
        )
    else:
        decl_day = min(div.ex_date, rec_day) - timedelta(days=1)
    return decl_day, rec_day


def _classification_payload(
    ident: str, issuer: str, receipt_session: date, div: HistoricalDividend
) -> dict[str, Any]:
    """Build a modeled issuer classification record compatible with v25 and v26 accounting.

    ``research_accounting`` restricts the nested ``classification`` facts object to a fixed
    seven-key schema with ``ordinary=True``. Pre-2010 short-term capital gain rows (such as
    2008-2009 BIL STCG distributions) are conservatively modeled as unqualified ordinary income
    (taxed at the same 37% short-term rate) while preserving exact issuer ``ordinary``, ``stcg``,
    ``ltcg``, and ``tax_basis`` fields on the outer record payload.
    """
    rev = f"hist-cls-{ident}"
    is_qualified = div.eligible_fraction > 0.0 and div.stcg == 0.0
    character = "qualified" if is_qualified else "unqualified"
    effective_eligible = float(div.eligible_fraction) if is_qualified else 0.0
    facts = {
        "source": issuer,
        "revision": rev,
        "available": receipt_session.isoformat(),
        "ordinary": True,
        "eligible_fraction": effective_eligible,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    return {
        "event_id": ident,
        "source": issuer,
        "revision": rev,
        "tax_year": int(div.ex_date.year),
        "character": character,
        "eligible_fraction": effective_eligible,
        "ordinary": float(div.ordinary),
        "stcg": float(div.stcg),
        "ltcg": float(div.ltcg),
        "tax_basis": div.tax_basis,
        "classification": facts,
    }


def _plan_ledger_records(  # noqa: PLR0913
    sorted_sessions: list[date],
    bars_by_symbol: dict[str, dict[date, HistoricalBar]],
    splits_by_key: dict[tuple[str, date], HistoricalSplit],
    divs_by_key: dict[tuple[str, date], list[HistoricalDividend]],
    *,
    instruments: tuple[str, ...],
    issuer_map: dict[str, str],
    source_name: str,
    include_settlements: bool,
) -> list[_PlannedRecord]:
    """Build chronologically ordered capture records across all sessions and instruments."""
    settlements_by_key: dict[tuple[str, date], list[tuple[str, HistoricalDividend]]] = defaultdict(
        list
    )
    planned: list[_PlannedRecord] = []

    for session_date in sorted_sessions:
        session_str = session_date.isoformat()
        morning_dt = datetime.combine(session_date, MORNING_CLOCK, MARKET_ZONE)
        evening_dt = datetime.combine(session_date, EVENING_CLOCK, MARKET_ZONE)

        for symbol in instruments:
            issuer = issuer_map[symbol]
            split_ids: list[str] = []
            split = splits_by_key.get((symbol, session_date))
            if split is not None:
                ident = f"hist-split:{symbol}:{session_str}"
                ratio = float(split.split_to) / float(split.split_from)
                planned.append(
                    _PlannedRecord(
                        instrument=symbol,
                        record_kind="split",
                        source="massive",
                        source_id=ident,
                        observed_at=morning_dt,
                        payload={
                            "event_id": ident,
                            "id": ident,
                            "execution_date": session_str,
                            "effective_date": session_str,
                            "split_from": float(split.split_from),
                            "split_to": float(split.split_to),
                            "ratio": float(ratio),
                            "issuer": split.issuer,
                            "cash_in_lieu": False,
                        },
                    )
                )
                split_ids.append(ident)

            div_ids: list[str] = []
            for idx, div in enumerate(divs_by_key.get((symbol, session_date), ())):
                ident = f"hist-div:{symbol}:{session_str}:{idx}"
                pay_str = div.pay_date.isoformat()
                decl_day, rec_day = _declaration_and_record_dates(div)
                cross_year = div.pay_date.year != div.ex_date.year
                planned.append(
                    _PlannedRecord(
                        instrument=symbol,
                        record_kind="distribution",
                        source="massive",
                        source_id=ident,
                        observed_at=morning_dt,
                        payload={
                            "id": ident,
                            "event_id": ident,
                            "ticker": symbol,
                            "ex_dividend_date": session_str,
                            "effective_date": session_str,
                            "pay_date": pay_str,
                            "record_date": rec_day.isoformat(),
                            "declaration_date": decl_day.isoformat(),
                            "amount": float(div.cash_amount),
                            "cash_amount": float(div.cash_amount),
                            "tax_character": div.tax_basis,
                            "ordinary": float(div.ordinary),
                            "stcg": float(div.stcg),
                            "ltcg": float(div.ltcg),
                            "eligible_fraction": float(div.eligible_fraction),
                        },
                    )
                )
                planned.append(
                    _PlannedRecord(
                        instrument=symbol,
                        record_kind="payable",
                        source=issuer,
                        source_id=ident,
                        observed_at=morning_dt,
                        payload={
                            "event_id": ident,
                            "pay_date": pay_str,
                            "record_date": rec_day.isoformat(),
                            "declaration_date": decl_day.isoformat(),
                            "dividend": float(div.cash_amount),
                        },
                    )
                )
                if cross_year and decl_day.year == div.ex_date.year:
                    planned.append(
                        _PlannedRecord(
                            instrument=symbol,
                            record_kind="declaration",
                            source=issuer,
                            source_id=f"hist-decl:{ident}",
                            observed_at=morning_dt,
                            payload={
                                "event_id": ident,
                                "declaration_date": decl_day.isoformat(),
                            },
                        )
                    )
                div_ids.append(ident)
                if include_settlements:
                    pos = bisect_left(sorted_sessions, div.pay_date)
                    if pos < len(sorted_sessions):
                        settlements_by_key[(symbol, sorted_sessions[pos])].append((ident, div))

            for stream, event_ids in (("split", split_ids), ("distribution", div_ids)):
                planned.append(
                    _PlannedRecord(
                        instrument=symbol,
                        record_kind="action_coverage",
                        source="massive",
                        source_id=f"{stream}:{session_str}",
                        observed_at=morning_dt,
                        payload={
                            "stream": stream,
                            "start_date": session_str,
                            "end_date": session_str,
                            "complete": True,
                            "events": sorted(event_ids),
                        },
                    )
                )

            if include_settlements:
                for ident, div in settlements_by_key.get((symbol, session_date), ()):
                    planned.append(
                        _PlannedRecord(
                            instrument=symbol,
                            record_kind="receipt",
                            source="massive",
                            source_id=f"hist-rcpt:{ident}",
                            observed_at=morning_dt,
                            payload={
                                "event_id": ident,
                                "actual_date": session_str,
                                "pay_date": div.pay_date.isoformat(),
                                "receipt_id": f"hist-receipt:{ident}",
                                "revision": "historical_modeled",
                                "observed_per_share": float(div.cash_amount),
                            },
                        )
                    )
                    planned.append(
                        _PlannedRecord(
                            instrument=symbol,
                            record_kind="classification",
                            source=issuer,
                            source_id=f"hist-cls:{ident}",
                            observed_at=morning_dt,
                            payload=_classification_payload(ident, issuer, session_date, div),
                        )
                    )

        for symbol in instruments:
            bar = bars_by_symbol[symbol][session_date]
            planned.append(
                _PlannedRecord(
                    instrument=symbol,
                    record_kind="price",
                    source="massive",
                    source_id=session_str,
                    observed_at=evening_dt,
                    payload={
                        "adjusted": False,
                        "price_basis": "raw",
                        "session_date": session_str,
                        "o": float(bar.open_price),
                        "c": float(bar.close_price),
                        "historical_source": source_name,
                        "source_tag": bar.source_tag,
                    },
                )
            )

    return planned


def _write_ledger_records(
    ledger_root: Path, planned: Sequence[_PlannedRecord]
) -> list[dict[str, Any]]:
    """Persist planned records using capture_raw format in O(N) time and verify the full chain."""
    if not planned:
        raise ValueError("cannot build an empty historical ledger")
    first = planned[0]
    first_raw = _canonical(first.payload)
    first_digest = hashlib.sha256(first_raw).hexdigest()
    first_record = capture_raw(
        ledger_root,
        instrument=first.instrument,
        record_kind=first.record_kind,
        source=first.source,
        source_id=first.source_id,
        observed_at=first.observed_at,
        raw=first_raw,
        publication=PublishedRevision(published_at=first.observed_at, raw_sha256=first_digest),
    )
    records = [first_record]
    if len(planned) == 1:
        return records

    manifest_sha256 = first_record["manifest_sha256"]
    previous = first_record["record_sha256"]
    blobs_dir = ledger_root / "blobs"
    written_digests = {first_digest}
    ledger_path = ledger_root / "observations.jsonl"

    with ledger_path.open("ab") as stream:
        for item in planned[1:]:
            raw = _canonical(item.payload)
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in written_digests:
                blob_path = blobs_dir / digest
                if not blob_path.exists():
                    blob_path.write_bytes(raw)
                written_digests.add(digest)
            observed_utc = _utc(item.observed_at)
            record: dict[str, Any] = {
                "schema": CAPTURE_SCHEMA,
                "instrument": item.instrument,
                "record_kind": item.record_kind,
                "source": item.source,
                "source_id": item.source_id,
                "observed_at_utc": observed_utc.isoformat(),
                "published_at_utc": observed_utc.isoformat(),
                "published_revision_sha256": digest,
                "manifest_sha256": manifest_sha256,
                "raw_blob": f"blobs/{digest}",
                "raw_sha256": digest,
                "previous_record_sha256": previous,
            }
            record["record_sha256"] = hashlib.sha256(_canonical(record)).hexdigest()
            stream.write(_canonical(record) + b"\n")
            previous = record["record_sha256"]
            records.append(record)
        stream.flush()
        os.fsync(stream.fileno())
    return records


def build_historical_ledger(  # noqa: PLR0913
    ledger_root: Path,
    pin_file: Path,
    *,
    prices: Mapping[str, Sequence[HistoricalBar]],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
    splits: Mapping[str, Sequence[HistoricalSplit]],
    source_name: str,
    instruments: tuple[str, ...],
    include_settlements: bool = True,
    issuers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a fresh, verified hash-chained capture ledger and atomic sidecar pin JSON."""
    safe_root = validate_safe_historical_path(ledger_root)
    safe_pin = validate_safe_historical_path(pin_file)
    if safe_root.exists() and any(safe_root.iterdir()):
        raise ValueError(f"historical ledger_root must be empty: {safe_root}")

    issuer_map = _resolve_issuers(instruments, issuers)
    sorted_sessions, bars_by_symbol = _index_prices(prices, instruments)
    first_session, last_session = sorted_sessions[0], sorted_sessions[-1]
    session_set = set(sorted_sessions)

    splits_by_key = _index_splits(splits, instruments, first_session, last_session, session_set)
    divs_by_key = _index_dividends(dividends, instruments, first_session, last_session, session_set)

    planned = _plan_ledger_records(
        sorted_sessions,
        bars_by_symbol,
        splits_by_key,
        divs_by_key,
        instruments=instruments,
        issuer_map=issuer_map,
        source_name=source_name,
        include_settlements=include_settlements,
    )
    records = _write_ledger_records(safe_root, planned)
    pin = ledger_pin(records)
    verify_ledger(safe_root, expected_pin=pin)
    updated_at = datetime.now(timezone.utc).isoformat()
    write_json(safe_pin, {"ledger_pin": pin, "updated_at": updated_at}, strict=True)
    return pin


def build_spy_calibration_prefix(
    bars: Sequence[HistoricalBar],
    dividends: Sequence[HistoricalDividend],
    splits: Sequence[HistoricalSplit],
    *,
    eval_start: date,
    out_path: Path,
    count: int = 273,
) -> Path:
    """Write the frozen 273-close SPY calibration prefix ending strictly before eval_start."""
    safe_out = validate_safe_historical_path(out_path)
    if count < 2:
        raise ValueError(f"calibration prefix count must be >= 2, got {count}")

    by_day: dict[date, HistoricalBar] = {}
    for bar in bars:
        if bar.session_date >= eval_start:
            continue
        _require_positive(bar.close_price, f"SPY close_price on {bar.session_date}")
        if bar.session_date in by_day:
            raise ValueError(f"duplicate SPY bar on {bar.session_date}")
        by_day[bar.session_date] = bar

    eligible = [by_day[day] for day in sorted(by_day)]
    if len(eligible) < count:
        raise ValueError(
            f"need at least {count} SPY closes strictly before {eval_start}, got {len(eligible)}"
        )

    window = eligible[-count:]
    sessions = tuple(bar.session_date for bar in window)
    expected_sessions = _nyse_sessions_between(sessions[0], sessions[-1])
    if sessions != expected_sessions:
        raise ValueError(
            "SPY calibration prefix sessions must be consecutive NYSE trading sessions"
        )

    split_ratios: dict[date, float] = {}
    for split in splits:
        old = _require_positive(split.split_from, "SPY split_from")
        new = _require_positive(split.split_to, "SPY split_to")
        split_ratios[split.effective_date] = split_ratios.get(split.effective_date, 1.0) * (
            new / old
        )

    div_cash: dict[date, float] = defaultdict(float)
    for div in dividends:
        amount = _require_nonnegative(div.cash_amount, "SPY dividend cash_amount")
        div_cash[div.ex_date] += amount

    returns: list[float] = []
    for idx in range(1, count):
        day = window[idx].session_date
        ratio = split_ratios.get(day, 1.0)
        cash_div = div_cash.get(day, 0.0)
        ret = (float(window[idx].close_price) * ratio + cash_div) / float(
            window[idx - 1].close_price
        ) - 1.0
        if not math.isfinite(ret) or ret <= -1.0:
            raise ValueError(f"invalid SPY total return {ret!r} on {day}")
        returns.append(ret)

    session_strs = [day.isoformat() for day in sessions]
    canonical = json.dumps(
        {"sessions": session_strs, "returns": returns},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    write_json(
        safe_out,
        {"sessions": session_strs, "returns": returns, "sha256": digest},
        strict=True,
    )
    return safe_out
