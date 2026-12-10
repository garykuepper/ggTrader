"""Resolve prospective ETF capture evidence into atomic accounting sessions."""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pandas_market_calendars import get_calendar

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import (
    ActionCoverageV1,
    CaptureError,
    _read_action_coverage_from_records,
    _select_matching_revision,
    _select_revision_from_records,
    _utc,
    _verified_blob,
    decision_available_at,
    require_as_of,
    verify_ledger,
)
from ggTrader.lab.etf_provider_contract import (
    _nonnegative_number,
    _positive_number,
    _provider_date,
    normalize_massive_distribution,
    normalize_massive_split,
    raw_massive_prices,
    require_payable_date,
)
from ggTrader.lab.research_accounting import ResearchAccounting
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.lab.research_accounting_journal import (
    JournalBlocked,
    validate_c8_session,
    validate_command,
)

_C8_ISSUERS = {"SPY": "state_street", "SSO": "proshares"}
_B5_ISSUERS = {"SPY": "state_street", "BIL": "state_street"}
# Keep the legacy C8 issuer map exported for massive_c8_client callers.
_ISSUERS = _C8_ISSUERS
_MARKET_TIME = ZoneInfo("America/New_York")
_B5_COST_RATE = 0.0005
_B5_COST_TOLERANCE = 1e-9
_COMMAND_DATES = {
    "audit": "day",
    "begin_terminal": "day",
    "classify": "day",
    "classify_in_year_ric": "payment_date",
    "classify_ric": "payment_date",
    "close_and_fund": "payment_date",
    "close_year": "day",
    "enable_conservative_ric": "day",
    "entitle": "ex_date",
    "fill": "day",
    "mark": "day",
    "observe_ric": "observed_date",
    "receive": "day",
    "split": "day",
    "terminal_liquidate": "day",
}
_CLASSIFICATIONS = {"classify", "classify_ric", "classify_in_year_ric"}
_SETTLEMENTS = {*_CLASSIFICATIONS, "receive", "observe_ric"}
_FUNDING = {"close_and_fund", "classify_ric", "classify_in_year_ric", "settle_tax"}
_TERMINAL = {"begin_terminal", "terminal_liquidate"}
_B5_COMMAND_DATES = {
    **{kind: field for kind, field in _COMMAND_DATES.items() if kind != "close_and_fund"},
    "assess_year": "day",
    "settle_tax": "day",
}
_B5_COMMAND_ORDER = {
    "entitle": 0,
    "split": 1,
    "enable_conservative_ric": 2,
    "settle_tax": 3,
    "fill": 4,
    "assess_year": 6,
    "mark": 7,
    "close_year": 8,
    "begin_terminal": 8,
    "terminal_liquidate": 8,
    "audit": 9,
}


@dataclass(frozen=True)
class VerifiedSessionBundle:
    """A session's raw prices and actions selected from a fully pinned ledger."""

    session_date: date
    decision_at: datetime
    ledger_pin: dict[str, Any]
    prices: dict[str, tuple[float, float]]
    splits: tuple[dict[str, Any], ...]
    distributions: tuple[dict[str, Any], ...]
    classifications: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SessionActions:
    """Corporate action and settlement evidence selected at one cutoff."""

    splits: tuple[dict[str, Any], ...]
    distributions: tuple[dict[str, Any], ...]
    receipts: tuple[dict[str, Any], ...]
    classifications: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class B5SessionBundle:
    """A SPY/BIL session with separate opening, closing, and price evidence."""

    session_date: date
    open_decision_at: datetime
    close_decision_at: datetime
    ledger_pin: dict[str, Any]
    prices: dict[str, tuple[float, float]]
    morning_actions: SessionActions
    evening_actions: SessionActions
    price_decision_at: datetime | None = None


def _read_row(root: Path, record: dict[str, Any], cutoff: datetime) -> dict[str, Any]:
    """Require current access to the exact JSON object selected by its digest."""
    require_as_of(record, cutoff, prospective=True)
    try:
        row = json.loads(_verified_blob(root, record))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CaptureError(f"invalid provider JSON: {record['source_id']}") from exc
    if not isinstance(row, dict):
        raise CaptureError(f"provider row must be an object: {record['source_id']}")
    return row


def _approved_source(record: dict[str, Any], issuers: dict[str, str]) -> bool:
    """Recognize Massive and the owner-approved issuer for this instrument."""
    instrument = record["instrument"]
    return instrument in issuers and record["source"] in ("massive", issuers[instrument])


def _event_id(row: dict[str, Any], record: dict[str, Any]) -> str:
    """Bind supplemental records to a nonempty canonical economic identity."""
    ident = row.get("event_id", record["source_id"])
    if not isinstance(ident, str) or not ident or ident != ident.strip():
        raise CaptureError("invalid economic event ID")
    return ident


def _supplements(
    root: Path, records: list[dict[str, Any]], cutoff: datetime, issuers: dict[str, str]
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index eligible payable, receipt and issuer revisions by their economic event."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        kind, instrument, source, source_id = (
            record[key] for key in ("record_kind", "instrument", "source", "source_id")
        )
        if (
            kind in ("payable", "receipt", "classification")
            and _approved_source(record, issuers)
            and (kind != "classification" or source == issuers[instrument])
            and decision_available_at(record, prospective=True) <= cutoff
        ):
            groups.setdefault((kind, instrument, source, source_id), []).append(record)

    selected = {}
    for (kind, instrument, source, _), revisions in groups.items():
        record = _select_matching_revision(revisions, cutoff, prospective=True)
        row = _read_row(root, record, cutoff)
        if source != "massive" and "event_id" not in row:
            raise CaptureError(f"issuer {kind} requires an explicit economic event ID")
        ident = _event_id(row, record)
        key = (kind, instrument, ident)
        if key in selected:
            raise CaptureError(f"duplicate {kind} evidence for {instrument}:{ident}")
        selected[key] = {
            **row,
            "instrument": instrument,
            "event_id": ident,
            "source": source,
            "record_sha256": record["record_sha256"],
            "available_at": decision_available_at(record, prospective=True),
        }
    return selected


def _normalize_distribution(
    row: dict[str, Any], evidence: dict[str, Any], payable: dict[str, Any] | None, cutoff: datetime
) -> dict[str, Any]:
    """Reconcile the amount and ex-date with separately attributable payable evidence."""
    if payable is None:
        payable = {**evidence, "pay_date": row.get("pay_date")}
    elif row.get("pay_date") is not None and row["pay_date"] != payable.get("pay_date"):
        raise CaptureError("provider and issuer payable dates disagree")
    terms = {**evidence, "source": payable["source"], "ex_date": row.get("ex_dividend_date")}
    pay_date = require_payable_date(
        terms, {**payable, "payable_date": payable.get("pay_date")}, as_of=cutoff
    )
    distribution = normalize_massive_distribution({**row, "pay_date": pay_date.isoformat()})
    if (
        row.get("effective_date") != distribution.ex_date.isoformat()
        or row.get("amount") != distribution.per_share
    ):
        raise CaptureError("distribution does not match the covered action")
    return {
        **evidence,
        "ex_date": distribution.ex_date.isoformat(),
        "pay_date": pay_date.isoformat(),
        "per_share": distribution.per_share,
        "payable_record_sha256": payable["record_sha256"],
    }


def _b5_distribution_terms(
    row: dict[str, Any], payable: dict[str, Any] | None, dist: dict[str, Any]
) -> dict[str, Any]:
    """Bind B5 distribution issuer type and cross-year RIC facts to verified evidence."""
    cross_year = dist["pay_date"][:4] != dist["ex_date"][:4]
    if not cross_year:
        return {**dist, "issuer": "ric_in_year", "ric_facts": None}
    availability = [dist["available_at"]]
    if row.get("pay_date") is None and payable is not None:
        availability.append(payable["available_at"])
    terms: dict[str, str] = {}
    for field, label in (
        ("declaration_date", "declaration date"),
        ("record_date", "record date"),
    ):
        raw_val = row.get(field)
        pay_val = None if payable is None else payable.get(field)
        if raw_val is not None and pay_val is not None and raw_val != pay_val:
            raise CaptureError(f"provider and issuer {label}s disagree")
        if raw_val is None and pay_val is not None and payable is not None:
            availability.append(payable["available_at"])
        chosen = raw_val if raw_val is not None else pay_val
        terms[field] = _provider_date(chosen, label).isoformat()
    raw_cash = row.get("earliest_cash_date")
    pay_cash = None if payable is None else payable.get("earliest_cash_date")
    if raw_cash is not None and pay_cash is not None and raw_cash != pay_cash:
        raise CaptureError("provider and issuer earliest cash dates disagree")
    if raw_cash is None and pay_cash is not None and payable is not None:
        availability.append(payable["available_at"])
    earliest_raw = raw_cash if raw_cash is not None else pay_cash
    earliest = (
        dist["pay_date"]
        if earliest_raw is None
        else _provider_date(earliest_raw, "earliest cash date").isoformat()
    )
    known = max(availability).astimezone(_MARKET_TIME).date().isoformat()
    return {
        **dist,
        "issuer": "ric",
        "ric_facts": {
            "declaration": terms["declaration_date"],
            "record": terms["record_date"],
            "known_date": known,
            "earliest_cash_date": earliest,
        },
    }


def _covered_actions(
    root: Path,
    coverage: ActionCoverageV1,
    records: dict[str, dict[str, Any]],
    supplements: dict[tuple[str, str, str], dict[str, Any]],
    issuers: dict[str, str],
    *,
    b5: bool,
) -> dict[str, list[dict[str, Any]]]:
    """Normalize every claimed action and reject duplicate economic identities."""
    actions: dict[str, list[dict[str, Any]]] = {"split": [], "distribution": []}
    seen: set[tuple[str, str]] = set()
    for stream in coverage.streams:
        if not _approved_source(stream.coverage, issuers):
            raise CaptureError("action coverage uses an unapproved source")
        for identity in stream.actions:
            record = records[identity["record_sha256"]]
            row = _read_row(root, record, coverage.decision_at)
            ident = _event_id(row, record)
            if (stream.stream, ident) in seen:
                raise CaptureError(f"duplicate {stream.stream} event ID: {ident}")
            seen.add((stream.stream, ident))
            evidence = {
                **identity,
                "event_id": ident,
                "available_at": decision_available_at(record, prospective=True),
            }
            if stream.stream == "split":
                if b5 and row.get("cash_in_lieu", False) is not False:
                    raise CaptureError("B5 split cash-in-lieu evidence is unsupported")
                split = normalize_massive_split(row)
                if row.get("effective_date") != split.session_date.isoformat() or (
                    row.get("ratio") != split.ratio
                ):
                    raise CaptureError("provider split ratio or date does not match coverage")
                actions["split"].append({**evidence, "ratio": split.ratio})
            else:
                payable = supplements.get(("payable", record["instrument"], ident))
                if (
                    b5
                    and payable is not None
                    and ("dividend" in payable and payable["dividend"] != row.get("cash_amount"))
                ):
                    raise CaptureError("provider and issuer distribution amounts disagree")
                dist = _normalize_distribution(row, evidence, payable, coverage.decision_at)
                actions["distribution"].append(
                    _b5_distribution_terms(row, payable, dist) if b5 else dist
                )
    return actions


def resolve_c8_session_bundle(
    ledger_root: Path,
    *,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...],
    session_date: date,
    decision_at: datetime,
) -> VerifiedSessionBundle:
    """Verify the entire capture before resolving the session at a prospective cutoff."""
    return resolve_c8_session_bundles(
        ledger_root,
        expected_pin=expected_pin,
        instruments=instruments,
        sessions=((session_date, decision_at),),
    )[0]


def resolve_c8_session_bundles(
    ledger_root: Path,
    *,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...],
    sessions: Sequence[tuple[date, datetime]],
) -> tuple[VerifiedSessionBundle, ...]:
    """Resolve sessions in input order from a single verified capture."""
    _require_pair(instruments, _C8_ISSUERS, "C8")
    records = verify_ledger(ledger_root, expected_pin=expected_pin)
    result = []
    for session_date, decision_at in sessions:
        cutoff = _utc(decision_at)
        prices = _resolve_prices(ledger_root, records, instruments, session_date, cutoff)
        actions = _resolve_actions(
            ledger_root, records, instruments, session_date, cutoff, _C8_ISSUERS
        )
        result.append(
            VerifiedSessionBundle(
                session_date,
                cutoff,
                dict(expected_pin),
                prices,
                actions.splits,
                actions.distributions + actions.receipts,
                actions.classifications,
            )
        )
    return tuple(result)


def _require_pair(instruments: Sequence[str], issuers: dict[str, str], label: str) -> None:
    """Reject missing, duplicate or extra instruments before selecting evidence."""
    if len(instruments) != len(issuers) or set(instruments) != set(issuers):
        raise CaptureError(f"{label} requires exactly {' and '.join(issuers)}")


def _resolve_actions(  # noqa: PLR0913
    ledger_root: Path,
    records: list[dict[str, Any]],
    instruments: tuple[str, ...],
    session_date: date,
    cutoff: datetime,
    issuers: dict[str, str],
) -> SessionActions:
    """Verify action coverage and select the settlement evidence available with it."""
    coverage = _read_action_coverage_from_records(
        ledger_root,
        records,
        requested_start=session_date,
        requested_end=session_date,
        cutoff=cutoff,
        prefer_first=True,
        instruments=instruments,
        prospective=True,
    )
    supplements = _supplements(ledger_root, records, cutoff, issuers)
    actions = _covered_actions(
        ledger_root,
        coverage,
        {item["record_sha256"]: item for item in records},
        supplements,
        issuers,
        b5=issuers == _B5_ISSUERS,
    )
    return _session_actions(supplements, tuple(actions["split"]), tuple(actions["distribution"]))


def _session_actions(
    supplements: dict[tuple[str, str, str], dict[str, Any]],
    splits: tuple[dict[str, Any], ...] = (),
    distributions: tuple[dict[str, Any], ...] = (),
) -> SessionActions:
    """Expose receipts and classifications separately from covered ex-date actions."""
    return SessionActions(
        splits,
        distributions,
        tuple(
            {**row, "record_kind": "receipt"}
            for (kind, _, _), row in supplements.items()
            if kind == "receipt"
        ),
        tuple(row for (kind, _, _), row in supplements.items() if kind == "classification"),
    )


def _resolve_prices(
    ledger_root: Path,
    records: list[dict[str, Any]],
    instruments: tuple[str, ...],
    session_date: date,
    cutoff: datetime,
    *,
    enforce_close: bool = False,
) -> dict[str, tuple[float, float]]:
    """Read each instrument's exact as-traded open and close at the price cutoff."""
    close_utc = _nyse_close(session_date) if enforce_close else None
    prices = {}
    for instrument in instruments:
        record = _select_revision_from_records(
            records,
            instrument=instrument,
            source="massive",
            source_id=session_date.isoformat(),
            record_kind="price",
            cutoff=cutoff,
            prospective=True,
        )
        if close_utc is not None and decision_available_at(record, prospective=True) < close_utc:
            raise CaptureError(f"{instrument} price evidence precedes the close on {session_date}")
        prices[instrument] = raw_massive_prices(
            _read_row(ledger_root, record, cutoff), session_date=session_date
        )
    return prices


@lru_cache(maxsize=256)
def _nyse_close(session: date) -> datetime:
    """Return the scheduled NYSE regular or early close in UTC for session."""
    schedule = get_calendar("NYSE").schedule(start_date=session, end_date=session)
    if schedule.empty:
        raise CaptureError(f"{session} is not an NYSE session")
    return _utc(schedule.iloc[0]["market_close"].to_pydatetime())


def _b5_cutoff(session: date, supplied: datetime, expected_time: time) -> datetime:
    """Pin a cutoff to its scheduled Eastern wall time on a real NYSE session."""
    _nyse_close(session)
    expected = datetime.combine(session, expected_time, _MARKET_TIME)
    if not isinstance(supplied, datetime) or _utc(supplied) != _utc(expected):
        raise CaptureError(f"B5 cutoff must be {expected_time:%H:%M} ET on {session}")
    return _utc(supplied)


@lru_cache(maxsize=256)
def _next_nyse_session(session: date) -> date:
    """Return the consecutive NYSE session following session."""
    days = tuple(
        ts.date() for ts in get_calendar("NYSE").valid_days(session, session + timedelta(days=14))
    )
    if len(days) < 2 or days[0] != session:
        raise CaptureError(f"{session} is not followed by an NYSE session")
    return days[1]


def _b5_price_cutoff(session: date, supplied: datetime) -> datetime:
    """Allow 20:30 ET on session or the 09:00 ET next-NYSE-session fallback."""
    primary = datetime.combine(session, time(20, 30), _MARKET_TIME)
    if isinstance(supplied, datetime) and _utc(supplied) == _utc(primary):
        return _utc(supplied)
    fallback_day = _next_nyse_session(session)
    fallback = datetime.combine(fallback_day, time(9), _MARKET_TIME)
    if not isinstance(supplied, datetime) or _utc(supplied) != _utc(fallback):
        raise CaptureError(
            f"B5 price cutoff must be 20:30 ET on {session} or 09:00 ET on {fallback_day}"
        )
    return _utc(supplied)


def resolve_b5_session_bundle(
    ledger_root: Path,
    *,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...],
    session_date: date,
    open_decision_at: datetime,
    close_decision_at: datetime,
    price_decision_at: datetime | None = None,
) -> B5SessionBundle:
    """Resolve one SPY/BIL session at its pinned morning, evening, and price cutoffs."""
    item = (
        (session_date, open_decision_at, close_decision_at)
        if price_decision_at is None
        else (session_date, open_decision_at, close_decision_at, price_decision_at)
    )
    return resolve_b5_session_bundles(
        ledger_root,
        expected_pin=expected_pin,
        instruments=instruments,
        sessions=(item,),
    )[0]


def resolve_b5_session_bundles(
    ledger_root: Path,
    *,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...],
    sessions: Sequence[tuple[date, datetime, datetime] | tuple[date, datetime, datetime, datetime]],
) -> tuple[B5SessionBundle, ...]:
    """Resolve SPY/BIL sessions in input order from one verified capture."""
    _require_pair(instruments, _B5_ISSUERS, "B5")
    records = verify_ledger(ledger_root, expected_pin=expected_pin)
    result = []
    for item in sessions:
        if len(item) == 3:
            session, opening, closing = item
            price_cutoff = closing
        elif len(item) == 4:
            session, opening, closing, price_cutoff = item
        else:
            raise CaptureError("B5 session tuple must have 3 or 4 items")
        morning = _b5_cutoff(session, opening, time(9))
        evening = _b5_cutoff(session, closing, time(20, 30))
        price_at = _b5_price_cutoff(session, price_cutoff)
        actions = _resolve_actions(ledger_root, records, instruments, session, morning, _B5_ISSUERS)
        late = {
            key: row
            for key, row in _supplements(ledger_root, records, evening, _B5_ISSUERS).items()
            if row["available_at"] > morning
        }
        result.append(
            B5SessionBundle(
                session,
                morning,
                evening,
                dict(expected_pin),
                _resolve_prices(
                    ledger_root, records, instruments, session, price_at, enforce_close=True
                ),
                actions,
                _session_actions(late),
                price_at,
            )
        )
    return tuple(result)


def _require_prices(
    supplied: Any, expected: dict[str, tuple[float, float]], *, at_close: bool
) -> None:
    """Pin each execution or valuation reference to the verified raw session price."""
    if not isinstance(supplied, dict) or any(
        not isinstance(symbol, str)
        or symbol not in expected
        or _positive_number(price, "command price") != expected[symbol][int(at_close)]
        for symbol, price in supplied.items()
    ):
        raise CaptureError("command price does not match the verified session price")


def _require_b5_cost(side: str, gross: float, cost: float) -> None:
    """Verify the fee and slippage charged against raw notional."""
    if side == "buy":
        expected = gross * ((1 + _B5_COST_RATE) ** 2 - 1)
    elif side == "sell":
        expected = gross * (1 - (1 - _B5_COST_RATE) ** 2)
    else:
        raise CaptureError("B5 execution cost requires a buy or sell side")
    if not math.isclose(cost, expected, rel_tol=0, abs_tol=_B5_COST_TOLERANCE):
        raise CaptureError("B5 execution cost does not match 5 bps fee and 5 bps slippage")


def _execution_inputs(
    kind: str, inputs: dict[str, Any], bundle: VerifiedSessionBundle | B5SessionBundle
) -> None:
    """Validate prices and explicit costs for all supported trading surfaces."""
    if kind == "fill":
        symbol = inputs.get("symbol")
        if not isinstance(symbol, str):
            raise CaptureError("invalid fill symbol")
        _require_prices({symbol: inputs.get("price")}, bundle.prices, at_close=False)
        cost = _positive_number(inputs.get("cost"), "fill cost")
        if isinstance(bundle, B5SessionBundle):
            quantity = _positive_number(inputs.get("qty"), "fill quantity")
            _require_b5_cost(inputs.get("side"), quantity * bundle.prices[symbol][0], cost)
    if kind in _TERMINAL:
        prices, costs = inputs.get("prices"), inputs.get("costs")
        _require_prices(prices, bundle.prices, at_close=True)
        if not isinstance(costs, dict) or costs.keys() != prices.keys():
            raise CaptureError("explicit terminal costs must match the sold symbols")
        for cost in costs.values():
            _positive_number(cost, "terminal cost")
    if kind == "mark":
        _require_prices(inputs.get("prices"), bundle.prices, at_close=True)
        if inputs.get("price_basis", "raw") != "raw":
            raise CaptureError("mark requires a raw price basis")
    if kind in _FUNDING:
        _funding_inputs(inputs, bundle)


def _funding_inputs(
    inputs: dict[str, Any], bundle: VerifiedSessionBundle | B5SessionBundle
) -> None:
    """Bind each funding sale to the session's raw opening price."""
    if inputs.get("close_mark") is not None:
        raise CaptureError("use the prior session's verified mark before tax funding")
    sales = inputs.get("sales", [])
    if not isinstance(sales, list):
        raise CaptureError("funding sales must be a list")
    for sale in sales:
        if (
            not isinstance(sale, dict)
            or not isinstance(sale.get("symbol"), str)
            or sale.get("date") != bundle.session_date.isoformat()
        ):
            raise CaptureError("funding sale must use the bundle's verified session")
        symbol = sale["symbol"]
        _require_prices({symbol: sale.get("price")}, bundle.prices, at_close=False)
        cost = _positive_number(sale.get("cost"), "funding sale cost")
        if isinstance(bundle, B5SessionBundle):
            quantity = _positive_number(sale.get("qty"), "funding sale quantity")
            _require_b5_cost("sell", quantity * bundle.prices[symbol][0], cost)


def _b5_entitlement_matches(inputs: dict[str, Any], item: dict[str, Any]) -> bool:
    """Require B5 entitlement issuer and cross-year facts to match verified evidence."""
    expected_issuer = item.get("issuer") or (
        "ric" if item["pay_date"][:4] != item["ex_date"][:4] else "ric_in_year"
    )
    if inputs.get("issuer") != expected_issuer:
        return False
    if "ric_facts" in item:
        return inputs.get("ric_facts") == item.get("ric_facts")
    if expected_issuer == "ric":
        return isinstance(inputs.get("ric_facts"), dict)
    return inputs.get("ric_facts") is None


def _action_commands(commands: list[dict[str, Any]], actions: SessionActions, *, b5: bool) -> None:
    """Require every covered ex-date action once before the session's trades."""
    splits = {}
    for item in actions.splits:
        if item["instrument"] in splits:
            raise CaptureError("duplicate split for instrument in session")
        splits[item["instrument"]] = item["ratio"]
    entitlements = {item["event_id"]: item for item in actions.distributions}
    trading = False
    for command in commands:
        kind, inputs = command["kind"], command["inputs"]
        trading |= kind in {"fill", "mark", *_TERMINAL, *_FUNDING}
        if kind == "split":
            if b5 and "cash_in_lieu" in inputs:
                raise CaptureError("B5 split cash-in-lieu commands are unsupported")
            ratio = _positive_number(inputs.get("ratio"), "command split ratio")
            if trading or splits.pop(inputs.get("symbol"), None) != ratio:
                raise CaptureError("split must match verified evidence and precede trading")
        if kind == "entitle":
            ident = inputs.get("ident")
            item = entitlements.pop(ident, None)
            if (
                trading
                or item is None
                or any(
                    inputs.get(key) != item[field]
                    for key, field in (
                        ("symbol", "instrument"),
                        ("per_share", "per_share"),
                        ("pay_date", "pay_date"),
                        ("ex_date", "ex_date"),
                    )
                )
                or inputs.get("economic_id", ident) != ident
                or (b5 and not _b5_entitlement_matches(inputs, item))
            ):
                raise CaptureError("entitlement must match a unique verified distribution")
    if splits or entitlements:
        raise CaptureError("missing covered split or entitlement command")


def _settlement_binding(  # noqa: PLR0913
    kind: str,
    inputs: dict[str, Any],
    actions: SessionActions,
    session: date,
    cutoff: datetime,
    *,
    b5: bool,
) -> tuple[dict[str, Any], tuple[str, float, float] | None]:
    """Match receipt and classification facts before submitting to accounting."""
    rows = actions.classifications if kind in _CLASSIFICATIONS else actions.receipts
    matches = [
        row
        for row in rows
        if row["event_id"] == inputs.get("ident")
        and row["available_at"] <= cutoff
        and (kind == "receive" or row["available_at"].astimezone(_MARKET_TIME).date() <= session)
    ]
    if len(matches) != 1:
        raise CaptureError(f"{kind} requires unique, dated evidence for the same event")
    item = matches[0]
    binding = {"instrument": item["instrument"], "event_id": item["event_id"]}
    if kind in _CLASSIFICATIONS:
        return {**binding, "tax_year": _classification_year(kind, inputs, item)}, None
    actual = _provider_date(item.get("actual_date"), "receipt date")
    receipt_id = item.get("receipt_id")
    if not isinstance(receipt_id, str) or not receipt_id.strip():
        raise CaptureError("receipt requires a stable receipt ID")
    if actual > session:
        raise CaptureError("receipt command does not match the verified date")
    if kind == "receive":
        if b5:
            pay = _provider_date(inputs.get("day"), "command payable date")
            if pay > actual or item.get("pay_date", pay.isoformat()) != pay.isoformat():
                raise CaptureError("receipt command does not match the verified payable date")
        elif inputs.get("day") != actual.isoformat():
            raise CaptureError("receipt command does not match the verified date")
    per_share_spec = None
    if kind == "observe_ric":
        _observe_ric_terms(inputs, item, b5=b5)
        if b5 and "observed_per_share" in item:
            per_share_spec = (
                item["event_id"],
                float(item["observed_per_share"]),
                float(inputs["observed_amount"]),
            )
    return {**binding, "receipt_id": receipt_id}, per_share_spec


def _observe_ric_terms(inputs: dict[str, Any], item: dict[str, Any], *, b5: bool) -> None:
    """Validate observed RIC receipt terms against capture evidence."""
    if any(
        inputs.get(field) is None or inputs[field] != item.get(field)
        for field in ("actual_date", "receipt_id", "revision")
    ):
        raise CaptureError("RIC receipt terms do not match verified evidence")
    if b5 and "observed_per_share" in item:
        _positive_number(item["observed_per_share"], "observed per-share receipt")
        cmd_amount = _nonnegative_number(inputs.get("observed_amount"), "command observed amount")
        if "observed_amount" in item and cmd_amount != item["observed_amount"]:
            raise CaptureError("RIC receipt terms do not match verified evidence")
        return
    if inputs.get("observed_amount") is None or inputs["observed_amount"] != item.get(
        "observed_amount"
    ):
        raise CaptureError("RIC receipt terms do not match verified evidence")


def _classification_year(kind: str, inputs: dict[str, Any], item: dict[str, Any]) -> int:
    """Match classification terms and publication before binding their tax year."""
    if (
        inputs.get("classification") != item.get("classification")
        or (kind != "classify_in_year_ric" and inputs.get("character") != item.get("character"))
        or (kind == "classify_ric" and inputs.get("revision") != item.get("revision"))
    ):
        raise CaptureError("classification terms do not match issuer evidence")
    available_day = item["available_at"].astimezone(_MARKET_TIME).date().isoformat()
    if kind == "classify_ric" and (
        inputs.get("available_date") != available_day
        or inputs.get("classification_source") != item["source"]
    ):
        raise CaptureError("classification publication does not match issuer evidence")
    facts = inputs.get("classification")
    if facts is not None and (
        not isinstance(facts, dict)
        or facts.get("available") != available_day
        or facts.get("source") != item["source"]
        or (item.get("revision") is not None and facts.get("revision") != item["revision"])
    ):
        raise CaptureError("classification facts do not match verified issuer evidence")
    year = item.get("tax_year")
    if type(year) is not int:
        raise CaptureError("classification requires a verified tax year")
    return year


def apply_c8_session_to_caller(
    caller: DurableCaller, bundle: VerifiedSessionBundle, commands: list[dict[str, Any]]
) -> dict[str, Any]:
    """Submit one dated, validated request so a rejected session leaves no journal entry."""
    _require_pair(tuple(bundle.prices), _C8_ISSUERS, "C8")
    actions = SessionActions(
        bundle.splits,
        tuple(row for row in bundle.distributions if row["record_kind"] != "receipt"),
        tuple(row for row in bundle.distributions if row["record_kind"] == "receipt"),
        bundle.classifications,
    )
    return _apply_session(caller, bundle, commands, actions)


def apply_b5_session_to_caller(
    caller: DurableCaller, bundle: B5SessionBundle, commands: list[dict[str, Any]]
) -> dict[str, Any]:
    """Submit one v26 session with morning actions and separately timed settlement."""
    _require_pair(tuple(bundle.prices), _B5_ISSUERS, "B5")
    _b5_cutoff(bundle.session_date, bundle.open_decision_at, time(9))
    _b5_cutoff(bundle.session_date, bundle.close_decision_at, time(20, 30))
    if bundle.price_decision_at is not None:
        _b5_price_cutoff(bundle.session_date, bundle.price_decision_at)
    return _apply_session(caller, bundle, commands, bundle.morning_actions)


def _command_inputs(command: dict[str, Any], day: str, *, b5: bool) -> tuple[str, dict[str, Any]]:
    """Check the shared command envelope and the session's posting date."""
    if not isinstance(command, dict) or set(command) != {"kind", "inputs"}:
        raise CaptureError("invalid accounting command shape")
    kind, inputs = command["kind"], command["inputs"]
    dates = _B5_COMMAND_DATES if b5 else _COMMAND_DATES
    if not isinstance(kind, str) or kind not in dates or not isinstance(inputs, dict):
        raise CaptureError("unsupported command or mismatched session date or source pin")
    date_field = (
        "observed_date" if b5 and kind == "receive" and "observed_date" in inputs else (dates[kind])
    )
    if (
        inputs.get(date_field) != day
        or not isinstance(inputs.get("source_pin"), str)
        or not inputs["source_pin"].strip()
    ):
        raise CaptureError("unsupported command or mismatched session date or source pin")
    return kind, inputs


def _b5_settlement(
    kind: str,
    inputs: dict[str, Any],
    bundle: B5SessionBundle,
    *,
    after_afternoon_receipt: bool = False,
    prefer_evening_classification: bool = False,
) -> tuple[int, dict[str, Any], tuple[str, float, float] | None]:
    """Try the eligible revision while letting afternoon classifications supersede morning."""
    if prefer_evening_classification:
        binding, per_share_spec = _settlement_binding(
            kind,
            inputs,
            bundle.evening_actions,
            bundle.session_date,
            bundle.close_decision_at,
            b5=True,
        )
        return 5, binding, per_share_spec
    try:
        binding, per_share_spec = _settlement_binding(
            kind,
            inputs,
            bundle.morning_actions,
            bundle.session_date,
            bundle.open_decision_at,
            b5=True,
        )
        return (5 if after_afternoon_receipt else 2), binding, per_share_spec
    except CaptureError as morning_exc:
        try:
            binding, per_share_spec = _settlement_binding(
                kind,
                inputs,
                bundle.evening_actions,
                bundle.session_date,
                bundle.close_decision_at,
                b5=True,
            )
            return 5, binding, per_share_spec
        except CaptureError as evening_exc:
            raise evening_exc from morning_exc


def _make_b5_preflight(
    *,
    check_terminal: bool,
    per_share_receipts: list[tuple[str, float, float]],
) -> Callable[[str | Path, str, dict[str, Any], str], None]:
    """Build a public-journal preflight checking terminal costs and per-share RIC receipts."""

    def _check(owner: ResearchAccounting, prior_events: int) -> None:
        if check_terminal:
            for item in owner.audit_events()[prior_events:]:
                if item.kind == "execution_cost":
                    _require_b5_cost(
                        item.payload["side"], item.payload["gross"], item.payload["cost"]
                    )
        for ident, expected_per_share, cmd_amount in per_share_receipts:
            dist = owner._distributions.get(ident)
            if dist is None:
                raise CaptureError("RIC receipt disagrees with entitlement")
            shares = sum(Decimal(str(lot["qty"])) for lot in dist["lots"])
            expected_amount = float(shares * Decimal(str(expected_per_share)))
            if not math.isclose(
                dist["amount"], expected_amount, rel_tol=0.0, abs_tol=_B5_COST_TOLERANCE
            ) or not math.isclose(
                cmd_amount, expected_amount, rel_tol=0.0, abs_tol=_B5_COST_TOLERANCE
            ):
                raise CaptureError("RIC per-share receipt disagrees with entitlement or command")

    def _preflight(
        path: str | Path, identifier: str, command: dict[str, Any], expected_head: str
    ) -> None:
        if command.get("kind") not in journal._SESSION_KINDS:
            raise ValueError("C8 preflight requires a session command")
        validate_command(path, identifier, command, expected_head, check=_check)

    return _preflight


def _validate_session_commands(
    commands: list[dict[str, Any]],
    bundle: VerifiedSessionBundle | B5SessionBundle,
    actions: SessionActions,
    *,
    b5: bool,
) -> tuple[list[Any], bool, list[tuple[str, float, float]]]:
    """Validate command shapes, dates, settlement bindings, and B5 ordering."""
    day = bundle.session_date.isoformat()
    cutoff = bundle.close_decision_at if b5 else bundle.decision_at
    source_pins = set()
    bindings = []
    per_share_receipts: list[tuple[str, float, float]] = []
    afternoon_receipts: set[str] = set()
    evening_classifications = (
        {row["event_id"] for row in bundle.evening_actions.classifications} if b5 else set()
    )
    order = -1
    has_terminal = False
    for command in commands:
        kind, inputs = _command_inputs(command, day, b5=b5)
        source_pins.add(inputs["source_pin"])
        _execution_inputs(kind, inputs, bundle)
        binding = None
        if b5:
            if kind in _SETTLEMENTS:
                ident = inputs.get("ident")
                after_receipt = kind in _CLASSIFICATIONS and ident in afternoon_receipts
                next_order, binding, per_share_spec = _b5_settlement(
                    kind,
                    inputs,
                    bundle,
                    after_afternoon_receipt=after_receipt,
                    prefer_evening_classification=(
                        after_receipt and ident in evening_classifications
                    ),
                )
                if next_order == 5 and kind in ("receive", "observe_ric"):
                    afternoon_receipts.add(ident)
                if per_share_spec is not None:
                    per_share_receipts.append(per_share_spec)
            else:
                next_order = _B5_COMMAND_ORDER[kind]
            if next_order < order:
                raise CaptureError("B5 morning and afternoon commands are out of order")
            order = next_order
            has_terminal |= kind in _TERMINAL
        elif kind in _SETTLEMENTS:
            binding, _ = _settlement_binding(
                kind, inputs, actions, bundle.session_date, cutoff, b5=False
            )
        bindings.append(binding)
    if len(source_pins) != 1:
        raise CaptureError("accounting source pins differ within the session")
    _action_commands(commands, actions, b5=b5)
    return bindings, has_terminal, per_share_receipts


def _apply_session(
    caller: DurableCaller,
    bundle: VerifiedSessionBundle | B5SessionBundle,
    commands: list[dict[str, Any]],
    actions: SessionActions,
) -> dict[str, Any]:
    """Validate the full list, then submit one atomic session."""
    b5 = isinstance(bundle, B5SessionBundle)
    label = "B5" if b5 else "C8"
    if not isinstance(commands, list) or not commands:
        raise CaptureError(f"a {label} session requires a nonempty command list")
    day = bundle.session_date.isoformat()
    cutoff = bundle.close_decision_at if b5 else bundle.decision_at
    try:
        bindings, has_terminal, per_share_receipts = _validate_session_commands(
            commands, bundle, actions, b5=b5
        )
        preflight = (
            _make_b5_preflight(
                check_terminal=has_terminal,
                per_share_receipts=per_share_receipts,
            )
            if (has_terminal or per_share_receipts)
            else validate_c8_session
        )
        return caller.transact(
            f"{label.lower()}-session:{day}",
            {
                "kind": "etf_session" if b5 else "c8_session",
                "inputs": {
                    "day": day,
                    "decision_at": cutoff.isoformat(),
                    "ledger_pin": bundle.ledger_pin,
                    "commands": commands,
                    "settlements": bindings,
                },
            },
            preflight=preflight,
        )
    except (CaptureError, JournalBlocked):
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise CaptureError(f"{label} accounting session rejected: {exc}") from exc
