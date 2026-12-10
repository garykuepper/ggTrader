"""Resolve prospective SPY/SSO capture evidence into atomic accounting sessions."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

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
    _positive_number,
    _provider_date,
    normalize_massive_distribution,
    normalize_massive_split,
    raw_massive_prices,
    require_payable_date,
)
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.lab.research_accounting_journal import JournalBlocked, validate_c8_session

_ISSUERS = {"SPY": "state_street", "SSO": "proshares"}
_MARKET_TIME = ZoneInfo("America/New_York")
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
_FUNDING = {"close_and_fund", "classify_ric", "classify_in_year_ric"}
_TERMINAL = {"begin_terminal", "terminal_liquidate"}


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


def _approved_source(record: dict[str, Any]) -> bool:
    """Recognize Massive and the owner-approved issuer for this instrument."""
    return record["source"] in ("massive", _ISSUERS.get(record["instrument"]))


def _event_id(row: dict[str, Any], record: dict[str, Any]) -> str:
    """Bind supplemental records to a nonempty canonical economic identity."""
    ident = row.get("event_id", record["source_id"])
    if not isinstance(ident, str) or not ident or ident != ident.strip():
        raise CaptureError("invalid economic event ID")
    return ident


def _supplements(
    root: Path, records: list[dict[str, Any]], cutoff: datetime
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index eligible payable, receipt and issuer revisions by their economic event."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        kind, instrument, source, source_id = (
            record[key] for key in ("record_kind", "instrument", "source", "source_id")
        )
        if (
            kind in ("payable", "receipt", "classification")
            and instrument in _ISSUERS
            and _approved_source(record)
            and (kind != "classification" or source == _ISSUERS[instrument])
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


def _covered_actions(
    root: Path,
    coverage: ActionCoverageV1,
    records: dict[str, dict[str, Any]],
    supplements: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Normalize every claimed action and reject duplicate economic identities."""
    actions: dict[str, list[dict[str, Any]]] = {"split": [], "distribution": []}
    seen: set[tuple[str, str]] = set()
    for stream in coverage.streams:
        if not _approved_source(stream.coverage):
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
                split = normalize_massive_split(row)
                if row.get("effective_date") != split.session_date.isoformat() or (
                    row.get("ratio") != split.ratio
                ):
                    raise CaptureError("provider split ratio or date does not match coverage")
                actions["split"].append({**evidence, "ratio": split.ratio})
            else:
                payable = supplements.get(("payable", record["instrument"], ident))
                actions["distribution"].append(
                    _normalize_distribution(row, evidence, payable, coverage.decision_at)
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
    records = verify_ledger(ledger_root, expected_pin=expected_pin)
    if len(instruments) != len(_ISSUERS) or set(instruments) != set(_ISSUERS):
        raise CaptureError("C8 requires exactly SPY and SSO")
    return tuple(
        _resolve_c8_session_from_records(
            ledger_root,
            records,
            expected_pin=expected_pin,
            instruments=instruments,
            session_date=session_date,
            decision_at=decision_at,
        )
        for session_date, decision_at in sessions
    )


def _resolve_c8_session_from_records(
    ledger_root: Path,
    records: list[dict[str, Any]],
    *,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...],
    session_date: date,
    decision_at: datetime,
) -> VerifiedSessionBundle:
    """Resolve one session at its own cutoff from the verified ledger records."""
    day = session_date.isoformat()
    coverage = _read_action_coverage_from_records(
        ledger_root,
        records,
        requested_start=session_date,
        requested_end=session_date,
        cutoff=_utc(decision_at),
        prefer_first=True,
        instruments=instruments,
        prospective=True,
    )
    prices = {}
    for instrument in instruments:
        record = _select_revision_from_records(
            records,
            instrument=instrument,
            source="massive",
            source_id=day,
            record_kind="price",
            cutoff=coverage.decision_at,
            prospective=True,
        )
        prices[instrument] = raw_massive_prices(
            _read_row(ledger_root, record, coverage.decision_at), session_date=session_date
        )
    supplements = _supplements(ledger_root, records, coverage.decision_at)
    actions = _covered_actions(
        ledger_root, coverage, {item["record_sha256"]: item for item in records}, supplements
    )
    return VerifiedSessionBundle(
        session_date,
        coverage.decision_at,
        dict(expected_pin),
        prices,
        tuple(actions["split"]),
        tuple(actions["distribution"])
        + tuple(
            {**row, "record_kind": "receipt"}
            for (kind, _, _), row in supplements.items()
            if kind == "receipt"
        ),
        tuple(row for (kind, _, _), row in supplements.items() if kind == "classification"),
    )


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


def _execution_inputs(kind: str, inputs: dict[str, Any], bundle: VerifiedSessionBundle) -> None:
    """Validate prices and explicit costs for all supported trading surfaces."""
    if kind == "fill":
        symbol = inputs.get("symbol")
        if not isinstance(symbol, str):
            raise CaptureError("invalid fill symbol")
        _require_prices({symbol: inputs.get("price")}, bundle.prices, at_close=False)
        _positive_number(inputs.get("cost"), "fill cost")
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
            _require_prices({sale["symbol"]: sale.get("price")}, bundle.prices, at_close=False)
            _positive_number(sale.get("cost"), "funding sale cost")


def _action_commands(commands: list[dict[str, Any]], bundle: VerifiedSessionBundle) -> None:
    """Require every covered ex-date action once before the session's trades."""
    splits = {}
    for item in bundle.splits:
        if item["instrument"] in splits:
            raise CaptureError("duplicate split for instrument in session")
        splits[item["instrument"]] = item["ratio"]
    entitlements = {
        item["event_id"]: item for item in bundle.distributions if item["record_kind"] != "receipt"
    }
    trading = False
    for command in commands:
        kind, inputs = command["kind"], command["inputs"]
        trading |= kind in {"fill", "mark", *_TERMINAL, *_FUNDING}
        if kind == "split":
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
            ):
                raise CaptureError("entitlement must match a unique verified distribution")
    if splits or entitlements:
        raise CaptureError("missing covered split or entitlement command")


def _settlement_rows(
    kind: str, inputs: dict[str, Any], bundle: VerifiedSessionBundle
) -> list[dict[str, Any]]:
    """Bind a dated settlement command to observed evidence for the same event."""
    if kind in _CLASSIFICATIONS:
        matches = [
            row
            for row in bundle.classifications
            if row["event_id"] == inputs.get("ident")
            and row["available_at"] <= bundle.decision_at
            and row["available_at"].astimezone(_MARKET_TIME).date() <= bundle.session_date
        ]
    elif kind == "observe_ric":
        matches = [
            row
            for row in bundle.distributions
            if row["record_kind"] == "receipt"
            and row["event_id"] == inputs.get("ident")
            and row["available_at"] <= bundle.decision_at
            and row["available_at"].astimezone(_MARKET_TIME).date() <= bundle.session_date
        ]
    elif kind == "receive":
        matches = [
            row
            for row in bundle.distributions
            if row["record_kind"] == "receipt"
            and row["event_id"] == inputs.get("ident")
            and row["available_at"] <= bundle.decision_at
        ]
    else:
        return []
    if len(matches) != 1:
        raise CaptureError(f"{kind} requires unique, dated evidence for the same event")
    return matches


def _settlement_binding(
    kind: str, inputs: dict[str, Any], bundle: VerifiedSessionBundle
) -> dict[str, Any] | None:
    """Match receipt and classification facts before submitting to accounting."""
    rows = _settlement_rows(kind, inputs, bundle)
    if not rows:
        return None
    item = rows[0]
    binding = {"instrument": item["instrument"], "event_id": item["event_id"]}
    if kind in _CLASSIFICATIONS:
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
        return {**binding, "tax_year": year}
    actual = _provider_date(item.get("actual_date"), "receipt date")
    receipt_id = item.get("receipt_id")
    if not isinstance(receipt_id, str) or not receipt_id.strip():
        raise CaptureError("receipt requires a stable receipt ID")
    if actual > bundle.session_date or (
        kind == "receive" and inputs.get("day") != actual.isoformat()
    ):
        raise CaptureError("receipt command does not match the verified date")
    if kind == "observe_ric" and any(
        inputs.get(field) is None or inputs[field] != item.get(field)
        for field in ("actual_date", "receipt_id", "revision", "observed_amount")
    ):
        raise CaptureError("RIC receipt terms do not match verified evidence")
    return {**binding, "receipt_id": receipt_id}


def apply_c8_session_to_caller(
    caller: DurableCaller, bundle: VerifiedSessionBundle, commands: list[dict[str, Any]]
) -> dict[str, Any]:
    """Submit one dated, validated request so a rejected session leaves no journal entry."""
    if not isinstance(commands, list) or not commands:
        raise CaptureError("a C8 session requires a nonempty command list")
    day = bundle.session_date.isoformat()
    source_pins = set()
    bindings = []
    try:
        for command in commands:
            if not isinstance(command, dict) or set(command) != {"kind", "inputs"}:
                raise CaptureError("invalid accounting command shape")
            kind, inputs = command["kind"], command["inputs"]
            if (
                not isinstance(kind, str)
                or kind not in _COMMAND_DATES
                or not isinstance(inputs, dict)
                or inputs.get(_COMMAND_DATES[kind]) != day
                or not isinstance(inputs.get("source_pin"), str)
                or not inputs["source_pin"].strip()
            ):
                raise CaptureError("unsupported command or mismatched session date or source pin")
            source_pins.add(inputs["source_pin"])
            _execution_inputs(kind, inputs, bundle)
            bindings.append(_settlement_binding(kind, inputs, bundle))
        if len(source_pins) != 1:
            raise CaptureError("accounting source pins differ within the session")
        _action_commands(commands, bundle)
        return caller.transact(
            f"c8-session:{day}",
            {
                "kind": "c8_session",
                "inputs": {
                    "day": day,
                    "decision_at": bundle.decision_at.isoformat(),
                    "ledger_pin": bundle.ledger_pin,
                    "commands": commands,
                    "settlements": bindings,
                },
            },
            preflight=validate_c8_session,
        )
    except (CaptureError, JournalBlocked):
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise CaptureError(f"C8 accounting session rejected: {exc}") from exc
