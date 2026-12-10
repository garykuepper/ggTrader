"""Replay a limited shared accounting account under a retained journal head."""

import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ggTrader.lab.research_accounting import (
    PairedWashResearchAccounting,
    ResearchAccounting,
    _calendar,
    _classification_date,
    _match_receipt,
    _receipt_key,
    _zero_eligible,
)
from ggTrader.lab.research_accounting_caller import _encode, _sync_directory, _write
from ggTrader.lab.research_tax_lots_v1 import PAYMENT_TOLERANCE, TaxParams

_C8_SETTLEMENT_FIELDS = {
    "receive": "receipt_id",
    "observe_ric": "receipt_id",
    "classify": "tax_year",
    "classify_ric": "tax_year",
    "classify_in_year_ric": "tax_year",
}
_SESSION_KINDS = ("c8_session", "etf_session")


class JournalBlocked(ValueError):
    """Reserve the caller protocol's durable blocked-outcome type."""

    def __init__(self, message: str, result: dict[str, Any]) -> None:
        """Retain the blocked result and its head."""
        super().__init__(message)
        self.result = result


def _hash(value: Any) -> str:
    """Hash the canonical representation of a journal record."""
    return hashlib.sha256(_encode(value)).hexdigest()


def _conflict_id(origin: dict[str, Any], occupied: set[str]) -> str:
    """Allocate a deterministic collision-safe internal conflict identifier."""
    base = "event-conflict:" + _hash(origin)
    candidate = base
    suffix = 0
    while candidate in occupied:
        suffix += 1
        candidate = f"{base}:{suffix}"
    return candidate


def _receipt_conflict(owner: ResearchAccounting, command: dict[str, Any]) -> bool:
    """Identify receipt facts contradicting a registered RIC entitlement."""
    if command.get("kind") != "observe_ric" or not isinstance(command.get("inputs"), dict):
        return False
    inputs = command["inputs"]
    item = owner._distributions.get(inputs.get("ident"))
    if item is None or item["issuer"] != "ric":
        return False
    required = {
        "ident",
        "actual_date",
        "observed_date",
        "source_pin",
        "observed_amount",
        "receipt_id",
        "revision",
    }
    if set(inputs) != required:
        return False
    identity = _receipt_key(
        inputs["source_pin"],
        inputs["receipt_id"],
        inputs["revision"],
        owner._receipt_revision_independent,
    )
    if all(isinstance(part, str) for part in identity) and identity in owner._c8_receipts:
        return True
    if owner._enforce_receipt_unique and any(
        other is not item
        and other.get("receipt_evidence") is not None
        and _receipt_key(
            other["receipt_evidence"]["source_pin"],
            other["receipt_evidence"]["receipt_id"],
            other["receipt_evidence"]["revision"],
            owner._receipt_revision_independent,
        )
        == identity
        for other in owner._distributions.values()
    ):
        return True
    if item["received"]:
        return _encode({key: inputs[key] for key in required - {"ident"}}) != _encode(
            item.get("receipt_evidence")
        )
    try:
        actual = _calendar(inputs["actual_date"])
        _match_receipt(inputs["observed_amount"], item["amount"])
    except ValueError:
        return True
    return (
        actual < item["earliest_cash"]
        or actual.year != item["ex_date"].year + 1
        or actual.month != 1
        or inputs["source_pin"] != owner._source_pin
    )


def _expected_conflict(
    manifest: dict[str, Any], owner: ResearchAccounting, old: Any, new: Any
) -> bool:
    """Identify changed known-event evidence under an occupied caller ID."""
    if manifest["version"] >= 5 and isinstance(new, dict) and _receipt_conflict(owner, new):
        return _encode(old) != _encode(new)
    if (
        not isinstance(new, dict)
        or new.get("kind") != "entitle"
        or not isinstance(new.get("inputs"), dict)
    ):
        return False
    inputs = dict(new["inputs"])
    expected = next(
        (event for event in manifest["events"] if event["inputs"]["ident"] == inputs.get("ident")),
        None,
    )
    if expected is None:
        return False
    revision = inputs.pop("manifest_revision", None)
    return _encode(old) != _encode(new) and (
        revision != expected["revision"] or _encode(inputs) != _encode(expected["inputs"])
    )


def _path(path: str | Path) -> Path:
    """Reserve sidecar names against conflicting journal paths."""
    original = Path(path)
    resolved = original.resolve()
    if original.name.endswith(".lock") or resolved.name.endswith(".lock"):
        raise ValueError("Journal path cannot end in .lock")
    return resolved


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    """Serialize reload, validation and publication on one stable sidecar."""
    descriptor = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous duplicate JSON keys at every nesting level."""
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate journal key")
        result[key] = value
    return result


def initial_head(opening: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Pin the caller-supplied synthetic opening and empty event manifest."""
    _open(opening, manifest)
    return _hash({"version": 1, "opening": opening, "manifest": manifest})


def _open(opening: dict[str, Any], manifest: dict[str, Any]) -> ResearchAccounting:
    """Open supported synthetic inputs with a pinned event manifest."""
    _validate_manifest(manifest, opening)
    if not isinstance(opening, dict):
        raise ValueError("Invalid opening")
    values = dict(opening)
    kind = values.pop("kind", "cash")
    if "tax_params" in values:
        raise ValueError("Use the pinned tax rates opening field")
    if "tax_rates" in values:
        rates = values.pop("tax_rates")
        if (
            manifest["version"] < 25
            or not isinstance(rates, dict)
            or set(rates) != {"st_rate", "lt_rate"}
            or any(type(rate) not in (int, float) or not 0 <= rate <= 1 for rate in rates.values())
        ):
            raise ValueError("Invalid v25 tax rates")
        values["tax_params"] = TaxParams(**rates)
    owner_type = ResearchAccounting
    if manifest["version"] == 25 and manifest["wash_scope"] == "spy_sso_paired":
        owner_type = PairedWashResearchAccounting
    if kind == "cash":
        owner = owner_type(**values)
    elif kind == "lots":
        owner = owner_type.from_lots(**values)
    elif kind == "history" and manifest["version"] < 25:
        owner = ResearchAccounting.from_history(**values)
    else:
        raise ValueError("Unsupported opening")
    owner._journal_blocked = False
    owner._c8_receipts = set()
    owner._manifest_version = manifest["version"]
    owner._enforce_receipt_unique = manifest["version"] >= 6
    owner._receipt_revision_independent = manifest["version"] >= 7
    owner._journal_mark = None
    owner._journal_mark_date = None
    owner._journal_audit = None
    owner._journal_close_mark = None
    owner._journal_scoring_mark = None
    return owner


def _validate_manifest_fields(manifest: dict[str, Any]) -> None:
    """Require the policy fields pinned by each manifest version."""
    fields = {"version", "events"}
    if manifest["version"] >= 25:
        if manifest.get("cost_required") is not True:
            raise ValueError("Version 25 requires cost_required=True")
        fields.add("cost_required")
    if manifest["version"] >= 26:
        if manifest.get("dynamic_actions") is not True:
            raise ValueError("Version 26 requires dynamic_actions=True")
        if manifest.get("wash_scope", "same_symbol") != "same_symbol":
            raise ValueError("Version 26 requires same_symbol wash scope")
        fields.add("dynamic_actions")
        if "wash_scope" in manifest:
            fields.add("wash_scope")
    elif manifest["version"] == 25:
        if manifest.get("wash_scope") not in ("same_symbol", "spy_sso_paired"):
            raise ValueError("Invalid wash_scope")
        fields.add("wash_scope")
    if set(manifest) != fields:
        raise ValueError("Invalid synthetic manifest")


def _validate_manifest(manifest: Any, opening: Any) -> None:
    """Validate versioned caller-asserted expected event identities and dates."""
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or not 1 <= manifest["version"] <= 26
        or not isinstance(manifest.get("events"), list)
        or not isinstance(opening, dict)
    ):
        raise ValueError("Invalid synthetic manifest")
    _validate_manifest_fields(manifest)
    if manifest["version"] == 1 and manifest["events"]:
        raise ValueError("Version 1 requires an empty placeholder manifest")
    seen = set()
    seen_economic = set()
    for event in manifest["events"]:
        if not isinstance(event, dict) or set(event) != {"revision", "known_date", "inputs"}:
            raise ValueError("Invalid expected event")
        values = event["inputs"]
        if not isinstance(values, dict) or not {
            "ident",
            "symbol",
            "per_share",
            "ex_date",
            "pay_date",
            "source_pin",
        } <= set(values):
            raise ValueError("Invalid expected event inputs")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (
                values["ident"],
                values["symbol"],
                values["source_pin"],
                event["revision"],
            )
        ):
            raise ValueError("Invalid expected event identity")
        if manifest["version"] >= 18:
            economic = values.get("economic_id")
            if (
                not isinstance(economic, str)
                or not economic.strip()
                or economic != economic.strip()
                or economic.strip().casefold() == "unknown"
                or (values["source_pin"], economic) in seen_economic
            ):
                raise ValueError("Invalid or duplicate economic event identity")
            seen_economic.add((values["source_pin"], economic))
        if values["source_pin"] != opening.get("source_pin") or values["ident"] in seen:
            raise ValueError("Mismatched source or duplicate expected event")
        seen.add(values["ident"])
        try:
            ex_date, known = (
                date.fromisoformat(values["ex_date"]),
                date.fromisoformat(event["known_date"]),
            )
        except (ValueError, TypeError) as error:
            raise ValueError("Invalid expected event date") from error
        if (
            ex_date.isoformat() != values["ex_date"]
            or known.isoformat() != event["known_date"]
            or known > ex_date
        ):
            raise ValueError("Expected event was unavailable at ex-date")
        boundary = opening.get("window_start", opening.get("start"))
        if boundary is not None and ex_date <= date.fromisoformat(boundary):
            raise ValueError("Expected event overlaps opening replay")


def _after_tax_mark(owner: ResearchAccounting, day: str, gross: float) -> dict[str, Any]:
    """Deduct modeled accrued liability once and flag unresolved tax facts."""
    calendar_day = date.fromisoformat(day)
    years = owner._book._taxes({calendar_day.year: (0.0, 0.0)})
    liability = sum(result.total for result in years.values()) - owner._book._paid
    if not math.isfinite(liability) or liability < -PAYMENT_TOLERANCE:
        raise ValueError("Invalid modeled tax liability")
    if liability < 0.0:
        liability = 0.0
    if not math.isfinite(gross - liability):
        raise ValueError("Invalid modeled tax liability")
    provisional = any(not item["classified"] for item in owner._distributions.values())
    if owner._manifest_version >= 4:
        provisional = (
            provisional
            or (
                not owner._c8_accounting
                and any(result.cf_st or result.cf_lt for result in years.values())
            )
            or (
                not (owner._c8_accounting and (owner._terminal_pending or owner._closed))
                and any(
                    sale.realization.gain < 0
                    and sale.remaining > 0
                    and calendar_day - sale.realization.date.date() <= timedelta(days=30)
                    for sale in owner._book._sales
                )
            )
        )
    return {
        "day": day,
        "gross_value": gross,
        "tax_liability": liability,
        "value": gross - liability,
        "provisional": provisional,
    }


def _close_mark(
    owner: ResearchAccounting, inputs: dict[str, Any], mark: Any
) -> dict[str, Any] | None:
    """Compute a year-end mark before any next-year funding action."""
    if mark is None:
        return None
    if (
        not isinstance(mark, dict)
        or set(mark) != {"prices", "price_basis"}
        or type(inputs.get("year")) is not int
    ):
        raise ValueError("Invalid year-end mark")
    close_day = f"{inputs['year']:04d}-12-31"
    value = owner.mark(
        mark["prices"], close_day, inputs.get("source_pin"), price_basis=mark["price_basis"]
    )
    if owner._manifest_version < 3:
        return {"day": close_day, "value": value}
    return _after_tax_mark(owner, close_day, value)


def _mark_boundary_date(owner: ResearchAccounting, kind: str, inputs: dict[str, Any]) -> Any:
    """Find the economic date that must follow the last saved mark."""
    action_date = inputs.get(
        "ex_date", inputs.get("actual_date", inputs.get("day", inputs.get("payment_date")))
    )
    if kind == "observe_ric":
        action_date = inputs.get("observed_date")
    if kind == "receive" and "observed_date" in inputs:
        if not owner._v26:
            raise ValueError("Late receipt evidence requires manifest version 26")
        return _posting_date(kind, inputs)
    if kind == "classify_ric":
        if owner._v26:
            return inputs.get("payment_date")
        action_date = inputs.get("available_date")
        if owner._manifest_version >= 24:
            item = owner._distributions.get(inputs.get("ident"))
            if item is None or not item.get("received"):
                raise ValueError("Missing observed RIC entitlement")
            available = _calendar(action_date)
            wait = inputs.get("character") == "qualified" and not (
                owner._v26 and _zero_eligible(inputs.get("classification"))
            )
            revision = _classification_date(
                item, item["observed_date"], available, wait=wait, verify_declaration=owner._v26
            )
            action_date = revision.isoformat()
    if kind == "classify_in_year_ric":
        if owner._v26:
            return inputs.get("payment_date")
        item = owner._distributions.get(inputs.get("ident"))
        facts = inputs.get("classification")
        if item is None or not isinstance(facts, dict):
            raise ValueError("Invalid in-year classification")
        try:
            available = date.fromisoformat(facts["available"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid in-year classification date") from error
        action_date = _classification_date(
            item,
            item.get("observed_date", item["pay_date"]),
            available,
            wait=not (owner._v26 and _zero_eligible(facts)),
            verify_declaration=owner._v26,
        ).isoformat()
    if kind == "close_and_fund" and type(inputs.get("year")) is int:
        action_date = f"{inputs['year']:04d}-12-31"
    return action_date


def _check_version_and_mark(owner: ResearchAccounting, kind: str, inputs: dict[str, Any]) -> None:
    """Validate the operation's format version and last saved close boundary."""
    if kind in ("enable_conservative_ric", "observe_ric", "classify_ric") and (
        owner._manifest_version < 5
    ):
        raise ValueError("Conservative RIC operations require manifest version 5 or later")
    if kind == "settle_ric" and owner._manifest_version >= 5:
        raise ValueError("Version 5 and later require the conservative RIC receipt path")
    action_date = _mark_boundary_date(owner, kind, inputs)
    if (
        owner._journal_mark_date is not None
        and isinstance(action_date, str)
        and (
            action_date < owner._journal_mark_date
            or (
                action_date == owner._journal_mark_date
                and kind not in ("mark", "audit")
                and not (owner._c8_accounting and kind == "close_and_fund")
                and not (owner._v26 and kind in ("receive", "begin_terminal", "terminal_liquidate"))
            )
        )
    ):
        raise ValueError("Action precedes or coincides with a saved mark")


def _presale_mark(
    owner: ResearchAccounting, kind: str, inputs: dict[str, Any]
) -> dict[str, Any] | None:
    """Read the saved evaluation mark before the terminal sale changes any balances."""
    if (
        not owner._v26
        or owner._journal_scoring_mark is not None
        or kind not in ("begin_terminal", "terminal_liquidate")
    ):
        return None
    day = inputs.get("day")
    if owner._journal_mark_date == day and owner._journal_mark is not None:
        return owner._journal_mark
    gross = owner.mark(inputs.get("prices"), day, inputs.get("source_pin"))
    return _after_tax_mark(owner, day, gross)


def _execute(owner: ResearchAccounting, command: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0912
    """Replay a limited explicit set of owner operations."""
    if not isinstance(command, dict) or set(command) != {"kind", "inputs"}:
        raise ValueError("Invalid command")
    kind, inputs = command["kind"], command["inputs"]
    allowed = {
        "fill",
        "split",
        "interest",
        "entitle",
        "receive",
        "settle_ric",
        "enable_conservative_ric",
        "observe_ric",
        "classify_ric",
        "classify_in_year_ric",
        "classify",
        "close_and_fund",
        "assess_year",
        "settle_tax",
        "close_year",
        "terminal_liquidate",
        "begin_terminal",
        "mark",
        "audit",
    }
    if not isinstance(kind, str) or kind not in allowed or not isinstance(inputs, dict):
        raise ValueError("Unsupported command")
    _check_version_and_mark(owner, kind, inputs)
    if kind == "classify_in_year_ric" and owner._manifest_version < 21:
        raise ValueError("Late in-year classification requires version 21")
    if kind == "begin_terminal" and owner._manifest_version < 12:
        raise ValueError("Terminal receivable settlement requires manifest version 12")
    if owner._manifest_version < 9 and (
        (kind == "fill" and "cost" in inputs)
        or (kind == "terminal_liquidate" and "costs" in inputs)
    ):
        raise ValueError("Execution costs require manifest version 9")
    inputs = dict(inputs)
    close_mark = inputs.pop("close_mark", None) if kind == "close_and_fund" else None
    computed_close_mark = _close_mark(owner, inputs, close_mark)
    scoring_mark = _presale_mark(owner, kind, inputs)
    if kind == "audit":
        if set(inputs) != {"day", "source_pin"} or inputs["source_pin"] != owner._source_pin:
            raise ValueError("Invalid audit request")
        try:
            audit_date = date.fromisoformat(inputs["day"])
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid audit date") from error
        if audit_date.isoformat() != inputs["day"] or (owner._date and audit_date < owner._date):
            raise ValueError("Audit date precedes the account")
        result = [
            {
                "kind": event.kind,
                "date": event.date.date().isoformat(),
                "payload": event.payload,
                "hash": event.hash,
            }
            for event in owner.audit_events()
        ]
    else:
        try:
            result = getattr(owner, kind)(**inputs)
        except TypeError as error:
            raise ValueError("Invalid command inputs") from error
    if kind == "terminal_liquidate" and owner._manifest_version >= 14:
        computed_close_mark = _after_tax_mark(owner, inputs["day"], owner._book.cash)
    if kind == "begin_terminal" and owner._manifest_version >= 13:
        gross = owner._book.cash + sum(
            item["amount"] for item in owner._distributions.values() if not item["received"]
        )
        computed_close_mark = _after_tax_mark(owner, inputs["day"], gross)
    if (
        owner._manifest_version >= 16
        and owner._journal_scoring_mark is None
        and kind in ("begin_terminal", "terminal_liquidate")
    ):
        owner._journal_scoring_mark = scoring_mark if owner._v26 else computed_close_mark
    owner._journal_audit = result if kind == "audit" else None
    if kind != "audit" or owner._manifest_version < 15:
        owner._journal_close_mark = computed_close_mark
    if kind == "mark":
        owner._journal_mark = (
            _after_tax_mark(owner, inputs["day"], result)
            if owner._manifest_version >= 4
            else {"day": inputs["day"], "value": result}
        )
        owner._journal_mark_date = inputs["day"]
    elif kind != "audit":
        owner._journal_mark = None
    return _snapshot(owner)


def _snapshot(owner: ResearchAccounting) -> dict[str, Any]:
    """Include the latest saved daily value in a replay snapshot."""
    snapshot = json.loads(_encode(owner.snapshot()))
    if owner._manifest_version >= 12:
        snapshot["terminal_pending"] = owner._terminal_pending and not owner._closed
    if owner._journal_mark is not None:
        snapshot["mark"] = owner._journal_mark
    if owner._journal_audit is not None:
        snapshot["audit"] = json.loads(_encode(owner._journal_audit))
    if owner._journal_close_mark is not None:
        snapshot["close_mark"] = owner._journal_close_mark
    if owner._journal_scoring_mark is not None:
        snapshot["scoring_mark"] = owner._journal_scoring_mark
    if owner._v26:
        snapshot["unpaid_tax"] = (
            0.0 if owner._book.unpaid_tax <= PAYMENT_TOLERANCE else owner._book.unpaid_tax
        )
        if owner._closed and owner._terminal_sale_date is not None:
            snapshot["settled_terminal_cash"] = owner._book.cash
    return snapshot


def _check_earlier(owner: ResearchAccounting, events: list[dict[str, Any]], ex_date: str) -> None:
    """Do not advance an entitlement past an unregistered earlier event."""
    if any(
        event["inputs"]["ident"] not in owner._distributions
        and event["inputs"]["ex_date"] < ex_date
        for event in events
    ):
        raise ValueError("An earlier entitlement must be registered first")


def _check_expected(
    owner: ResearchAccounting, events: list[dict[str, Any]], inputs: dict[str, Any]
) -> None:
    """Reject an action that advances past a missing expected entitlement."""
    day = inputs.get(
        "as_of",
        inputs.get(
            "day",
            inputs.get("payment_date", inputs.get("observed_date", inputs.get("actual_date"))),
        ),
    )
    if not isinstance(day, str):
        raise ValueError("Command date is required")
    if any(
        event["inputs"]["ident"] not in owner._distributions
        and event["inputs"]["ex_date"] <= day
        and not (
            owner._manifest_version >= 19
            and owner._terminal_sale_date is not None
            and (owner._terminal_pending or owner._closed)
            and not owner._book._lots
            and event["inputs"]["ex_date"] > owner._terminal_sale_date.isoformat()
        )
        for event in events
    ):
        raise ValueError("Expected entitlement must be registered first")


def _posting_date(kind: str, inputs: dict[str, Any]) -> Any:
    """Return the session that owns a command, including delayed receipts."""
    if kind == "entitle":
        return inputs.get("ex_date")
    if kind in ("observe_ric", "receive") and inputs.get("observed_date") is not None:
        return inputs["observed_date"]
    if kind in ("classify_ric", "classify_in_year_ric"):
        return inputs.get("payment_date")
    return inputs.get("day")


def _check_c8_settlement(
    owner: ResearchAccounting, kind: str, inputs: dict[str, Any], binding: Any
) -> tuple[str, str] | None:
    """Validate settlement evidence and return any receipt identity to reserve."""
    field = _C8_SETTLEMENT_FIELDS.get(kind)
    if field is None:
        if binding is not None:
            raise ValueError("Unexpected C8 settlement binding")
        return None
    if (
        not isinstance(binding, dict)
        or set(binding) != {"event_id", "instrument", field}
        or any(
            not isinstance(binding[key], str) or not binding[key].strip()
            for key in ("event_id", "instrument")
        )
    ):
        raise ValueError("Invalid C8 settlement binding")
    ident = binding["event_id"]
    item = owner._distributions.get(ident)
    if inputs.get("ident") != ident or item is None or item["symbol"] != binding["instrument"]:
        raise ValueError("Settlement event does not match a registered distribution")
    if field == "tax_year":
        expected_year = item["ex_date"].year if item["issuer"] == "ric" else item["pay_date"].year
        if type(binding[field]) is not int or binding[field] != expected_year:
            raise ValueError("Classification does not match the distribution tax year")
        return None
    receipt_id = binding[field]
    if (
        not isinstance(receipt_id, str)
        or not receipt_id.strip()
        or (kind == "observe_ric" and inputs.get("receipt_id") != receipt_id)
    ):
        raise ValueError("Invalid C8 receipt settlement binding")
    key = (owner._source_pin, receipt_id)
    if key in owner._c8_receipts or any(
        (evidence["source_pin"], evidence["receipt_id"]) == key
        for other in owner._distributions.values()
        if (evidence := other.get("receipt_evidence")) is not None
    ):
        raise ValueError("Duplicate C8 receipt identity")
    return key


def _apply_c8_session(
    owner: ResearchAccounting, manifest: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    """Stage one session on the disposable replay owner before any journal append."""
    if manifest["version"] < 24:
        raise ValueError("C8 sessions require manifest version 24 or later")
    if owner._journal_blocked:
        raise ValueError("Journal is blocked")
    if not isinstance(inputs, dict) or set(inputs) != {
        "day",
        "decision_at",
        "ledger_pin",
        "commands",
        "settlements",
    }:
        raise ValueError("Invalid C8 session request")
    commands, settlements = inputs["commands"], inputs["settlements"]
    if (
        not isinstance(commands, list)
        or not commands
        or not isinstance(settlements, list)
        or len(settlements) != len(commands)
    ):
        raise ValueError("Invalid C8 session commands")
    if owner._v26:
        _calendar(inputs["day"])
    for command, binding in zip(commands, settlements, strict=True):
        if (
            not isinstance(command, dict)
            or set(command) != {"kind", "inputs"}
            or not isinstance(command["kind"], str)
            or command["kind"] in _SESSION_KINDS
            or not isinstance(command["inputs"], dict)
        ):
            raise ValueError("C8 sessions cannot contain nested sessions or malformed commands")
        kind, values = command["kind"], command["inputs"]
        if owner._v26 and _posting_date(kind, values) != inputs["day"]:
            raise ValueError("Command date must match its ETF session")
        receipt = _check_c8_settlement(owner, kind, values, binding)
        result = _apply(owner, manifest, command, in_session=True)
        if result.get("blocked"):
            raise ValueError("C8 session has conflicting entitlement or receipt evidence")
        if receipt is not None:
            owner._c8_receipts.add(receipt)
    if owner._v26:
        _check_expected(owner, manifest["events"], inputs)
    return result


def _apply(  # noqa: PLR0912
    owner: ResearchAccounting,
    manifest: dict[str, Any],
    command: dict[str, Any],
    *,
    in_session: bool = False,
) -> dict[str, Any]:
    """Enforce asserted expected events before an operation may advance."""
    if (
        isinstance(command, dict)
        and set(command) == {"kind", "inputs"}
        and isinstance(command["kind"], str)
        and command["kind"] in _SESSION_KINDS
    ):
        if command["kind"] == "etf_session" and not owner._v26:
            raise ValueError("ETF sessions require manifest version 26")
        return _apply_c8_session(owner, manifest, command["inputs"])
    if manifest["version"] == 1:
        return _execute(owner, command)
    if owner._journal_blocked:
        raise ValueError("Journal is blocked")
    if not isinstance(command, dict) or not isinstance(command.get("inputs"), dict):
        raise ValueError("Invalid command")
    kind, inputs = command.get("kind"), dict(command["inputs"])
    events = manifest["events"]
    if owner._v26 and kind in ("entitle", "split") and not in_session:
        raise ValueError("Dynamic actions require a verified ETF session")
    if manifest["version"] >= 5 and _receipt_conflict(owner, command):
        owner._journal_blocked = True
        return {**_snapshot(owner), "blocked": True}
    if kind == "entitle":
        expected = next((e for e in events if e["inputs"]["ident"] == inputs.get("ident")), None)
        if expected is None:
            if not owner._v26:
                raise ValueError("Entitlement is not in the manifest")
            _check_earlier(owner, events, _calendar(inputs.get("ex_date")).isoformat())
        else:
            revision = inputs.pop("manifest_revision", None)
            if revision != expected["revision"] or _encode(inputs) != _encode(expected["inputs"]):
                owner._journal_blocked = True
                return {**_snapshot(owner), "blocked": True}
            _check_earlier(owner, events, expected["inputs"]["ex_date"])
            command = {"kind": kind, "inputs": inputs}
    else:
        if owner._v26 and kind == "receive":
            inputs["day"] = _posting_date(kind, inputs)
        _check_expected(owner, events, inputs)
    try:
        result = _execute(owner, command)
    except ValueError:
        if owner._v26 or kind != "entitle" or inputs.get("ident") in owner._distributions:
            raise
        owner._journal_blocked = True
        return {**_snapshot(owner), "blocked": True}
    return {**result, "blocked": False}


def _load(path: Path) -> tuple[dict[str, Any], ResearchAccounting, str]:
    """Validate and replay every journal record before accepting its head."""
    with path.open("rb") as source:
        data = json.load(source, object_pairs_hook=_pairs)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Invalid journal version")
    owner = _open(data["opening"], data["manifest"])
    head = initial_head(data["opening"], data["manifest"])
    if data["opening_hash"] != head or not isinstance(data["transactions"], list):
        raise ValueError("Invalid opening hash")
    seen: dict[str, dict[str, Any]] = {}
    for record in data["transactions"]:
        if not isinstance(record, dict) or set(record) not in (
            {
                "id",
                "command",
                "previous",
                "result",
                "hash",
            },
            {"id", "command", "previous", "result", "hash", "origin"},
        ):
            raise ValueError("Invalid journal record")
        ident = record["id"]
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            raise ValueError("Invalid or duplicate transaction ID")
        payload = {key: record[key] for key in ("id", "command", "previous", "result")}
        origin = record.get("origin")
        if origin is not None:
            if (
                data["manifest"]["version"] < 2
                or not isinstance(origin, dict)
                or set(origin) != {"caller_id", "command_hash", "previous"}
                or origin["previous"] != head
                or origin["command_hash"] != _hash(record["command"])
                or origin["caller_id"] not in seen
                or not _expected_conflict(
                    data["manifest"], owner, seen[origin["caller_id"]]["command"], record["command"]
                )
                or ident != _conflict_id(origin, set(seen))
            ):
                raise ValueError("Invalid conflict origin")
            payload["origin"] = origin
        if record["previous"] != head or record["hash"] != _hash(payload):
            raise ValueError("Invalid transaction hash")
        if _apply(owner, data["manifest"], record["command"]) != record["result"]:
            raise ValueError("Journal replay result mismatch")
        if origin is not None and not record["result"].get("blocked"):
            raise ValueError("Conflict origin must produce a blocked result")
        seen[ident] = record
        head = record["hash"]
    return data, owner, head


def _result(owner: ResearchAccounting, head: str) -> dict[str, Any]:
    """Return a JSON-compatible snapshot tied to the confirmed journal head."""
    snapshot = _snapshot(owner)
    if owner._manifest_version >= 2:
        snapshot["blocked"] = owner._journal_blocked
    return {**snapshot, "head": head}


def create(
    path: str | Path, opening: dict[str, Any], manifest: dict[str, Any], expected_head: str
) -> dict[str, Any]:
    """Persist the validated opening under its independently calculated pin."""
    path = _path(path)
    with _lock(path):
        if path.exists():
            raise ValueError("Journal already exists")
        owner = _open(opening, manifest)
        head = initial_head(opening, manifest)
        if expected_head != head:
            raise ValueError("Expected journal head mismatch")
        _write(
            path,
            {
                "version": 1,
                "opening": opening,
                "manifest": manifest,
                "opening_hash": head,
                "transactions": [],
            },
        )
        return _result(owner, head)


def read(path: str | Path, expected_head: str) -> dict[str, Any]:
    """Read only after replay agrees with the independently retained pin."""
    path = _path(path)
    with _lock(path):
        _, owner, head = _load(path)
        if expected_head != head:
            raise ValueError("Expected journal head mismatch")
        _sync_directory(path.parent)
        return _result(owner, head)


def validate_command(
    path: str | Path,
    identifier: str,
    command: dict[str, Any],
    expected_head: str,
    *,
    check: Callable[[ResearchAccounting, int], None] | None = None,
) -> None:
    """Replay a command without writing pending intent or a journal entry."""
    path = _path(path)
    with _lock(path):
        data, owner, head = _load(path)
        if head != expected_head:
            raise ValueError("Expected journal head mismatch")
        if any(item["id"] == identifier for item in data["transactions"]):
            raise ValueError("Conflicting transaction ID")
        prior_events = len(owner.audit_events())
        _apply(owner, data["manifest"], command)
        if check is not None:
            check(owner, prior_events)


def validate_c8_session(
    path: str | Path, identifier: str, command: dict[str, Any], expected_head: str
) -> None:
    """Replay a new C8 session without writing pending intent or a journal entry."""
    if command.get("kind") not in _SESSION_KINDS:
        raise ValueError("C8 preflight requires a session command")
    validate_command(path, identifier, command, expected_head)


def transact(
    path: str | Path,
    identifier: str,
    command: dict[str, Any],
    expected_head: str,
    *,
    uncertain_retry: bool = False,
) -> dict[str, Any]:
    """Append one operation or recover its exact uncertain immediate successor."""
    if (
        not isinstance(identifier, str)
        or not identifier.strip()
        or type(uncertain_retry) is not bool
    ):
        raise ValueError("Invalid transaction request")
    command = json.loads(_encode(command))
    path = _path(path)
    with _lock(path):
        data, owner, head = _load(path)
        if expected_head != head:
            last = data["transactions"][-1] if data["transactions"] else None
            origin = last.get("origin") if last else None
            direct = last and last["id"] == identifier and origin is None
            bound = origin == {
                "caller_id": identifier,
                "command_hash": _hash(command),
                "previous": expected_head,
            }
            if not (
                uncertain_retry
                and last
                and last["previous"] == expected_head
                and (direct or bound)
                and _encode(last["command"]) == _encode(command)
            ):
                raise ValueError("Expected journal head mismatch")
            _sync_directory(path.parent)
            result = _result(owner, head)
            if result.get("blocked"):
                raise JournalBlocked("Invalid expected entitlement", result)
            return result
        occupied = {item["id"]: item for item in data["transactions"]}
        prior = occupied.get(identifier)
        origin = None
        if prior is not None:
            if not (
                data["manifest"]["version"] >= 2
                and _expected_conflict(data["manifest"], owner, prior["command"], command)
                and not owner._journal_blocked
            ):
                raise ValueError("Conflicting transaction ID")
            origin = {"caller_id": identifier, "command_hash": _hash(command), "previous": head}
            identifier = _conflict_id(origin, set(occupied))
        result = _apply(owner, data["manifest"], command)
        record = {"id": identifier, "command": command, "previous": head, "result": result}
        if origin is not None:
            record["origin"] = origin
        record["hash"] = _hash(record)
        data["transactions"].append(record)
        _write(path, data)
        result = {**result, "head": record["hash"]}
        if result.get("blocked"):
            raise JournalBlocked("Invalid expected entitlement", result)
        return result
