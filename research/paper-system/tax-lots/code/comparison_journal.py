"""Persist a narrowly scoped synthetic comparison command journal."""

import fcntl
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
from comparison_boundary import open_comparison
from opening_history import _day
from tax_lots import WASH_WINDOW, TaxParams
from year_close_funding import FundingSale

WASH_FUNDING_VERSIONS = (8, 9, 10)
ORDINARY_VERSION = 11
OPEN_TERMINAL_VERSIONS = (7, *WASH_FUNDING_VERSIONS, ORDINARY_VERSION)
SAME_DAY_VERSIONS = (6, *OPEN_TERMINAL_VERSIONS)
DISTRIBUTION_VERSIONS = (4, 5, *SAME_DAY_VERSIONS)


def _encoded(value: Any) -> bytes:
    """Encode canonical, finite JSON for pins and persistence."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash(value: Any) -> str:
    """Hash canonical JSON."""
    return hashlib.sha256(_encoded(value)).hexdigest()


def _path(path: str | Path) -> Path:
    """Resolve a journal and its stable lock to one absolute path."""
    candidate = Path(path)
    resolved = candidate.resolve()
    if candidate.name.endswith(".lock") or resolved.name.endswith(".lock"):
        raise ValueError("Journal path cannot end in .lock")
    return resolved


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold the sidecar lock through reload, replay and publication."""
    descriptor = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _sync_directory(directory: Path) -> None:
    """Make the replaced name durable before reporting success."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write(path: Path, data: dict[str, Any]) -> None:
    """Replace the whole journal with a synced file in the same directory."""
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_encoded(data))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _opening(data: dict[str, Any]) -> Any:
    """Recreate the supported opening from versioned synthetic inputs."""
    values = dict(data)
    params = TaxParams(**values.pop("params"))
    return open_comparison(params, **values)


def _date(value: Any) -> date:
    """Require a canonical calendar date."""
    if not isinstance(value, str):
        raise ValueError("Date must be ISO YYYY-MM-DD")
    try:
        result = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Date must be ISO YYYY-MM-DD") from error
    if result.isoformat() != value:
        raise ValueError("Date must be ISO YYYY-MM-DD")
    return result


def _manifest(value: Any) -> list[dict[str, Any]]:
    """Validate synthetic event identities and independent date assertions."""
    if value == {"version": 1, "events": []} and type(value.get("version")) is int:
        return []
    if not isinstance(value, dict) or set(value) != {"version", "events"}:
        raise ValueError("Unsupported manifest")
    if (
        type(value["version"]) is not int
        or value["version"] not in (2, 3, *DISTRIBUTION_VERSIONS)
        or not isinstance(value["events"], list)
    ):
        raise ValueError("Unsupported manifest")
    if value["version"] == 3:
        raise ValueError(
            "Manifest version 3 requires independent evidence for compatibility; replay unsupported"
        )
    if value["version"] in DISTRIBUTION_VERSIONS and len(value["events"]) != 1:
        raise ValueError("One synthetic distribution event is required")
    seen = set()
    for event in value["events"]:
        fields = {"id", "revision", "symbol", "ex_date", "earliest_cash_date", "earliest_source"}
        if value["version"] in DISTRIBUTION_VERSIONS:
            fields |= {
                "issuer",
                "declaration",
                "record",
                "scheduled",
                "cents_per_share",
                "character",
                "source",
                "known_date",
            }
        if value["version"] == 5:
            fields |= {"security_type"}
        if not isinstance(event, dict) or set(event) != fields:
            raise ValueError("Invalid manifest event")
        if any(
            not isinstance(event[k], str) or not event[k].strip()
            for k in ("id", "revision", "symbol", "earliest_source")
        ):
            raise ValueError("Invalid manifest identity")
        if event["id"] in seen or _date(event["earliest_cash_date"]) <= _date(event["ex_date"]):
            raise ValueError("Duplicate event or invalid cash date")
        seen.add(event["id"])
        if value["version"] in DISTRIBUTION_VERSIONS:
            from journal_ric import validate_event
            from opening_history import _symbol

            _symbol(event["symbol"])
            validate_event(
                event,
                same_day=value["version"] in SAME_DAY_VERSIONS,
                ordinary=value["version"] == ORDINARY_VERSION,
            )
    return value["events"]


def _guard(
    book: Any, command: dict[str, Any], events: list[dict[str, Any]], state: dict[str, Any]
) -> str | None:
    """Apply journal controls; return an error to persist a permanent stop."""
    if state["blocked"]:
        raise ValueError("Journal blocked")
    if (
        not isinstance(command, dict)
        or set(command) != {"kind", "inputs"}
        or not isinstance(command["inputs"], dict)
    ):
        raise ValueError("Invalid command")
    kind, values = command["kind"], command["inputs"]
    if "ric" in state:
        return _guard_distribution(book, command, events[0], state)
    if kind in {"register_event", "receipt"}:
        event = next((e for e in events if e["id"] == values.get("id")), None)
        try:
            valid = (
                set(values) == {"id", "revision", "date"}
                and event is not None
                and values["revision"] == event["revision"]
            )
            day = _date(values.get("date"))
            if kind == "register_event":
                valid = valid and day == _date(event["ex_date"])
            else:
                valid = valid and day >= _date(event["earliest_cash_date"])
        except (ValueError, TypeError, KeyError):
            valid = False
        if not valid:
            state["blocked"] = True
            return "Invalid registration" if kind == "register_event" else "Invalid receipt"
        if kind == "register_event" and event["id"] in state["registered"]:
            raise ValueError("duplicate registration")
        if kind == "register_event" and any(e.date >= pd.Timestamp(day) for e in book.events):
            state["blocked"] = True
            return "Invalid registration"
        if kind == "receipt":
            raise ValueError("Receipt settlement unsupported")
        state["registered"].append(event["id"])
        return None
    if kind in {"entitle_dividend", "pay_dividend"} and any(
        values.get("identifier") == event["id"] for event in events
    ):
        raise ValueError("Dividend identity reserved by manifest")
    action_date = _date(values.get("ex_date") if kind == "entitle_dividend" else values.get("date"))
    for event in events:
        if action_date >= _date(event["earliest_cash_date"]):
            raise ValueError("Earliest possible cash date blocks actions")
        if action_date >= _date(event["ex_date"]) and event["id"] not in state["registered"]:
            raise ValueError("Must register expected event before ex-date action")
    _action(book, command)
    return None


def _guard_distribution(
    book: Any, command: dict[str, Any], event: dict[str, Any], state: dict[str, Any]
) -> str | None:
    """Apply one synthetic distribution command to a freshly replayed journal book."""
    from journal_ric import register, settle, unsupported_loss

    kind, values = command["kind"], command["inputs"]
    owner = book._journal_opening_book()
    same_day = state["same_day"]
    if kind == "register_event":
        if (
            set(values) != {"id", "revision", "date"}
            or values.get("id") != event["id"]
            or values.get("revision") != event["revision"]
            or values.get("date") != event["ex_date"]
        ):
            state["blocked"] = True
            return "Invalid registration"
        if state["registered"]:
            raise ValueError("duplicate registration")
        try:
            state["ric"].append(register(owner, event, ordinary=state["ordinary"]))
        except ValueError:
            state["blocked"] = True
            return "Invalid registration"
        state["registered"].append(event["id"])
        return None
    if kind == "receipt":
        if state["receipt"] is not None:
            if _encoded(state["receipt"]) == _encoded(values):
                raise ValueError("duplicate receipt")
            state["blocked"] = True
            return "Invalid receipt"
        keys = {
            "id",
            "revision",
            "actual_date",
            "observed_date",
            "source",
            "sales",
            "payment_date",
            "receipt_id",
            "receipt_revision",
            "observed_amount",
            "as_of",
        }
        if "security_type" in event:
            keys |= {
                "eligible_fraction",
                "character_source",
                "character_revision",
                "character_available",
                "no_diminished_risk",
                "complete_holding_history",
                "distribution_character",
            }
        if set(values) != keys:
            raise ValueError("Incomplete receipt evidence")
        try:
            valid = (
                set(values) == keys
                and values.get("id") == event["id"]
                and values.get("revision") == event["revision"]
                and _date(values.get("actual_date")) >= _date(event["earliest_cash_date"])
            )
        except (ValueError, TypeError):
            valid = False
        if not valid:
            state["blocked"] = True
            return "Invalid receipt"
        if not state["registered"]:
            state["blocked"] = True
            return "Invalid receipt"
        state["ric"][0] = settle(
            owner,
            event,
            state["ric"][0],
            values,
            same_day=same_day,
            allow_wash=state.get("wash_funding", False),
            ordinary=state["ordinary"],
        )
        state["receipt"] = values
        return None
    if state["ordinary"] and kind in {"entitle_dividend", "pay_dividend"}:
        raise ValueError("Synthetic ordinary distribution requires manifest commands")
    if (
        kind == "entitle_dividend"
        and values.get("symbol") == event["symbol"]
        and values.get("ex_date") == event["ex_date"]
    ):
        raise ValueError("Dividend conflicts with manifest event")
    if kind in {"entitle_dividend", "pay_dividend"} and values.get("identifier") == event["id"]:
        raise ValueError("Dividend identity reserved by manifest")
    action_date = _date(values.get("ex_date") if kind == "entitle_dividend" else values.get("date"))
    if state["receipt"] is not None and action_date < _date(state["receipt"]["as_of"]):
        raise ValueError("Action predates receipt as_of")
    if state["receipt"] is None and action_date >= _date(event["earliest_cash_date"]):
        raise ValueError("Earliest possible cash date blocks actions")
    if action_date >= _date(event["ex_date"]) and not state["registered"]:
        raise ValueError("Must register expected event before ex-date action")
    prior_events = len(owner.events)
    if (
        state.get("wash_funding")
        and kind == "close_and_fund"
        and set(values) == {"year", "payment", "date", "sales", "max_sales"}
    ):
        if (
            state["receipt"] is not None
            or type(values["year"]) is not int
            or values["year"] != _date(event["ex_date"]).year
            or owner._receivables()
        ):
            raise ValueError("Funding requires the pre-receipt recognition-year close")
        sales = values["sales"]
        if not isinstance(sales, list) or not sales:
            raise ValueError("Funded close requires explicit sales")
        for sale in sales:
            if (
                not isinstance(sale, dict)
                or set(sale) != {"symbol", "qty", "price", "cost_rate", "date"}
                or any(
                    type(sale[key]) not in (int, float) or not math.isfinite(sale[key])
                    for key in ("qty", "price", "cost_rate")
                )
                or _date(sale["date"]) > action_date
            ):
                raise ValueError("Invalid funding sale")
        if type(values["payment"]) not in (int, float) or not math.isfinite(values["payment"]):
            raise ValueError("Invalid funding payment")
        book.close_and_fund(
            values["year"],
            values["payment"],
            [FundingSale(**sale) for sale in sales],
            values["date"],
            values["max_sales"],
        )
    elif kind == "close_and_fund":
        if set(values) != {"year", "payment", "date"}:
            raise ValueError("Invalid close")
        if type(values["year"]) is not int or not 1 <= values["year"] <= 9999:
            raise ValueError("Year must be an integer between 1 and 9999")
        if (
            same_day
            and state["receipt"] is not None
            and values["year"] == _date(state["receipt"]["actual_date"]).year
        ):
            raise ValueError("Receipt year requires terminal liquidation")
        if (
            (same_day or "security_type" in event)
            and state["receipt"] is not None
            and date(values["year"], 12, 31) < _date(state["receipt"]["as_of"])
        ):
            raise ValueError("Assessment predates receipt as_of")
        end = date(values["year"], 12, 31)
        if same_day and action_date == end and state["receipt"] is None:
            if type(values["payment"]) not in (int, float) or values["payment"] != 0:
                raise ValueError("Same-day initial assessment requires zero payment")
            owner.year_end(values["year"], pd.Timestamp(end))
        else:
            book.close_and_fund(values["year"], values["payment"], [], values["date"], 0)
    elif state["open_terminal"] and kind == "terminal_liquidate":
        receipt = state["receipt"]
        if receipt is None or action_date != date(_date(receipt["actual_date"]).year, 12, 31):
            raise ValueError("Terminal close requires a settled receipt and receipt-year year-end")
        if (
            set(values) != {"date", "prices", "source", "price_kind"}
            or values["price_kind"] != "raw"
        ):
            raise ValueError("Terminal close requires raw prices and their source")
        source = values["source"]
        if not isinstance(source, str) or source.strip().casefold() in {"", "unknown"}:
            raise ValueError("Terminal close requires a named price source")
        prices = values["prices"]
        symbols = {lot.symbol for lot in owner._book._lots}
        if (
            not isinstance(prices, dict)
            or set(prices) != symbols
            or any(type(price) not in (int, float) for price in prices.values())
        ):
            raise ValueError(
                "Terminal prices must cover exactly the held symbols with numeric marks"
            )
        book.terminal_liquidate(prices, pd.Timestamp(action_date))
    elif same_day and kind == "terminal_liquidate":
        receipt = state["receipt"]
        if (
            set(values) != {"date"}
            or receipt is None
            or action_date != date(_date(receipt["actual_date"]).year, 12, 31)
            or owner._book._lots
        ):
            raise ValueError("Terminal close requires a settled receipt and a flat year-end book")
        book.terminal_liquidate({}, pd.Timestamp(action_date))
    else:
        _action(book, command)
    owner = book._journal_opening_book()
    ledger = owner._book
    if kind == "close_and_fund" and ledger.unpaid_tax != 0:
        raise ValueError("Close must be fully paid")
    if ledger._paid > sum(ledger._assessments.values()):
        raise ValueError("Overpayment and refund are unsupported")
    allowed_wash = state.get("wash_funding", False)
    terminal_losses = state["terminal_losses"] and kind == "terminal_liquidate"
    if terminal_losses:
        loss_symbols = {
            sale.symbol
            for sale in ledger._sales
            if sale.ref_seq > prior_events and sale.realization.gain < 0
        }
        if any(
            item.kind == "buy"
            and item.payload["symbol"] in loss_symbols
            and pd.Timestamp(action_date) - item.date <= WASH_WINDOW
            for item in ledger.events[:prior_events]
        ):
            raise ValueError("Terminal loss with a recent purchase is unsupported")
    if any(
        unsupported_loss(
            sale, allow_wash=allowed_wash, normalize_fractional=ledger._normalize_fractional_washes
        )
        or (sale.realization.gain < 0 and sale.ref_seq > prior_events and kind != "sell")
        for sale in ledger._sales
        if not (terminal_losses and sale.ref_seq > prior_events and sale.disallowed == 0)
    ) or any(
        item.kind in {"tax_adjustment", "carry_adjustment"}
        or (item.kind == "wash_adjustment" and not allowed_wash)
        for item in ledger.events[prior_events:]
    ):
        raise ValueError("Loss, wash and amendment history is unsupported")
    return None


def _action(book: Any, command: dict[str, Any]) -> None:
    """Replay only the explicitly supported commands."""
    if set(command) != {"kind", "inputs"} or command["kind"] not in {
        "interest",
        "buy",
        "sell",
        "entitle_dividend",
        "pay_dividend",
    }:
        raise ValueError("Unsupported journal command")
    values = dict(command["inputs"])
    if command["kind"] == "entitle_dividend":
        getattr(book, command["kind"])(**values)
        return
    value = values["date"]
    if not isinstance(value, str):
        raise ValueError("Command date must be ISO YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Command date must be ISO YYYY-MM-DD") from error
    if parsed.isoformat() != value:
        raise ValueError("Command date must be ISO YYYY-MM-DD")
    values["date"] = pd.Timestamp(parsed)
    getattr(book, command["kind"])(**values)


def _snapshot(book: Any, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return replay-derived cash, sale event IDs and event-chain head."""
    result = {
        "cash": book.cash,
        "event_count": len(book.events),
        "event_head": book.events[-1].hash,
        "sales": [{"seq": e.seq, **e.payload} for e in book.events if e.kind == "sell"],
    }
    if state is not None:
        result.update(blocked=state["blocked"], registered=list(state["registered"]))
        if "ric" in state:
            ledger = book._journal_opening_book()._book
            result.update(
                assessments={str(k): v for k, v in ledger._assessments.items()},
                paid=ledger._paid,
            )
            result["ordinary_distribution" if state["ordinary"] else "ric"] = state["ric"]
            if state["open_terminal"]:
                result["remaining_basis"] = sum(lot.qty * lot.per_share for lot in ledger._lots)
            if state.get("wash_funding"):
                result["wash_adjustments"] = [
                    {
                        **event.payload,
                        "date": event.date.date().isoformat(),
                        "acquired": event.payload["acquired"][:10],
                    }
                    for event in ledger.events
                    if event.kind == "wash_adjustment"
                ]
                result["tax_timeline"] = [
                    {
                        "seq": event.seq,
                        "kind": event.kind,
                        "date": event.date.date().isoformat(),
                        **event.payload,
                    }
                    for event in ledger.events
                    if event.kind
                    in {"tax_assessment", "funding_sale", "tax_adjustment", "tax_payment"}
                ]
    return result


def _replay(data: dict[str, Any]) -> tuple[Any, str, dict[str, Any] | None]:
    """Validate all pins and replay every transaction in recorded order."""
    try:
        if set(data) != {
            "version",
            "opening",
            "manifest",
            "opening_hash",
            "opening_event_head",
            "transactions",
        }:
            raise ValueError("Invalid journal fields")
        if type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("Unsupported journal")
        events = _manifest(data["manifest"])
        _check_opening(data["opening"], events)
        version = data["manifest"]["version"]
        state = (
            {"blocked": False, "registered": []} if version in (2, *DISTRIBUTION_VERSIONS) else None
        )
        if version in DISTRIBUTION_VERSIONS:
            state.update(
                ric=[],
                receipt=None,
                same_day=version in SAME_DAY_VERSIONS,
                open_terminal=version in OPEN_TERMINAL_VERSIONS,
                wash_funding=version in WASH_FUNDING_VERSIONS,
                terminal_losses=version == 10,
                ordinary=version == ORDINARY_VERSION,
            )
        opening_hash = _hash(
            {"version": 1, "opening": data["opening"], "manifest": data["manifest"]}
        )
        if opening_hash != data["opening_hash"] or not isinstance(data["transactions"], list):
            raise ValueError("Invalid opening pin")
        book = _opening(data["opening"])
        if version in WASH_FUNDING_VERSIONS and any(
            event.kind == "sell" and event.payload["gain"] < 0 for event in book.events
        ):
            raise ValueError("Opening loss history is unsupported")
        if not book.verify_chain() or book.events[-1].hash != data["opening_event_head"]:
            raise ValueError("Invalid opening event chain")
        if version in (9, 10):
            book._journal_opening_book()._book._normalize_fractional_washes = True
        previous = opening_hash
        seen: dict[str, dict[str, Any]] = {}
        for entry in data["transactions"]:
            fields = {"id", "command", "input_hash", "previous", "result", "hash"}
            if set(entry) not in (fields, fields | {"conflict_origin"}):
                raise ValueError("Invalid transaction fields")
            identifier = entry["id"]
            if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
                raise ValueError("Invalid transaction ID")
            if entry["previous"] != previous or entry["input_hash"] != _hash(entry["command"]):
                raise ValueError("Invalid transaction chain")
            unsigned = {key: value for key, value in entry.items() if key != "hash"}
            if entry["hash"] != _hash(unsigned):
                raise ValueError("Invalid transaction hash")
            origin = entry.get("conflict_origin")
            if "conflict_origin" in entry:
                if not isinstance(origin, dict) or set(origin) != {
                    "version",
                    "caller_id",
                    "command_hash",
                    "previous",
                }:
                    raise ValueError("Invalid conflict origin")
                caller_id = origin["caller_id"]
                original = seen.get(caller_id) if isinstance(caller_id, str) else None
                if (
                    type(origin["version"]) is not int
                    or origin["version"] != 1
                    or original is None
                    or original["command"].get("kind") != "receipt"
                    or entry["command"].get("kind") != "receipt"
                    or original["input_hash"] == entry["input_hash"]
                    or origin["command_hash"] != entry["input_hash"]
                    or origin["previous"] != previous
                    or state is None
                    or "ric" not in state
                    or state["receipt"] is None
                ):
                    raise ValueError("Invalid conflict origin")
                base = "receipt-conflict:" + _hash({"id": caller_id, "command": entry["command"]})
                candidate = base
                suffix = 0
                while candidate in seen:
                    suffix += 1
                    candidate = f"{base}:{suffix}"
                if identifier != candidate:
                    raise ValueError("Invalid conflict stop ID")
            if state is None:
                _action(book, entry["command"])
                error = None
            else:
                error = _guard(book, entry["command"], events, state)
            if origin is not None and (error != "Invalid receipt" or not state["blocked"]):
                raise ValueError("Invalid conflict stop")
            if entry["result"] != _snapshot(book, state) or not book.verify_chain():
                raise ValueError("Replay differs from recorded event chain")
            seen[identifier] = entry
            previous = entry["hash"]
        return book, previous, state
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Invalid journal") from error


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects at every nesting level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate journal key")
        result[key] = value
    return result


def _load(path: Path) -> tuple[dict[str, Any], Any, str, dict[str, Any] | None]:
    """Load a complete existing journal without creating one."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=_unique_object)
        book, head, state = _replay(data)
        return data, book, head, state
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Corrupt journal") from error


def _check_opening(opening: dict[str, Any], events: list[dict[str, Any]]) -> None:
    """Reject known events whose controls would be bypassed during opening replay."""
    window = _day(opening["window_start"]).date()
    if any(_date(event["ex_date"]) <= window for event in events):
        raise ValueError("Known event overlaps opening replay")


class JournalBlocked(ValueError):
    """Report a durably committed stop and its independently retainable result."""

    def __init__(self, message: str, result: dict[str, Any]) -> None:
        """Keep the committed head available to the caller."""
        super().__init__(message)
        self.result = result


def initial_head(opening: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Derive the initial head from caller-retained opening inputs."""
    return _hash({"version": 1, "opening": opening, "manifest": manifest})


def _validate_head(head: str) -> None:
    """Reject absent and malformed external heads."""
    if (
        not isinstance(head, str)
        or len(head) != 64
        or any(c not in "0123456789abcdef" for c in head)
    ):
        raise ValueError("Invalid expected journal head")


def _result(book: Any, state: dict[str, Any] | None, head: str) -> dict[str, Any]:
    """Return the replayed snapshot with its externally retainable head."""
    return {**_snapshot(book, state), "head": head}


def _blocked(result: dict[str, Any], command: dict[str, Any]) -> None:
    """Report a committed guard stop while preserving its head."""
    if result.get("blocked"):
        message = (
            "Invalid registration" if command["kind"] == "register_event" else "Invalid receipt"
        )
        raise JournalBlocked(message, result)


def create(
    path: str | Path, opening: dict[str, Any], manifest: dict[str, Any], expected_head: str
) -> dict[str, Any]:
    """Create from opening inputs whose head the caller retained beforehand."""
    _validate_head(expected_head)
    path = _path(path)
    with _locked(path):
        if path.exists():
            raise ValueError("Journal already exists")
        _check_opening(opening, _manifest(manifest))
        if initial_head(opening, manifest) != expected_head:
            raise ValueError("Expected journal head mismatch")
        book = _opening(opening)
        data = {
            "version": 1,
            "opening": opening,
            "manifest": manifest,
            "opening_hash": expected_head,
            "opening_event_head": book.events[-1].hash,
            "transactions": [],
        }
        book, head, state = _replay(data)
        _write(path, data)
        return _result(book, state, head)


def read(path: str | Path, expected_head: str) -> dict[str, Any]:
    """Replay only if the result matches the caller's retained head."""
    _validate_head(expected_head)
    path = _path(path)
    with _locked(path):
        _, book, head, state = _load(path)
        if head != expected_head:
            raise ValueError("Expected journal head mismatch")
        _sync_directory(path.parent)
        return _result(book, state, head)


def transact(
    path: str | Path,
    identifier: str,
    command: dict[str, Any],
    expected_head: str,
    *,
    uncertain_retry: bool = False,
) -> dict[str, Any]:
    """Advance a retained head or recover its exact uncertain successor."""
    _validate_head(expected_head)
    if type(uncertain_retry) is not bool:
        raise ValueError("Invalid uncertain retry flag")
    path = _path(path)
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Invalid transaction ID")
    command = json.loads(_encoded(command))
    input_hash = _hash(command)
    with _locked(path):
        data, book, previous, state = _load(path)
        if previous != expected_head:
            entry = data["transactions"][-1] if data["transactions"] else None
            origin = entry.get("conflict_origin") if entry else None
            direct = entry and entry["id"] == identifier and origin is None
            bound = origin == {
                "version": 1,
                "caller_id": identifier,
                "command_hash": input_hash,
                "previous": expected_head,
            }
            if not (
                uncertain_retry
                and entry
                and entry["previous"] == expected_head
                and entry["input_hash"] == input_hash
                and (direct or bound)
            ):
                raise ValueError("Expected journal head mismatch")
            _sync_directory(path.parent)
            result = _result(book, state, previous)
            _blocked(result, command)
            return result
        conflict_origin = None
        occupied = {entry["id"]: entry for entry in data["transactions"]}
        prior = occupied.get(identifier)
        if prior is not None:
            if (
                prior.get("conflict_origin") is not None
                or prior["input_hash"] == input_hash
                or state is None
                or "ric" not in state
                or state["blocked"]
                or state["receipt"] is None
                or prior["command"].get("kind") != "receipt"
                or command.get("kind") != "receipt"
            ):
                raise ValueError("Conflicting transaction ID")
            conflict_origin = {
                "version": 1,
                "caller_id": identifier,
                "command_hash": input_hash,
                "previous": previous,
            }
            base = "receipt-conflict:" + _hash({"id": identifier, "command": command})
            identifier = base
            suffix = 0
            while identifier in occupied:
                suffix += 1
                identifier = f"{base}:{suffix}"
        if state is None:
            _action(book, command)
            error = None
        else:
            error = _guard(book, command, _manifest(data["manifest"]), state)
        entry = {
            "id": identifier,
            "command": command,
            "input_hash": input_hash,
            "previous": previous,
            "result": _snapshot(book, state),
        }
        if conflict_origin is not None:
            entry["conflict_origin"] = conflict_origin
        entry["hash"] = _hash(entry)
        data["transactions"].append(entry)
        _write(path, data)
        result = _result(book, state, entry["hash"])
        if error:
            raise JournalBlocked(error, result)
        return result
