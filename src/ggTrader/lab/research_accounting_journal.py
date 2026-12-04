"""Replay a limited shared accounting account under a retained journal head."""

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ggTrader.lab.research_accounting import ResearchAccounting
from ggTrader.lab.research_accounting_caller import _encode, _sync_directory, _write


class JournalBlocked(ValueError):
    """Reserve the caller protocol's durable blocked-outcome type."""

    def __init__(self, message: str, result: dict[str, Any]) -> None:
        """Retain the blocked result and its head."""
        super().__init__(message)
        self.result = result


def _hash(value: Any) -> str:
    """Hash the canonical representation of a journal record."""
    return hashlib.sha256(_encode(value)).hexdigest()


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
    """Open only supported synthetic inputs and an explicitly empty manifest."""
    if (
        not isinstance(manifest, dict)
        or manifest != {"version": 1, "events": []}
        or type(manifest.get("version")) is not int
    ):
        raise ValueError("Only the empty synthetic manifest is supported")
    if not isinstance(opening, dict):
        raise ValueError("Invalid opening")
    values = dict(opening)
    kind = values.pop("kind", "cash")
    if kind == "cash":
        return ResearchAccounting(**values)
    if kind == "lots":
        return ResearchAccounting.from_lots(**values)
    if kind == "history":
        return ResearchAccounting.from_history(**values)
    raise ValueError("Unsupported opening")


def _execute(owner: ResearchAccounting, command: dict[str, Any]) -> dict[str, Any]:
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
        "classify",
        "close_and_fund",
        "close_year",
    }
    if not isinstance(kind, str) or kind not in allowed or not isinstance(inputs, dict):
        raise ValueError("Unsupported command")
    try:
        getattr(owner, kind)(**inputs)
    except TypeError as error:
        raise ValueError("Invalid command inputs") from error
    return json.loads(_encode(owner.snapshot()))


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
    seen: set[str] = set()
    for record in data["transactions"]:
        if not isinstance(record, dict) or set(record) != {
            "id",
            "command",
            "previous",
            "result",
            "hash",
        }:
            raise ValueError("Invalid journal record")
        ident = record["id"]
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            raise ValueError("Invalid or duplicate transaction ID")
        seen.add(ident)
        payload = {key: record[key] for key in ("id", "command", "previous", "result")}
        if record["previous"] != head or record["hash"] != _hash(payload):
            raise ValueError("Invalid transaction hash")
        if _execute(owner, record["command"]) != record["result"]:
            raise ValueError("Journal replay result mismatch")
        head = record["hash"]
    return data, owner, head


def _result(owner: ResearchAccounting, head: str) -> dict[str, Any]:
    """Return a JSON-compatible snapshot tied to the confirmed journal head."""
    return {**json.loads(_encode(owner.snapshot())), "head": head}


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
            if not (
                uncertain_retry
                and last
                and last["previous"] == expected_head
                and last["id"] == identifier
                and _encode(last["command"]) == _encode(command)
            ):
                raise ValueError("Expected journal head mismatch")
            _sync_directory(path.parent)
            return _result(owner, head)
        if any(item["id"] == identifier for item in data["transactions"]):
            raise ValueError("Conflicting transaction ID")
        result = _execute(owner, command)
        record = {"id": identifier, "command": command, "previous": head, "result": result}
        record["hash"] = _hash(record)
        data["transactions"].append(record)
        _write(path, data)
        return {**result, "head": record["hash"]}
