"""Persist a narrowly scoped synthetic comparison command journal."""

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
from comparison_boundary import open_comparison
from tax_lots import TaxParams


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


def _action(book: Any, command: dict[str, Any]) -> None:
    """Replay only the explicitly supported commands."""
    if set(command) != {"kind", "inputs"} or command["kind"] not in {"interest", "buy", "sell"}:
        raise ValueError("Unsupported journal command")
    values = dict(command["inputs"])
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


def _snapshot(book: Any) -> dict[str, Any]:
    """Return replay-derived cash, sale event IDs and event-chain head."""
    return {
        "cash": book.cash,
        "event_count": len(book.events),
        "event_head": book.events[-1].hash,
        "sales": [{"seq": e.seq, **e.payload} for e in book.events if e.kind == "sell"],
    }


def _replay(data: dict[str, Any]) -> tuple[Any, str]:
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
        if (
            type(data["version"]) is not int
            or data["version"] != 1
            or not isinstance(data["manifest"], dict)
            or type(data["manifest"].get("version")) is not int
            or data["manifest"] != {"version": 1, "events": []}
        ):
            raise ValueError("Unsupported journal or manifest")
        opening_hash = _hash(
            {"version": 1, "opening": data["opening"], "manifest": data["manifest"]}
        )
        if opening_hash != data["opening_hash"] or not isinstance(data["transactions"], list):
            raise ValueError("Invalid opening pin")
        book = _opening(data["opening"])
        if not book.verify_chain() or book.events[-1].hash != data["opening_event_head"]:
            raise ValueError("Invalid opening event chain")
        previous = opening_hash
        seen: set[str] = set()
        for entry in data["transactions"]:
            if set(entry) != {"id", "command", "input_hash", "previous", "result", "hash"}:
                raise ValueError("Invalid transaction fields")
            identifier = entry["id"]
            if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
                raise ValueError("Invalid transaction ID")
            if entry["previous"] != previous or entry["input_hash"] != _hash(entry["command"]):
                raise ValueError("Invalid transaction chain")
            unsigned = {key: value for key, value in entry.items() if key != "hash"}
            if entry["hash"] != _hash(unsigned):
                raise ValueError("Invalid transaction hash")
            _action(book, entry["command"])
            if entry["result"] != _snapshot(book) or not book.verify_chain():
                raise ValueError("Replay differs from recorded event chain")
            seen.add(identifier)
            previous = entry["hash"]
        return book, previous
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


def _load(path: Path) -> tuple[dict[str, Any], Any, str]:
    """Load a complete existing journal without creating one."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=_unique_object)
        book, head = _replay(data)
        return data, book, head
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Corrupt journal") from error


def create(path: str | Path, opening: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Explicitly create a new journal; only an empty synthetic manifest is supported."""
    path = _path(path)
    with _locked(path):
        if path.exists():
            raise ValueError("Journal already exists")
        book = _opening(opening)
        data = {
            "version": 1,
            "opening": opening,
            "manifest": manifest,
            "opening_hash": _hash({"version": 1, "opening": opening, "manifest": manifest}),
            "opening_event_head": book.events[-1].hash,
            "transactions": [],
        }
        book, _ = _replay(data)
        _write(path, data)
        return _snapshot(book)


def read(path: str | Path) -> dict[str, Any]:
    """Replay an existing journal and return its verified snapshot."""
    path = _path(path)
    with _locked(path):
        _, book, _ = _load(path)
        return _snapshot(book)


def transact(path: str | Path, identifier: str, command: dict[str, Any]) -> dict[str, Any]:
    """Commit one command or resolve a retry by ID and input hash."""
    path = _path(path)
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Invalid transaction ID")
    command = json.loads(_encoded(command))
    with _locked(path):
        data, book, previous = _load(path)
        for entry in data["transactions"]:
            if entry["id"] == identifier:
                if entry["input_hash"] != _hash(command):
                    raise ValueError("Conflicting transaction ID")
                _sync_directory(path.parent)
                return _snapshot(book)
        _action(book, command)
        entry = {
            "id": identifier,
            "command": command,
            "input_hash": _hash(command),
            "previous": previous,
            "result": _snapshot(book),
        }
        entry["hash"] = _hash(entry)
        data["transactions"].append(entry)
        _write(path, data)
        return _snapshot(book)
