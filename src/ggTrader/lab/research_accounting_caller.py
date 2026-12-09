"""Retain a research journal's head and pending request across restarts."""

import fcntl
import json
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _encode(value: Any) -> bytes:
    """Encode persisted requests without lossy numeric coercion."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sync_directory(path: Path) -> None:
    """Confirm the caller state's directory entry is durable."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write(path: Path, value: dict[str, Any]) -> None:
    """Publish and sync caller state independently of the journal."""
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(_encode(value))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DurableCaller:
    """Serialize one caller's journal operations using separately retained intent."""

    def __init__(self, path: Path, backend: Any) -> None:
        """Bind to an existing caller state and a journal-compatible backend."""
        self.path = Path(path).resolve()
        if self.path.name.endswith(".lock"):
            raise ValueError("Caller path cannot end in .lock")
        self.backend = backend

    @contextmanager
    def _lock(self) -> Iterator[None]:
        descriptor = os.open(
            str(self.path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(descriptor, "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self) -> dict[str, Any]:
        with self.path.open("rb") as source:
            state = json.load(source)
        if (
            not isinstance(state, dict)
            or type(state.get("version")) is not int
            or state["version"] != 1
        ):
            raise ValueError("Invalid caller state")
        return state

    @classmethod
    def create(
        cls,
        path: Path,
        journal: Path,
        backend: Any,
        opening: dict[str, Any],
        manifest: dict[str, Any],
    ) -> "DurableCaller":
        """Persist opening intent before creating the separately pinned journal."""
        caller = cls(path, backend)
        journal_path = Path(journal).resolve()
        if (
            caller.path == journal_path
            or caller.path == Path(str(journal_path) + ".lock")
            or journal_path == Path(str(caller.path) + ".lock")
        ):
            raise ValueError("Caller and journal paths must be distinct")
        opening = json.loads(_encode(opening))
        manifest = json.loads(_encode(manifest))
        pin = backend.initial_head(opening, manifest)
        with caller._lock():
            if caller.path.exists():
                raise ValueError("Caller state already exists")
            state = {
                "version": 1,
                "journal": str(journal_path),
                "head": pin,
                "pending": {"kind": "create", "opening": opening, "manifest": manifest},
                "last": None,
            }
            _write(caller.path, state)
            backend.create(journal_path, opening, manifest, pin)
            state["pending"] = None
            _write(caller.path, state)
        return caller

    def read(self) -> dict[str, Any]:
        """Read only against an independently persisted confirmed head."""
        with self._lock():
            state = self._load()
            if state["pending"] is not None:
                raise ValueError("Pending request must be recovered first")
            result = self.backend.read(state["journal"], state["head"])
            _sync_directory(self.path.parent)
            return result

    def recover_create(self) -> dict[str, Any]:
        """Finish a pending creation using only the independently retained pin."""
        with self._lock():
            state = self._load()
            pending = state["pending"]
            if pending is None and state["last"] is None:
                result = self.backend.read(state["journal"], state["head"])
                _sync_directory(self.path.parent)
                return result
            if not isinstance(pending, dict) or pending.get("kind") != "create":
                raise ValueError("No pending creation")
            journal = Path(state["journal"])
            if journal.exists():
                result = self.backend.read(journal, state["head"])
            else:
                result = self.backend.create(
                    journal, pending["opening"], pending["manifest"], state["head"]
                )
            state["pending"] = None
            _write(self.path, state)
            return result

    def transact(
        self,
        identifier: str,
        command: dict[str, Any],
        *,
        preflight: Callable[[str, str, dict[str, Any], str], None] | None = None,
    ) -> dict[str, Any]:
        """Validate new intent if requested, then persist and execute it under the caller lock."""
        request = {"kind": "transaction", "id": identifier, "command": json.loads(_encode(command))}
        with self._lock():
            state = self._load()
            pending = state["pending"]
            last = state["last"]
            if (
                pending is None
                and last is not None
                and _encode(last["request"]) == _encode(request)
            ):
                self.backend.read(state["journal"], state["head"])
                _sync_directory(self.path.parent)
                if last["blocked"]:
                    raise self.backend.JournalBlocked(last["message"], last["result"])
                return last["result"]
            if pending is not None and _encode(pending) != _encode(request):
                raise ValueError("Another request requires recovery")
            retry = pending is not None
            if not retry:
                if preflight is not None:
                    preflight(state["journal"], identifier, request["command"], state["head"])
                state["pending"] = request
                _write(self.path, state)
            blocked = None
            try:
                result = self.backend.transact(
                    state["journal"],
                    identifier,
                    request["command"],
                    state["head"],
                    uncertain_retry=retry,
                )
            except self.backend.JournalBlocked as error:
                result, blocked = error.result, str(error)
            except ValueError:
                self.backend.read(state["journal"], state["head"])
                state["pending"] = None
                _write(self.path, state)
                raise
            state["head"] = result["head"]
            state["pending"] = None
            state["last"] = {
                "request": request,
                "result": result,
                "blocked": blocked is not None,
                "message": blocked,
            }
            _write(self.path, state)
            if blocked is not None:
                raise self.backend.JournalBlocked(blocked, result)
            return result
