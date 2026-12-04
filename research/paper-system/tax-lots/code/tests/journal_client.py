"""Test caller that retains journal heads from its own confirmed operations."""

import importlib
from pathlib import Path
from typing import Any


class JournalClient:
    """Hold synthetic heads independently of the journal files."""

    def __init__(self) -> None:
        """Initialize caller-owned pins and uncertain operations."""
        object.__setattr__(self, "module", importlib.import_module("comparison_journal"))
        object.__setattr__(self, "heads", {})
        object.__setattr__(self, "pending", {})

    def __getattr__(self, name: str) -> Any:
        """Expose journal helpers for existing fault and corruption tests."""
        return getattr(self.module, name)

    def create(self, path: Path, opening: dict, manifest: dict) -> dict:
        """Retain the opening pin before attempting creation."""
        pin = self.module.initial_head(opening, manifest)
        self.heads[str(path)] = pin
        result = self.module.create(path, opening, manifest, pin)
        self.heads[str(path)] = result["head"]
        return result

    def read(self, path: Path) -> dict:
        """Read against the separately retained pin."""
        return self.module.read(path, self.heads.get(str(path), "0" * 64))

    def transact(self, path: Path, identifier: str, command: dict) -> dict:
        """Retain confirmed heads and explicitly retry uncertain operations."""
        key = str(path)
        request = (identifier, self.module._encoded(command))
        retry = self.pending.get(key) == request
        try:
            result = self.module.transact(
                path, identifier, command, self.heads.get(key, "0" * 64), uncertain_retry=retry
            )
        except self.module.JournalBlocked as error:
            self.heads[key] = error.result["head"]
            self.pending.pop(key, None)
            raise
        except OSError:
            self.pending[key] = request
            raise
        self.heads[key] = result["head"]
        self.pending.pop(key, None)
        return result
