"""Shared synthetic tax-lot fixtures and caller-owned journal operations."""

import importlib
from pathlib import Path
from typing import Any

from tax_lots import TaxParams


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


def opening() -> dict:
    """Return the precommitted synthetic opening."""
    return {
        "params": {"st_rate": 0.24, "lt_rate": 0.15},
        "cash": 100,
        "history_start": "2024-10-01",
        "window_start": "2024-11-01",
        "lots": [
            {
                "symbol": "X",
                "qty": 1,
                "basis_per_share": 50,
                "acquired": "2024-06-01",
                "purchased": "2024-06-01",
                "replacement_used": False,
                "purchase_id": "X",
                "purchase_order": 1,
            }
        ],
        "history": [],
        "no_pending_prior_washes": True,
        "complete_history": True,
        "zero_prior_tax_history": True,
        "no_unrepresented_cash_movements": True,
        "no_pre_window_unpaid_receivables": True,
    }


def command(kind: str, **kwargs: object) -> dict:
    """Construct a command with explicit named inputs."""
    return {"kind": kind, "inputs": kwargs}


def worker(path: str, identifier: str, pin: str, queue: object) -> None:
    """Commit using the head handed off by the caller."""
    module = JournalClient()
    module.heads[path] = pin
    result = module.transact(path, identifier, command("interest", amount=20, date="2024-11-02"))
    queue.put(result["head"])


def manifest() -> dict:
    """Return the separately precommitted synthetic manifest."""
    return {
        "version": 2,
        "events": [
            {
                "id": "synthetic-X-1",
                "revision": "r1",
                "symbol": "X",
                "ex_date": "2024-11-05",
                "earliest_cash_date": "2024-11-10",
                "earliest_source": "synthetic-calendar-1",
            }
        ],
    }


def fixture() -> tuple[dict, dict]:
    """Return the precommitted opening and one pinned synthetic event."""
    values = opening()
    values["cash"] = 0
    values["lots"][0].update(qty=2, basis_per_share=3)
    manifest = {
        "version": 4,
        "events": [
            {
                "id": "ric-X",
                "revision": "r1",
                "symbol": "X",
                "ex_date": "2024-12-02",
                "earliest_cash_date": "2025-01-10",
                "earliest_source": "calendar-1",
                "issuer": "RIC",
                "declaration": "2024-11-15",
                "record": "2024-12-03",
                "scheduled": "2025-01-10",
                "cents_per_share": 500,
                "character": "nonqualified",
                "source": "distribution-1",
                "known_date": "2024-11-15",
            }
        ],
    }
    return values, manifest


def receipt(sales: list | None = None) -> dict:
    """Specify payment evidence and the optional actual-lot funding sale."""
    return command(
        "receipt",
        id="ric-X",
        revision="r1",
        actual_date="2025-01-10",
        observed_date="2025-01-15",
        source="receipt-1",
        receipt_id="receipt-id-1",
        receipt_revision="rev-1",
        observed_amount=10,
        as_of="2025-01-17",
        sales=sales or [],
        payment_date="2025-01-17",
    )


def january_inputs() -> tuple[dict, dict]:
    """Provide new synthetic issuer facts without amending the old hand case."""
    values = opening()
    values["cash"] = 0
    values["lots"][0]["basis_per_share"] = 100
    _, manifest = fixture()
    manifest["version"] = 6
    manifest["events"][0].update(
        earliest_cash_date="2025-01-02", scheduled="2025-01-02", cents_per_share=1000
    )
    return values, manifest


def make_book(params: TaxParams | None = None) -> object:
    """Create the precommitted opening positions."""
    module = importlib.import_module("comparison_boundary")
    lots = [
        {
            "symbol": symbol,
            "qty": qty,
            "basis_per_share": 50,
            "acquired": "2024-06-01",
            "purchased": "2024-06-01",
            "replacement_used": False,
            "purchase_id": symbol,
            "purchase_order": order,
        }
        for symbol, qty, order in [("X", 2, 1), ("Y", 1, 2)]
    ]
    return module.open_comparison(
        params or TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        zero_prior_tax_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
    )
