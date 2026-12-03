"""Check that a terminal insolvency does not commit partial liquidation."""

import importlib

import pandas as pd
import pytest
from tax_lots import InsufficientCash, TaxLotBook, TaxParams

pytestmark = pytest.mark.study


def test_insolvent_terminal_sale_preserves_original_book() -> None:
    """A failed payment leaves the original lots, events, cash and tax intact."""
    module = importlib.util.find_spec("atomic_liquidation")
    assert module is not None, "atomic terminal liquidation is missing"
    liquidate = importlib.import_module("atomic_liquidation").terminal_liquidate
    book = TaxLotBook(TaxParams(), cash=1000)
    book.buy("X", 10, 100, pd.Timestamp("2024-01-01"))
    book.sell("X", 10, 200, pd.Timestamp("2024-12-31"))
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.buy("Y", 20, 100, pd.Timestamp("2025-01-01"))
    events = book.events
    with pytest.raises(InsufficientCash):
        liquidate(book, {"Y": 1}, pd.Timestamp("2025-01-02"))
    assert book.events == events
    assert book.cash == 0
    assert book.unpaid_tax == 240
    assert sum(lot.qty for lot in book._lots if lot.symbol == "Y") == 20


def test_successful_terminal_sale_commits_entire_result() -> None:
    """A solvent liquidation commits the sale and payment to the same book."""
    module = importlib.util.find_spec("atomic_liquidation")
    assert module is not None, "atomic terminal liquidation is missing"
    liquidate = importlib.import_module("atomic_liquidation").terminal_liquidate
    book = TaxLotBook(TaxParams(), cash=1000)
    book.buy("X", 10, 100, pd.Timestamp("2023-01-01"))
    assert liquidate(book, {"X": 150}, pd.Timestamp("2025-01-02")) == 1425
    assert book.cash == 1425
    assert book.unpaid_tax == 0
    assert not book._lots
    assert book.verify_chain()


def test_prior_loss_identity_and_events_survive_success() -> None:
    """A retained loss object continues to resolve its wash adjustments."""
    from atomic_liquidation import terminal_liquidate

    book = TaxLotBook(TaxParams(), cash=3000)
    book.buy("X", 10, 100, pd.Timestamp("2024-01-01"))
    loss = book.sell("X", 10, 80, pd.Timestamp("2024-12-01"))[0]
    book.buy("X", 10, 80, pd.Timestamp("2024-12-02"))
    date = pd.Timestamp("2024-12-03")
    assert book.loss_status(loss, date) == "final"
    events = book.events
    terminal_liquidate(book, {"X": 100}, date)
    assert book.loss_status(loss, date) == "final"
    assert book.events[: len(events)] == events


def test_residual_lot_prevents_commit() -> None:
    """The wrapper must not claim liquidation if a tiny lot remains."""
    from atomic_liquidation import terminal_liquidate

    book = TaxLotBook(TaxParams(), cash=2000)
    book.buy("X", 1000, 1, pd.Timestamp("2023-01-01"))
    book.buy("X", 0.0000000005, 0.5, pd.Timestamp("2023-01-02"))
    events = book.events
    with pytest.raises(ValueError, match="residual holdings"):
        terminal_liquidate(book, {"X": 2}, pd.Timestamp("2025-01-02"))
    assert book.events == events
