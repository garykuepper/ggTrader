"""Check synthetic opening positions and the wash-history boundary."""

from typing import Any

import opening_history
import pandas as pd
import pytest
from tax_lots import TaxLotBook, TaxParams

pytestmark = pytest.mark.study


def seed(**overrides: object) -> dict[str, Any]:
    """Return a synthetic historical lot."""
    return {
        "symbol": "XYZ",
        "qty": 10,
        "basis_per_share": 100,
        "acquired": "2023-01-01",
        "purchased": "2023-01-01",
        "replacement_used": False,
        **overrides,
    }


def build(
    lots: list[dict[str, Any]], history: list[dict[str, Any]], **overrides: object
) -> TaxLotBook:
    """Construct a book with a complete synthetic history boundary."""
    return opening_history.import_opening_history(
        TaxParams(),
        cash=1000,
        history_start="2024-12-01",
        window_start="2025-01-01",
        lots=lots,
        history=history,
        no_pending_prior_washes=True,
        complete_history=True,
        **overrides,
    )


def test_mixed_term_opening_lots_keep_basis_dates_and_audit() -> None:
    book = build(
        [seed(), seed(qty=5, basis_per_share=120, acquired="2024-06-01", purchased="2024-06-01")],
        [],
    )
    sales = book.sell("XYZ", 6, 130, pd.Timestamp("2025-02-01"))
    assert [(s.qty, s.basis, s.term) for s in sales] == [(5, 600, "ST"), (1, 100, "LT")]
    assert book.cash == 1780
    assert [event.kind for event in book.events] == [
        "opening_history",
        "opening_lot",
        "opening_lot",
        "sell",
        "sell",
    ]
    assert book.verify_chain()


def test_pre_window_loss_matches_window_buy_and_retains_audit() -> None:
    book = build(
        [seed()], [{"kind": "sell", "symbol": "XYZ", "qty": 10, "price": 70, "date": "2024-12-20"}]
    )
    book.buy("OTHER", 2, 70, pd.Timestamp("2025-01-02"))
    book.buy("XYZ", 5, 70, pd.Timestamp("2025-01-03"))
    sales = book.sell("XYZ", 5, 100, pd.Timestamp("2025-02-10"))
    assert (sales[0].basis, sales[0].gain, sales[0].term) == (500, 0, "LT")
    assert [event.kind for event in book.events].count("wash_adjustment") == 1
    assert book.verify_chain()


@pytest.mark.parametrize(
    "changes",
    [
        {"qty": 0},
        {"qty": float("nan")},
        {"basis_per_share": -1},
        {"acquired": "NaT"},
        {"purchased": "2024-12-01"},
        {"acquired": "2024-02-01", "purchased": "2024-01-01"},
        {"replacement_used": "no"},
    ],
)
def test_rejects_invalid_seed(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build([seed(**changes)], [])


def test_rejects_insufficient_history_and_invalid_order() -> None:
    with pytest.raises(ValueError):
        opening_history.import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-12-03",
            window_start="2025-01-01",
            lots=[],
            history=[],
            no_pending_prior_washes=True,
            complete_history=True,
        )
    with pytest.raises(ValueError):
        build([], [{"kind": "buy", "symbol": "XYZ", "qty": 1, "price": 1, "date": "2025-01-01"}])
    with pytest.raises(ValueError):
        opening_history.import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-12-01",
            window_start="2025-01-01",
            lots=[],
            history=[],
            no_pending_prior_washes=False,
            complete_history=True,
        )


def test_boundary_replacement_is_matched_to_pre_window_sale() -> None:
    book = build(
        [seed(), seed(qty=5, basis_per_share=80, acquired="2024-11-30", purchased="2024-11-30")],
        [{"kind": "sell", "symbol": "XYZ", "qty": 10, "price": 70, "date": "2024-12-30"}],
    )
    replacement = book.sell("XYZ", 5, 110, pd.Timestamp("2025-02-01"))[0]
    assert (replacement.basis, replacement.gain, replacement.term) == (550, 0, "LT")
    assert book.verify_chain()


def test_rejects_missing_completeness_attestation_and_unordered_history() -> None:
    with pytest.raises(ValueError):
        opening_history.import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-12-01",
            window_start="2025-01-01",
            lots=[],
            history=[],
            no_pending_prior_washes=True,
            complete_history=False,
        )
    with pytest.raises(ValueError):
        build(
            [],
            [
                {"kind": "buy", "symbol": "XYZ", "qty": 1, "price": 1, "date": "2024-12-03"},
                {"kind": "sell", "symbol": "XYZ", "qty": 1, "price": 1, "date": "2024-12-02"},
            ],
        )
