"""Check synthetic opening positions and the wash-history boundary."""

from copy import deepcopy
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
        "purchase_id": "first",
        "purchase_order": 1,
        **overrides,
    }


def build(
    lots: list[dict[str, Any]], history: list[dict[str, Any]], **overrides: object
) -> opening_history.OpeningBook:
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
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=True,
        **overrides,
    )


def test_mixed_term_opening_lots_keep_basis_dates_and_audit() -> None:
    book = build(
        [
            seed(),
            seed(
                qty=5,
                basis_per_share=120,
                acquired="2024-06-01",
                purchased="2024-06-01",
                purchase_id="second",
                purchase_order=2,
            ),
        ],
        [],
    )
    sales = book.sell("XYZ", 6, 130, pd.Timestamp("2025-02-01"))
    assert [(s.qty, s.basis, s.term) for s in sales] == [(5, 600, "ST"), (1, 100, "LT")]
    assert book.cash == 1780
    assert [event.kind for event in book.events] == [
        "opening_history",
        "opening_lot",
        "opening_lot",
        "tax_assessment",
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
            no_unrepresented_cash_movements=True,
            no_pre_window_unpaid_receivables=True,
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
            no_unrepresented_cash_movements=True,
            no_pre_window_unpaid_receivables=True,
        )


def test_boundary_replacement_is_matched_to_pre_window_sale() -> None:
    book = build(
        [
            seed(),
            seed(
                qty=5,
                basis_per_share=80,
                acquired="2024-11-30",
                purchased="2024-11-30",
                purchase_id="second",
                purchase_order=2,
            ),
        ],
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


def test_imported_slices_match_direct_replay_on_sale_and_later_wash() -> None:
    direct = TaxLotBook(TaxParams(), cash=3000)
    direct.buy("XYZ", 5, 100, pd.Timestamp("2023-01-01"))
    direct.sell("XYZ", 5, 70, pd.Timestamp("2024-11-01"))
    direct.buy("XYZ", 10, 70, pd.Timestamp("2024-11-20"))
    imported = build(
        [
            seed(
                qty=5,
                basis_per_share=100,
                acquired="2023-01-20",
                purchased="2024-11-20",
                replacement_used=True,
                purchase_id="1",
            ),
            seed(
                qty=5,
                basis_per_share=70,
                acquired="2024-11-20",
                purchased="2024-11-20",
                purchase_id="1",
            ),
        ],
        [{"kind": "sell", "symbol": "XYZ", "qty": 5, "price": 80, "date": "2024-12-02"}],
    )
    date = pd.Timestamp("2024-12-02")
    a = direct.sell("XYZ", 5, 80, date)
    b = [event.payload for event in imported.events if event.kind == "sell"]
    assert [(x.basis, x.gain) for x in a] == [(x["basis"], x["gain"]) for x in b]
    direct.buy("XYZ", 5, 70, pd.Timestamp("2025-01-01"))
    imported.buy("XYZ", 5, 70, pd.Timestamp("2025-01-01"))
    for book in (direct, imported):
        adjustment = [e for e in book.events if e.kind == "wash_adjustment"][-1]
        sale = book.events[adjustment.payload["ref_seq"] - 1]
        assert sale.kind == "sell"
        assert adjustment.payload["sold_lot_id"] == sale.payload["lot_id"]
        assert adjustment.payload["disallowed"] == 100


def test_same_day_purchases_follow_explicit_order_not_input_order() -> None:
    a = seed(qty=5, acquired="2024-11-20", purchased="2024-11-20", purchase_id="a")
    b = seed(
        qty=5, acquired="2024-11-20", purchased="2024-11-20", purchase_id="b", purchase_order=2
    )
    results = []
    for rows in ([a, b], [b, a]):
        book = build(rows, [])
        sold = book.sell("XYZ", 5, 80, pd.Timestamp("2025-01-01"))[0].lot_id
        results.append(
            next(
                e.payload["purchase_id"]
                for e in book.events
                if e.kind == "opening_lot" and e.payload["lot_id"] == sold
            )
        )
    assert results == ["a", "a"]
    with pytest.raises((ValueError, KeyError)):
        build([{key: value for key, value in seed().items() if key != "purchase_order"}], [])


def test_boundary_rejects_backdated_and_noncanonical_actions() -> None:
    book = build([seed(purchase_id="a")], [])
    with pytest.raises(ValueError):
        book.buy("XYZ", 1, 1, pd.Timestamp("2024-12-31"))
    book.interest(1, pd.Timestamp("2025-01-03"))
    with pytest.raises(ValueError):
        book.sell("XYZ", 1, 1, pd.Timestamp("2025-01-02"))
    with pytest.raises(ValueError):
        book.buy("XYZ ", 1, 1, pd.Timestamp("2025-01-04"))
    with pytest.raises(ValueError):
        build([seed(symbol="XYZ ", purchase_id="a")], [])


def test_opening_event_pins_tax_rates() -> None:
    book = opening_history.import_opening_history(
        TaxParams(st_rate=0.31, lt_rate=0.12),
        cash=0,
        history_start="2024-12-01",
        window_start="2025-01-01",
        lots=[],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=True,
    )
    assert book.events[0].payload["st_rate"] == 0.31
    assert book.events[0].payload["lt_rate"] == 0.12


def test_ambiguous_slices_and_duplicate_purchase_order_fail_closed() -> None:
    with pytest.raises(ValueError):
        build([seed(), seed(replacement_used=True)], [])
    with pytest.raises(ValueError):
        build([seed(), seed(purchase_id="different")], [])


@pytest.mark.parametrize("action", ["split", "rename", "dividend", "year_end", "pay_tax"])
def test_other_mutations_reject_backdated_dates(action: str) -> None:
    book = build([seed()], [])
    book.interest(1, pd.Timestamp("2025-02-01"))
    date = pd.Timestamp("2025-01-31")
    calls = {
        "split": lambda: book.split("XYZ", 2, date),
        "rename": lambda: book.rename("XYZ", "ABC", date),
        "dividend": lambda: book.dividend("XYZ", 1, date, True),
        "year_end": lambda: book.year_end(2024, date),
        "pay_tax": lambda: book.pay_tax(0, date),
    }
    before = book.events
    with pytest.raises(ValueError):
        calls[action]()
    assert book.events == before


def test_multiple_unused_slices_of_purchase_are_rejected_in_either_order() -> None:
    first = seed(qty=5, acquired="2024-11-20", purchased="2024-11-20")
    second = seed(qty=5, basis_per_share=110, acquired="2024-11-20", purchased="2024-11-20")
    for rows in ([first, second], [second, first]):
        with pytest.raises(ValueError):
            build(rows, [])


def test_unused_slice_cannot_carry_an_earlier_holding_period() -> None:
    with pytest.raises(ValueError):
        build([seed(acquired="2023-01-01", purchased="2024-11-20")], [])


def test_dotted_ticker_cannot_bypass_wash_matching() -> None:
    with pytest.raises(ValueError):
        build([seed(symbol="BRK.B")], [])
    with pytest.raises(ValueError):
        build([], [{"kind": "buy", "symbol": "BRK.B", "qty": 1, "price": 1, "date": "2024-12-02"}])
    book = build([seed(symbol="BRK-B")], [])
    with pytest.raises(ValueError):
        book.buy("BRK.B", 1, 1, pd.Timestamp("2025-01-02"))
    with pytest.raises(ValueError):
        book.liquidation_value({"BRK.B": 1, "BRK-B": 1}, pd.Timestamp("2025-01-02"))


def test_unbound_ledger_method_cannot_backdate_or_mutate_book() -> None:
    book = build([], [])
    book.interest(1, pd.Timestamp("2025-02-01"))
    before = (book.cash, book.events)
    with pytest.raises((TypeError, AttributeError, ValueError)):
        TaxLotBook.interest(book, 10, pd.Timestamp("2025-01-01"))
    assert (book.cash, book.events) == before
    wrapped = getattr(book.interest, "__wrapped__", None)
    if wrapped is not None:
        with pytest.raises((TypeError, AttributeError, ValueError)):
            wrapped(book, 10, pd.Timestamp("2025-01-01"))
        assert (book.cash, book.events) == before


def test_tax_params_cannot_change_after_opening_event() -> None:
    book = build([], [])
    with pytest.raises((AttributeError, TypeError)):
        book.params = TaxParams(st_rate=0.99)
    book.interest(100, pd.Timestamp("2025-01-02"))
    assert book.year_end(2025, pd.Timestamp("2025-12-31")) == 24


def test_slash_ticker_cannot_bypass_wash_matching() -> None:
    book = build([seed(symbol="BRK-B")], [])
    with pytest.raises(ValueError):
        book.buy("BRK/B", 1, 100, pd.Timestamp("2025-01-02"))


def test_overflowing_dividend_does_not_mutate_book() -> None:
    book = build([seed(qty=2)], [])
    before = (book.cash, book.events)
    with pytest.raises(ValueError):
        book.dividend("XYZ", 1e308, pd.Timestamp("2025-02-01"), True)
    assert (book.cash, book.events) == before
    book.interest(1, pd.Timestamp("2025-01-02"))


def test_annual_dividend_overflow_does_not_mutate_book() -> None:
    book = build([seed(qty=1)], [])
    book.dividend("XYZ", 1e308, pd.Timestamp("2025-02-02"), True)
    book.buy("OTHER", 1, 1e308, pd.Timestamp("2025-02-03"))
    before = (book.cash, book.events, book.unpaid_tax)
    with pytest.raises(ValueError):
        book.dividend("XYZ", 1e308, pd.Timestamp("2025-02-06"), True)
    assert (book.cash, book.events, book.unpaid_tax) == before
    book.interest(1, pd.Timestamp("2025-02-05"))


def test_loss_status_rejects_alias_without_advancing_boundary() -> None:
    from dataclasses import replace

    book = build([seed(symbol="BRK-B")], [])
    sale = book.sell("BRK-B", 1, 80, pd.Timestamp("2025-01-02"))[0]
    with pytest.raises(ValueError):
        book.loss_status(replace(sale, symbol="BRK/B"), pd.Timestamp("2025-02-01"))
    book.interest(1, pd.Timestamp("2025-01-03"))


def test_successful_dividend_preserves_prior_sale_identity() -> None:
    book = build([seed(qty=10)], [])
    loss = book.sell("XYZ", 5, 80, pd.Timestamp("2025-02-02"))[0]
    book.dividend("XYZ", 1, pd.Timestamp("2025-02-03"), True)
    book.buy("XYZ", 5, 80, pd.Timestamp("2025-02-04"))
    assert book.loss_status(loss, pd.Timestamp("2025-02-05")) == "final"
    assert book.verify_chain()


def test_replay_rejects_unattested_cash_movements_including_paid_tax() -> None:
    """A January tax payment after a December gain cannot be silently omitted."""
    direct = TaxLotBook(TaxParams(), cash=1000)
    direct.buy("XYZ", 10, 100, pd.Timestamp("2023-01-01"))
    direct.sell("XYZ", 10, 200, pd.Timestamp("2024-12-31"))
    assert direct.year_end(2024, pd.Timestamp("2024-12-31")) == 150
    direct.pay_tax(150, pd.Timestamp("2025-01-02"))
    assert direct.cash == 1850 and direct.unpaid_tax == 0
    with pytest.raises(ValueError, match="cash movements"):
        opening_history.import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-12-01",
            window_start="2025-02-01",
            lots=[seed()],
            history=[
                {"kind": "sell", "symbol": "XYZ", "qty": 10, "price": 200, "date": "2024-12-31"},
            ],
            no_pending_prior_washes=True,
            complete_history=True,
            zero_prior_tax_history=True,
        )


@pytest.mark.parametrize("name", ["cf_st", "cf_lt", "unpaid_tax"])
def test_unattested_same_year_tax_properties_are_unknown(name: str) -> None:
    book = opening_history.import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
    )
    with pytest.raises(ValueError, match="prior tax"):
        getattr(book, name)


def test_december_loss_carry_adjustment_recorded_when_tax_unchanged() -> None:
    book = build(
        [seed()], [{"kind": "sell", "symbol": "XYZ", "qty": 10, "price": 70, "date": "2024-12-31"}]
    )
    assessment = next(e for e in book.events if e.kind == "tax_assessment")
    assert (assessment.payload["amount"], assessment.payload["cf_lt"]) == (0, -300)
    book.buy("XYZ", 5, 70, pd.Timestamp("2025-01-01"))
    assert book.unpaid_tax == 0 and book.cf_lt == -150
    adjustment = next(e for e in book.events if e.kind == "carry_adjustment")
    assert adjustment.payload == {
        "version": 1,
        "ref_seq": assessment.seq,
        "year": 2024,
        "previous_cf_st": 0,
        "previous_cf_lt": -300,
        "cf_st": 0,
        "cf_lt": -150,
    }
    assert book.verify_chain()


@pytest.mark.parametrize("replay", [True, False])
def test_snapped_buy_records_authoritative_cash_without_duplicate_fill(replay: bool) -> None:
    """The book's exact snapped balance is replayable for historical and later buys."""
    fill = {"kind": "buy", "symbol": "XYZ", "qty": 0.1, "price": 3, "date": "2024-12-02"}
    book = opening_history.import_opening_history(
        TaxParams(),
        cash=0.3,
        history_start="2024-12-01",
        window_start="2025-01-01",
        lots=[],
        history=[fill] if replay else [],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=True,
    )
    if not replay:
        book.buy("XYZ", 0.1, 3, pd.Timestamp("2025-01-02"))
    buys = [e for e in book.events if e.kind == "buy"]
    balances = [e for e in book.events if e.kind == "buy_cash_balance"]
    assert len(buys) == len(balances) == 1
    assert balances[0].date == buys[0].date
    assert balances[0].payload == {"version": 1, "ref_seq": buys[0].seq, "cash": 0.0}
    cash = 0.0
    for event in book.events:
        if event.kind == "opening_history":
            cash += event.payload["cash"]
        elif event.kind == "buy":
            cash -= event.payload["qty"] * event.payload["price"]
        elif event.kind == "buy_cash_balance":
            cash = event.payload["cash"]
    assert cash == book.cash == 0.0
    assert book.verify_chain()


def test_overflowing_interest_cannot_poison_later_buys() -> None:
    book = build([], [])
    book.interest(1e308, pd.Timestamp("2025-01-02"))
    before = (book.cash, book.events)
    with pytest.raises(ValueError, match="nonfinite"):
        book.interest(1e308, pd.Timestamp("2025-01-03"))
    assert (book.cash, book.events) == before
    book.buy("XYZ", 1, 1, pd.Timestamp("2025-01-03"))
    assert book.verify_chain()


def test_terminal_insolvency_rolls_back_all_state_and_date() -> None:
    from tax_lots import InsufficientCash

    book = build([], [])
    book.buy("X", 10, 100, pd.Timestamp("2025-01-02"))
    book.sell("X", 10, 200, pd.Timestamp("2025-12-30"))
    book.year_end(2025, pd.Timestamp("2025-12-31"))
    book.buy("Y", 20, 100, pd.Timestamp("2026-01-02"))
    before = (book.cash, book.events, book.unpaid_tax)
    with pytest.raises(InsufficientCash):
        book.terminal_liquidate({"Y": 1}, pd.Timestamp("2026-02-01"))
    assert (book.cash, book.events, book.unpaid_tax) == before
    assert book.liquidation_value({"Y": 100}, pd.Timestamp("2026-01-03")) > 0
    assert book.verify_chain()


def test_cross_year_wash_reassessment_overflow_rolls_back() -> None:
    """A failed replacement must not alter a closed year's assessment or book."""
    book = opening_history.import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[
            seed(symbol="A", qty=1, basis_per_share=0, purchase_id="a", purchase_order=1),
            seed(symbol="XYZ", qty=1, basis_per_share=1e308, purchase_id="x", purchase_order=2),
            seed(symbol="B", qty=1, basis_per_share=0, purchase_id="b", purchase_order=3),
        ],
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=True,
    )
    book.sell("A", 1, 1e308, pd.Timestamp("2024-12-01"))
    book.buy("Q", 1, 1e308, pd.Timestamp("2024-12-02"))
    book.sell("XYZ", 1, 0, pd.Timestamp("2024-12-03"))
    book.sell("B", 1, 1e308, pd.Timestamp("2024-12-04"))
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    before = deepcopy(
        (
            book._book._assessments,
            book._book._original_assessments,
            book._book._lots,
            book.cash,
            book.events,
            book._book._boundary,
        )
    )
    with pytest.raises(ValueError, match="inf"):
        book.buy("XYZ", 1, 0, pd.Timestamp("2025-01-02"))
    assert (
        book._book._assessments,
        book._book._original_assessments,
        book._book._lots,
        book.cash,
        book.events,
        book._book._boundary,
    ) == before
    assert book.verify_chain()
    book.interest(1, pd.Timestamp("2025-01-01"))
