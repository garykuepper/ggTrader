"""Check precommitted synthetic dividend entitlement examples."""

import pandas as pd
import pytest
from opening_history import import_opening_history
from tax_lots import TaxParams

pytestmark = pytest.mark.study


def lot(symbol: str, qty: float, basis: float, purchased: str, order: int) -> dict:
    """Describe a synthetic opening purchase."""
    return {
        "symbol": symbol,
        "qty": qty,
        "basis_per_share": basis,
        "acquired": purchased,
        "purchased": purchased,
        "replacement_used": False,
        "purchase_id": symbol,
        "purchase_order": order,
    }


def opening(lots: list[dict]) -> object:
    """Import a synthetic history with no omitted activity."""
    return import_opening_history(
        TaxParams(),
        cash=0,
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=lots,
        history=[],
        no_pending_prior_washes=True,
        complete_history=True,
        no_unrepresented_cash_movements=True,
        no_pre_window_unpaid_receivables=True,
        zero_prior_tax_history=True,
    )


def entitlement(book: object, qty: float = 1) -> None:
    book.entitle_dividend(
        "d1", "X", qty, 1, "2024-12-02", "2025-02-02", True, "synthetic-action", "2024-12-01"
    )


def test_ex_date_value_and_sale_before_payment() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    assert book.value_with_receivables({"X": 99}, "2024-12-02", "raw") == 100
    book.sell("X", 1, 99, pd.Timestamp("2024-12-03"))
    assert book.value_with_receivables({}, "2024-12-03", "raw") == 100
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.pay_dividend("d1", "2025-02-02")
    assert book.cash == 100
    assert book._book._taxes()[2025].dividend_tax == pytest.approx(0.15)
    before = book.events
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2025-02-02")
    assert book.events == before and book.cash == 100


def test_partial_sale_and_terminal_unpaid() -> None:
    book = opening([lot("X", 2, 100, "2023-01-01", 1)])
    entitlement(book, 2)
    book.sell("X", 1, 99, pd.Timestamp("2024-12-03"))
    assert book.value_with_receivables({"X": 99}, "2024-12-03", "raw") == 200
    before = book.events
    with pytest.raises(ValueError):
        book.terminal_liquidate({"X": 99}, pd.Timestamp("2024-12-04"))
    assert book.events == before and book.cash == 99
    book.sell("X", 1, 99, pd.Timestamp("2024-12-04"))
    assert book.value_with_receivables({}, "2024-12-04", "raw") == 200


@pytest.mark.parametrize(
    "qualified,source,known",
    [(None, "evidence", "2024-12-01"), (True, "", "2024-12-01"), (True, "evidence", "2024-12-03")],
)
def test_missing_or_late_evidence_fails_atomically(
    qualified: object, source: str, known: str
) -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError):
        book.entitle_dividend("d1", "X", 1, 1, "2024-12-02", "2025-02-02", qualified, source, known)
    assert book.events == before and book.cash == 0


def test_reject_adjusted_prices_and_out_of_order() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.value_with_receivables({"X": 99}, "2024-12-02", "adjusted")
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2024-12-01")
    assert book.events == before and book.cash == 0


def test_bad_shares_and_overdue_actions_fail_without_mutation() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError):
        entitlement(book, 2)
    assert book.events == before
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.sell("X", 1, 99, pd.Timestamp("2025-02-03"))
    with pytest.raises(ValueError):
        book.pay_dividend("d1", "2025-02-03")
    assert book.events == before and book.cash == 0


def test_legacy_dividend_cannot_bypass_receivable() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError):
        book.dividend("X", 1, pd.Timestamp("2024-12-03"), True)
    assert book.events == before and book.cash == 0


def test_due_year_end_must_be_paid_before_public_assessment() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.entitle_dividend("d1", "X", 1, 1, "2024-12-02", "2024-12-31", True, "s", "2024-12-01")
    before = book.events
    with pytest.raises(ValueError, match="receivable"):
        book.year_end(2024, pd.Timestamp("2024-12-31"))
    assert book.events == before and book.cash == 0
    book.pay_dividend("d1", "2024-12-31")
    assert book.year_end(2024, pd.Timestamp("2024-12-31")) == pytest.approx(0.15)
    assert book.unpaid_tax == pytest.approx(0.15)


def test_duplicate_economic_distribution_rejected() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError, match="duplicate"):
        book.entitle_dividend(
            "other", "X", 1, 1, "2024-12-02", "2025-02-02", True, "other source", "2024-12-01"
        )
    assert book.events == before


@pytest.mark.parametrize("split_first", [True, False])
def test_same_day_split_and_entitlement_rejected(split_first: bool) -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    if split_first:
        book.split("X", 2, pd.Timestamp("2024-12-02"))
        before = book.events
        with pytest.raises(ValueError):
            entitlement(book, 2)
    else:
        entitlement(book)
        before = book.events
        with pytest.raises(ValueError):
            book.split("X", 2, pd.Timestamp("2024-12-02"))
    assert book.events == before


def test_nonfinite_annual_income_rejected_atomically() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.interest(1e308, pd.Timestamp("2024-12-01"))
    before = book.events
    with pytest.raises(ValueError, match="nonfinite"):
        book.interest(1e308, pd.Timestamp("2024-12-02"))
    assert book.events == before and book.cash == 1e308


def test_opening_requires_no_pre_window_unpaid_receivables_attestation() -> None:
    with pytest.raises(ValueError, match="receivables"):
        import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-10-01",
            window_start="2024-11-01",
            lots=[],
            history=[],
            no_pending_prior_washes=True,
            complete_history=True,
            no_unrepresented_cash_movements=True,
            zero_prior_tax_history=True,
        )


def test_annual_aggregate_overflow_with_finite_cash_is_atomic() -> None:
    book = opening([])
    book.interest(1e308, pd.Timestamp("2024-12-01"))
    book.buy("X", 1, 1e308, pd.Timestamp("2024-12-02"))
    before = book.events
    with pytest.raises(ValueError, match="nonfinite"):
        book.interest(1e308, pd.Timestamp("2024-12-03"))
    assert book.events == before and book.cash == 0


def test_payment_requires_exact_payable_date_and_preserves_entitlement() -> None:
    book = opening([lot("X", 2, 100, "2023-01-01", 1)])
    entitlement(book, 2)
    before = book.events
    with pytest.raises(ValueError, match="payment"):
        book.pay_dividend("d1", "2024-12-30")
    assert book.events == before and book.cash == 0
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.pay_dividend("d1", "2025-02-02")
    assert book.cash == 2
    assert book.year_end(2025, pd.Timestamp("2025-12-31")) == pytest.approx(0.30)
    assert book.unpaid_tax == pytest.approx(0.30)


def test_early_assessment_cannot_strand_same_year_receivable() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.entitle_dividend("d1", "X", 1, 1, "2024-12-02", "2024-12-31", True, "s", "2024-12-01")
    before = book.events
    with pytest.raises(ValueError, match="receivable"):
        book.year_end(2024, pd.Timestamp("2024-12-15"))
    assert book.events == before
    book.pay_dividend("d1", "2024-12-31")
    assert book.year_end(2024, pd.Timestamp("2024-12-31")) == pytest.approx(0.15)


def test_rename_with_pending_receivable_fails_closed() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    before = book.events
    with pytest.raises(ValueError, match="receivable"):
        book.rename("X", "Y", pd.Timestamp("2024-12-03"))
    assert book.events == before


def test_opening_replay_rejects_nonfinite_annual_loss() -> None:
    lots = [lot("X", 1, 1e308, "2023-01-01", 1), lot("Y", 1, 1e308, "2023-01-01", 2)]
    history = [
        {"kind": "sell", "symbol": "X", "qty": 1, "price": 0, "date": "2024-10-02"},
        {"kind": "sell", "symbol": "Y", "qty": 1, "price": 0, "date": "2024-10-03"},
    ]
    with pytest.raises(ValueError, match="nonfinite"):
        import_opening_history(
            TaxParams(),
            cash=0,
            history_start="2024-10-01",
            window_start="2024-11-01",
            lots=lots,
            history=history,
            no_pending_prior_washes=True,
            complete_history=True,
            no_unrepresented_cash_movements=True,
            no_pre_window_unpaid_receivables=True,
            zero_prior_tax_history=True,
        )


def funded_receivable(payable: str = "2025-02-02", source: str = "synthetic-action") -> object:
    """Build the precommitted assessed synthetic book."""
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("Z", 1, 100, pd.Timestamp("2024-12-01"))
    book.entitle_dividend("d1", "X", 1, 1, "2024-12-02", payable, True, source, "2024-12-01")
    assert book.year_end(2024, pd.Timestamp("2024-12-31")) == pytest.approx(24)
    return book


def test_assessed_year_receivable_funds_sale_and_payment_in_order() -> None:
    from year_close_funding import FundingSale

    book = funded_receivable()
    assessment = [event for event in book.events if event.kind == "tax_assessment"][0]
    book.close_and_fund(2024, 24, [FundingSale("X", 1, 100, 0, "2025-02-03")], "2025-02-04", 1)
    assert book.cash == pytest.approx(77)
    assert book.unpaid_tax == pytest.approx(0)
    assert book._book._taxes()[2025].dividend_tax == pytest.approx(0.15)
    sale = next(event for event in book.events if event.kind == "sell")
    original = next(
        event
        for event in book.events
        if event.kind == "opening_lot" and event.payload["purchase_id"] == "X"
    )
    assert sale.payload["gain"] == 0 and sale.payload["lot_id"] == original.payload["lot_id"]
    assert [event for event in book.events if event.kind == "tax_assessment"] == [assessment]
    kinds = [event.kind for event in book.events]
    assert (
        kinds.index("tax_assessment")
        < kinds.index("dividend_payment")
        < kinds.index("funding_sale")
    )
    assert kinds.index("funding_sale") < kinds.index("tax_payment")
    assert book.verify_chain()


def test_insufficient_funding_rolls_back_receivable_payment() -> None:
    from tax_lots import InsufficientCash

    book = funded_receivable()
    before = book.events
    with pytest.raises(InsufficientCash):
        book.close_and_fund(2024, 24, [], "2025-02-04", 0)
    assert book.events == before and book.cash == 0
    assert set(book._receivables()) == {"d1"}
    assert book.verify_chain()


def test_later_receivable_remains_unpaid_after_funding() -> None:
    from year_close_funding import FundingSale

    book = funded_receivable("2025-02-05")
    book.close_and_fund(2024, 24, [FundingSale("X", 1, 100, 0, "2025-02-03")], "2025-02-04", 1)
    assert book.cash == 76 and set(book._receivables()) == {"d1"}
    book.pay_dividend("d1", "2025-02-05")
    assert book.cash == 77


@pytest.mark.parametrize("payable", ["2025-02-03", "2025-02-04"])
def test_same_day_receivable_order_fails_atomically(payable: str) -> None:
    from year_close_funding import FundingSale

    book = funded_receivable(payable)
    before = book.events
    with pytest.raises(ValueError, match="ambiguous"):
        book.close_and_fund(2024, 24, [FundingSale("X", 1, 100, 0, "2025-02-03")], "2025-02-04", 1)
    assert book.events == before and book.cash == 0


def test_unknown_receivable_source_fails_atomically() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError):
        book.entitle_dividend(
            "d1", "X", 1, 1, "2024-12-02", "2025-02-02", True, "unknown", "2024-12-01"
        )
    assert book.events == before


def test_paid_receivable_cannot_be_duplicated_after_rename() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    entitlement(book)
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.pay_dividend("d1", "2025-02-02")
    book.rename("X", "Y", pd.Timestamp("2025-02-02"))
    before = book.events
    with pytest.raises(ValueError, match="conflict"):
        book.dividend("Y", 1, pd.Timestamp("2025-02-02"), True)
    assert book.events == before


def test_replay_rejects_nonfinite_total_assessed_tax() -> None:
    lots = [lot("X", 1, 0, "2023-01-01", 1), lot("Y", 1, 0, "2023-01-01", 2)]
    history = [
        {"kind": "sell", "symbol": "X", "qty": 1, "price": 1e308, "date": "2023-10-02"},
        {"kind": "buy", "symbol": "Z", "qty": 1, "price": 1e308, "date": "2023-10-03"},
        {"kind": "sell", "symbol": "Y", "qty": 1, "price": 1e308, "date": "2024-10-02"},
    ]
    with pytest.raises(ValueError, match="nonfinite"):
        import_opening_history(
            TaxParams(st_rate=1, lt_rate=1),
            cash=0,
            history_start="2023-10-01",
            window_start="2025-02-01",
            lots=lots,
            history=history,
            no_pending_prior_washes=True,
            complete_history=True,
            no_unrepresented_cash_movements=True,
            no_pre_window_unpaid_receivables=True,
            zero_prior_tax_history=True,
        )


def test_funding_rolls_back_new_assessment_receipt_and_sale() -> None:
    from tax_lots import InsufficientCash
    from year_close_funding import FundingSale

    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.interest(100, pd.Timestamp("2024-12-01"))
    book.buy("Z", 1, 100, pd.Timestamp("2024-12-01"))
    entitlement(book)
    before = book.events
    with pytest.raises(InsufficientCash):
        book.close_and_fund(2024, 200, [FundingSale("X", 1, 100, 0, "2025-02-03")], "2025-02-04", 1)
    assert book.events == before and book.cash == 0
    assert set(book._receivables()) == {"d1"}
    assert book.verify_chain()


@pytest.mark.parametrize("qualified", [False, True])
def test_cross_year_january_entitlement_fails_without_tax_year_facts(qualified: bool) -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError, match="January"):
        book.entitle_dividend(
            "d1", "X", 1, 1, "2024-12-02", "2025-01-02", qualified, "s", "2024-12-01"
        )
    assert book.events == before and book.cash == 0


def test_same_year_february_payment_remains_supported() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.entitle_dividend("d1", "X", 1, 1, "2025-02-02", "2025-02-03", False, "s", "2025-02-01")
    book.pay_dividend("d1", "2025-02-03")
    assert book.cash == 1


def test_january_entitlement_and_legacy_credit_fail_closed() -> None:
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError, match="January"):
        book.entitle_dividend("d1", "X", 1, 1, "2025-01-02", "2025-01-03", False, "s", "2025-01-01")
    with pytest.raises(ValueError, match="January"):
        book.dividend("X", 1, pd.Timestamp("2025-01-03"), False)
    assert book.events == before and book.cash == 0


def test_funding_january_legacy_dividend_fails_atomically() -> None:
    from year_close_funding import FundingDividend

    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = book.events
    with pytest.raises(ValueError, match="January"):
        book.close_and_fund(
            2024,
            0,
            [],
            "2025-01-10",
            0,
            dividends=[FundingDividend("X", 1, False, "2025-01-02", entitled_shares=1)],
        )
    assert book.events == before and book.cash == 0


def test_receivable_actions_require_prior_year_assessment() -> None:
    """A missing year-end close cannot be hidden by a later entitlement or payment."""
    book = opening([lot("X", 1, 100, "2023-01-01", 1)])
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="assessment"):
        book.entitle_dividend(
            "d2", "X", 1, 1, "2025-02-01", "2025-02-10", True, "synthetic", "2025-01-31"
        )
    assert (book.events, book.cash) == before
    entitlement(book)
    before = (book.events, book.cash)
    with pytest.raises(ValueError, match="assessment"):
        book.pay_dividend("d1", "2025-02-02")
    assert (book.events, book.cash) == before
    book.year_end(2024, pd.Timestamp("2024-12-31"))
    book.pay_dividend("d1", "2025-02-02")
    assert book.cash == 1
