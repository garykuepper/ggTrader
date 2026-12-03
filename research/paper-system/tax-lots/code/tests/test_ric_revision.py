"""Test precommitted synthetic recognition and assessment revisions."""

from typing import Any

import pytest
from ric_revision import RicRevision

pytestmark = pytest.mark.study


def make_book(**overrides: Any) -> RicRevision:
    """Build an isolated case with caller-asserted synthetic facts."""
    args = dict(
        issuer="RIC",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=2,
        cents_per_share=500,
        character="ordinary",
        source="synthetic:declaration-1",
        facts_available="2024-12-02",
        ordinary_income_cents=0,
        assessed_cents=0,
        paid_cents=0,
        cash_cents=0,
    )
    return RicRevision(**(args | overrides))


def test_delayed_evidence_revises_prior_year_and_funds_atomically() -> None:
    """Do not recognize or spend the receipt before its observation."""
    book = make_book()
    before = book.snapshot()
    with pytest.raises(ValueError):
        book.settle(
            actual_payment="2025-01-10",
            payment_observed="2025-01-15",
            payment_source="synthetic:payment-1",
            as_of="2025-01-14",
            payment_date="2025-01-15",
        )
    assert book.snapshot() == before
    book.settle(
        actual_payment="2025-01-10",
        payment_observed="2025-01-15",
        payment_source="synthetic:payment-1",
        as_of="2025-01-15",
        payment_date="2025-01-15",
    )
    state = book.snapshot()
    assert (state.cash_cents, state.assessed_cents, state.paid_cents) == (760, 240, 240)
    assert (state.cash_date, state.recognition_date, state.known_date) == (
        "2025-01-10",
        "2024-12-31",
        "2025-01-15",
    )
    with pytest.raises(ValueError):
        book.settle(
            actual_payment="2025-01-10",
            payment_observed="2025-01-15",
            payment_source="synthetic:payment-1",
            as_of="2025-01-15",
            payment_date="2025-01-15",
        )
    assert book.snapshot() == state


def test_paid_assessment_and_later_funding_sale() -> None:
    """A funding gain belongs to the following year and cash reconciles."""
    book = make_book(ordinary_income_cents=10000, assessed_cents=2400, paid_cents=2400)
    book.settle(
        actual_payment="2025-01-10",
        payment_observed="2025-01-15",
        payment_source="synthetic:payment-1",
        as_of="2025-01-17",
        payment_date="2025-01-17",
        sale_date="2025-01-16",
        sale_proceeds_cents=500,
        sale_gain_cents=200,
    )
    state = book.snapshot()
    assert (state.assessed_cents, state.paid_cents, state.cash_cents) == (2640, 2640, 1260)
    assert state.funding_gain_cents == 200


@pytest.mark.parametrize(
    "change",
    [
        {"character": "qualified"},
        {"source": "unknown"},
        {"facts_available": "2024-12-03"},
        {"paid_cents": 1},
        {"record": "2025-01-01"},
    ],
)
def test_reject_unsupported_opening(change: dict[str, Any]) -> None:
    """Do not accept unproven character, source, dates or refund state."""
    with pytest.raises(ValueError):
        make_book(**change)


@pytest.mark.parametrize(
    "change",
    [
        {
            "actual_payment": "2025-02-01",
            "payment_observed": "2025-02-01",
            "as_of": "2025-02-02",
            "payment_date": "2025-02-02",
        },
        {"payment_source": "unknown"},
        {"sale_date": "2025-01-15", "sale_proceeds_cents": 500, "sale_gain_cents": 200},
        {
            "sale_date": "2025-01-16",
            "sale_proceeds_cents": 500,
            "sale_gain_cents": 200,
            "payment_date": "2025-01-16",
            "as_of": "2025-01-16",
        },
    ],
)
def test_rejected_revision_is_atomic(change: dict[str, Any]) -> None:
    """An invalid receipt or ambiguous funding does not commit any state."""
    book = make_book()
    before = book.snapshot()
    args = dict(
        actual_payment="2025-01-10",
        payment_observed="2025-01-15",
        payment_source="synthetic:payment-1",
        as_of="2025-01-17",
        payment_date="2025-01-17",
    )
    with pytest.raises(ValueError):
        book.settle(**(args | change))
    assert book.snapshot() == before


@pytest.mark.parametrize("amounts", [{}, {"sale_proceeds_cents": 500}, {"sale_gain_cents": 0}])
def test_sale_requires_explicit_proceeds_and_gain(amounts: dict[str, int]) -> None:
    book = make_book()
    before = book.snapshot()
    with pytest.raises(ValueError, match="explicit"):
        book.settle(
            actual_payment="2025-01-10",
            payment_observed="2025-01-15",
            payment_source="synthetic:payment-1",
            as_of="2025-01-17",
            payment_date="2025-01-17",
            sale_date="2025-01-16",
            **amounts,
        )
    assert book.snapshot() == before


def test_sale_accepts_explicit_zero_gain() -> None:
    book = make_book()
    book.settle(
        actual_payment="2025-01-10",
        payment_observed="2025-01-15",
        payment_source="synthetic:payment-1",
        as_of="2025-01-17",
        payment_date="2025-01-17",
        sale_date="2025-01-16",
        sale_proceeds_cents=500,
        sale_gain_cents=0,
    )
    assert book.snapshot().cash_cents == 1260
