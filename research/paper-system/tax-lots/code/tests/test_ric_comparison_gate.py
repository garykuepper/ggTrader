"""Check the precommitted fail-closed comparison gate."""

import pandas as pd
import pytest
from tests.tax_lot_test_support import make_book
from year_close_funding import FundingSale

pytestmark = pytest.mark.study


def facts() -> dict:
    """Return the precommitted synthetic entitlement."""
    return dict(
        symbol="X",
        issuer="RIC",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=2,
        cents_per_share=500,
        character="unclassified",
        source="synthetic",
    )


def test_gate_preserves_observation_dates_and_blocks_funding() -> None:
    book = make_book()
    before = (book.events, book.cash)
    book.register_ric_dividend(**facts())
    for as_of in ("2024-12-31", "2025-01-14"):
        status = book.ric_dividend_status(
            as_of=as_of, actual_payment="2025-01-10", payment_observed="2025-01-15"
        )
        assert status["recognized_date"] is None and status["cash_cents"] == 0
    assert book.ric_dividend_status(
        as_of="2025-01-15", actual_payment="2025-01-10", payment_observed="2025-01-15"
    ) == {
        "entitlement_cents": 1000,
        "recognized_date": "2024-12-31",
        "recognition_known_date": "2025-01-15",
        "cash_cents": 1000,
        "cash_date": "2025-01-10",
    }
    with pytest.raises(ValueError, match="RIC"):
        book.close_and_fund(2024, 0, [FundingSale("X", 1, 100, 0, "2025-01-02")], "2025-01-02", 1)
    with pytest.raises(ValueError, match="RIC"):
        book.sell("X", 1, 100, pd.Timestamp("2024-12-03"))
    assert (book.events, book.cash) == before


def test_unknown_and_unsupported_payment_stay_blocked() -> None:
    book = make_book()
    book.register_ric_dividend(**facts())
    before = (book.events, book.cash)
    assert (
        book.ric_dividend_status(
            as_of="2025-02-02", actual_payment="2025-02-01", payment_observed="2025-02-03"
        )["recognized_date"]
        is None
    )
    with pytest.raises(ValueError, match="January rule"):
        book.ric_dividend_status(
            as_of="2025-02-03", actual_payment="2025-02-01", payment_observed="2025-02-03"
        )
    with pytest.raises(ValueError, match="RIC"):
        book.close_and_fund(2024, 0, [], "2025-02-04", 0)
    assert (book.events, book.cash) == before


@pytest.mark.parametrize(
    "change",
    [
        {"character": "qualified"},
        {"character": "unqualified"},
        {"shares": 1},
        {"issuer": "corporation"},
        {"record": "2025-01-01"},
    ],
)
def test_invalid_registration_does_not_block_or_mutate(change: dict) -> None:
    book = make_book()
    before = (book.events, book.cash)
    with pytest.raises(ValueError):
        book.register_ric_dividend(**(facts() | change))
    assert (book.events, book.cash) == before
    book.interest(1, pd.Timestamp("2024-12-03"))


def test_duplicate_and_same_day_registration_fail_closed() -> None:
    book = make_book()
    book.interest(1, pd.Timestamp("2024-12-02"))
    with pytest.raises(ValueError):
        book.register_ric_dividend(**facts())
    other = make_book()
    other.register_ric_dividend(**facts())
    with pytest.raises(ValueError):
        other.register_ric_dividend(**facts())
