"""Check shared accounting refuses nonfinite staged state."""

import pytest

from ggTrader.lab.research_accounting import ResearchAccounting

pytestmark = pytest.mark.study


def test_sale_cash_overflow_leaves_account_and_date_unchanged():
    """Finite sale inputs must not publish an infinite aggregate balance."""
    account = ResearchAccounting(1e308, "pin")
    account.fill("buy", "X", 1, 0, "2024-01-01", "pin")
    before = account.snapshot()
    with pytest.raises(ValueError, match="nonfinite"):
        account.fill("sell", "X", 1, 1e308, "2024-01-03", "pin")
    assert account.snapshot() == before
    account.fill("sell", "X", 1, 0, "2024-01-02", "pin")


def test_opening_and_fill_reject_nonfinite_total_shares():
    """Each symbol's combined quantity must remain finite."""
    lots = [
        {"id": "a", "symbol": "X", "qty": 1e308, "basis": 0, "date": "2023-01-01"},
        {"id": "b", "symbol": "X", "qty": 1e308, "basis": 0, "date": "2023-01-02"},
    ]
    with pytest.raises(ValueError, match="nonfinite"):
        ResearchAccounting.from_lots(0, "pin", "2024-01-01", lots, True, True, True)
    account = ResearchAccounting(0, "pin")
    account.fill("buy", "X", 1e308, 0, "2024-01-01", "pin")
    before = account.snapshot()
    with pytest.raises(ValueError, match="nonfinite"):
        account.fill("buy", "X", 1e308, 0, "2024-01-03", "pin")
    assert account.snapshot() == before
    account.fill("sell", "X", 1, 0, "2024-01-02", "pin")


def test_opening_event_pins_cash_and_attestations():
    """Opening evidence identifies the starting cash and asserted history."""
    first = ResearchAccounting.from_lots(1, "pin", "2024-01-01", [], True, True, True)
    second = ResearchAccounting.from_lots(2, "pin", "2024-01-01", [], True, True, True)
    assert first.snapshot()["events"] != second.snapshot()["events"]
    payload = first._book.events[-1].payload
    assert payload["cash"] == 1
    assert payload["complete_opening"] is True
    assert payload["no_prior_tax_or_pending_wash"] is True
    assert payload["no_prior_wash_adjustments"] is True
    assert payload["tax_params"]


def test_funding_rejects_quantity_above_owned_shares():
    """A snapped fill must not distort the stated gross proceeds and cost."""
    account = ResearchAccounting.from_lots(
        0,
        "pin",
        "2024-01-01",
        [{"id": "x", "symbol": "X", "qty": 1e12, "basis": 0, "date": "2023-01-01"}],
        True,
        True,
        True,
    )
    account.interest(100, "2024-06-01", "pin")
    before = account.snapshot()
    with pytest.raises(ValueError, match="quantity"):
        account.close_and_fund(
            2024,
            "2025-01-02",
            "pin",
            [
                {
                    "symbol": "X",
                    "qty": 1e12 + 0.5,
                    "price": 100,
                    "cost": 1e12,
                    "date": "2025-01-02",
                },
            ],
        )
    assert account.snapshot() == before


def test_funding_rejects_underfilled_multi_lot_sale():
    """An engine tolerance cannot silently drop the last fractional lot."""
    account = ResearchAccounting.from_lots(
        0,
        "pin",
        "2024-01-01",
        [
            {"id": "a", "symbol": "X", "qty": 1e12, "basis": 2, "date": "2023-01-01"},
            {"id": "b", "symbol": "X", "qty": 0.5, "basis": 0, "date": "2023-01-02"},
        ],
        True,
        True,
        True,
    )
    account.interest(100, "2024-06-01", "pin")
    before = account.snapshot()
    with pytest.raises(ValueError, match="underfill"):
        account.close_and_fund(
            2024,
            "2025-01-02",
            "pin",
            [
                {"symbol": "X", "qty": 1e12 + 0.5, "price": 100, "cost": 0, "date": "2025-01-02"},
            ],
        )
    assert account.snapshot() == before


def test_cumulative_tax_overflow_rolls_back_close():
    """Finite annual payments must not overflow the total paid or assessments."""
    account = ResearchAccounting(0, "pin")
    account.interest(1e308, "2024-01-03", "pin")
    account._book._assessments[2023] = 1.7e308
    account._book._paid = 1.7e308
    before = account.snapshot()
    with pytest.raises(ValueError, match="nonfinite"):
        account.close_and_fund(2024, "2025-01-02", "pin", [])
    assert account.snapshot() == before


def test_january_issuer_must_exclude_reits_and_rics():
    """A non-RIC alone could still be a REIT with prior-year recognition."""
    account = ResearchAccounting(100, "pin")
    account.fill("buy", "X", 1, 100, "2024-01-01", "pin")
    before = account.snapshot()
    with pytest.raises(ValueError):
        account.entitle("d1", "X", 10, "2024-12-02", "2025-01-02", "pin", issuer="non_ric")
    assert account.snapshot() == before
    account.entitle("d1", "X", 10, "2024-12-02", "2025-01-02", "pin", issuer="non_ric_non_reit")


def test_history_requires_and_records_absence_of_omitted_activity():
    """Fill-only replay needs explicit cash and earlier tax history assertions."""
    attestations = {
        "complete_history": True,
        "no_prior_tax_or_pending_wash": True,
        "no_prior_wash_adjustments": True,
    }
    with pytest.raises(ValueError, match="attestation"):
        ResearchAccounting.from_history(0, "pin", "2024-10-01", "2024-11-01", [], [], attestations)
    attestations.update(
        no_unrepresented_cash_movements=True, no_earlier_same_year_taxable_activity=True
    )
    account = ResearchAccounting.from_history(
        0, "pin", "2024-10-01", "2024-11-01", [], [], attestations
    )
    payload = account.audit_events()[-1].payload
    assert payload["no_unrepresented_cash_movements"] is True
    assert payload["no_earlier_same_year_taxable_activity"] is True
