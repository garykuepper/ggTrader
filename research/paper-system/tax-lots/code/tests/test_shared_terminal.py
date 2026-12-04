"""Verify atomic terminal wealth on the shared synthetic accounting path."""

import pytest

from ggTrader.lab.research_accounting import ResearchAccounting

pytestmark = pytest.mark.study


def test_mixed_term_terminal_liquidation_is_atomic() -> None:
    """Terminal liquidation sells the original lots and pays both tax rates."""
    owner = ResearchAccounting.from_lots(
        cash=0,
        source_pin="s1",
        start="2025-01-01",
        lots=[
            {"id": "long", "symbol": "X", "qty": 1, "basis": 100, "date": "2023-01-01"},
            {"id": "short", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"},
        ],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    assert owner.terminal_liquidate({"X": 150}, "2025-10-01", "s1") == pytest.approx(280.5)
    sales = [event for event in owner.audit_events() if event.kind == "sell"]
    assert {(sale.payload["lot_id"], sale.payload["term"]) for sale in sales} == {
        ("long", "LT"),
        ("short", "ST"),
    }
    assert next(
        event.payload["amount"] for event in owner.audit_events() if event.kind == "tax_payment"
    ) == pytest.approx(19.5)


def test_terminal_insolvency_leaves_lot_and_chronology_intact() -> None:
    """A failed terminal sale and payment preserve the account for retry."""
    owner = ResearchAccounting(cash=0, source_pin="s1")
    owner.interest(100, "2024-06-01", "s1")
    owner.fill("buy", "Z", 1, 100, "2024-07-01", "s1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="cash"):
        owner.terminal_liquidate({"Z": 0}, "2024-12-03", "s1")
    assert owner.snapshot() == before
    assert owner.terminal_liquidate({"Z": 100}, "2024-12-02", "s1") == pytest.approx(76)


def test_terminal_rejects_prior_unresolved_wash_window() -> None:
    """A prior loss cannot be treated as final before day 31."""
    owner = ResearchAccounting(cash=200, source_pin="s1")
    owner.fill("buy", "X", 1, 100, "2024-01-02", "s1")
    owner.fill("buy", "Y", 1, 100, "2024-01-02", "s1")
    owner.fill("sell", "X", 1, 50, "2024-12-01", "s1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="wash"):
        owner.terminal_liquidate({"Y": 200}, "2024-12-20", "s1")
    assert owner.snapshot() == before
