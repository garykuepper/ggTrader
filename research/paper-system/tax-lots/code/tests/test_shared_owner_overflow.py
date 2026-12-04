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
