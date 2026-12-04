"""Exercise the shared research owner against the precommitted wash example."""

import importlib
import importlib.util

import pytest

pytestmark = pytest.mark.study


@pytest.mark.parametrize(("date", "basis"), [("2025-03-03", 900.0), ("2025-03-04", 700.0)])
def test_owner_wash_boundary(date: str, basis: float) -> None:
    """Record loss, replacement and settlement through one owner."""
    name = "ggTrader.lab.research_accounting"
    assert importlib.util.find_spec(name) is not None, "Shared owner is missing"
    owner = importlib.import_module(name).ResearchAccounting(cash=2000.0, source_pin="fixture-v1")
    owner.fill("buy", "XYZ", 10, 100, "2025-01-01", "fixture-v1")
    owner.fill("sell", "XYZ", 10, 80, "2025-02-01", "fixture-v1")
    owner.fill("buy", "XYZ", 10, 70, date, "fixture-v1")
    sale = owner.fill("sell", "XYZ", 10, 100, "2025-06-01", "fixture-v1")
    assert sale[0].basis == pytest.approx(basis)
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result["tax"] == pytest.approx(24.0)
    assert result["cash"] == pytest.approx(2076.0)


def test_owner_pin_mismatch_and_insolvency_are_atomic() -> None:
    """Rejected input and an unfunded fill leave the journal and cash intact."""
    name = "ggTrader.lab.research_accounting"
    assert importlib.util.find_spec(name) is not None, "Shared owner is missing"
    owner = importlib.import_module(name).ResearchAccounting(cash=100.0, source_pin="fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="source"):
        owner.fill("buy", "X", 1, 10, "2025-01-01", "other")
    assert owner.snapshot() == before
    with pytest.raises(ValueError):
        owner.fill("buy", "X", 1, 101, "2025-01-02", "fixture-v1")
    assert owner.snapshot() == before


def test_owner_rejects_overflow_and_does_not_advance_chronology() -> None:
    """A finite fill whose proceeds overflow cannot corrupt the owned account."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=2e200, source_pin="fixture-v1")
    owner.fill("buy", "X", 2, 1, "2025-01-01", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError):
        owner.fill("sell", "X", 2, 1e308, "2025-01-03", "fixture-v1")
    assert owner.snapshot() == before
    owner.fill("sell", "X", 2, 1, "2025-01-02", "fixture-v1")


def test_close_stops_on_unresolved_december_loss() -> None:
    """An unexpired wash window cannot be finalized as a loss carry."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-01", "fixture-v1")
    owner.fill("sell", "X", 1, 50, "2025-12-02", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="wash window"):
        owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert owner.snapshot() == before


def test_boolean_trade_values_are_rejected() -> None:
    """Boolean values are not valid share counts, prices or starting cash."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    with pytest.raises(ValueError):
        module.ResearchAccounting(cash=True, source_pin="fixture-v1")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    with pytest.raises(ValueError):
        owner.fill("buy", "X", True, 10, "2025-01-01", "fixture-v1")
    with pytest.raises(ValueError):
        owner.fill("buy", "X", 1, True, "2025-01-01", "fixture-v1")
