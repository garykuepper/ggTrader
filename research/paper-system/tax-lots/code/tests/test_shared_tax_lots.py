"""Verify the shared tax-lot primitive against its preserved source."""

import hashlib
import importlib
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import tax_lots

pytestmark = pytest.mark.study


@pytest.mark.parametrize(("date", "basis"), [("2025-03-03", 900.0), ("2025-03-04", 700.0)])
def test_shared_wash_boundary_preserves_pinned_core(date: str, basis: float) -> None:
    """The original core and shared copy use identical day-30/31 lot accounting."""
    name = "ggTrader.lab.research_tax_lots_v1"
    assert importlib.util.find_spec(name) is not None, "Shared tax-lot primitive is missing"
    shared = importlib.import_module(name)
    old_bytes = Path(tax_lots.__file__).read_bytes()
    shared_bytes = Path(shared.__file__).read_bytes()
    assert hashlib.sha256(old_bytes).hexdigest() == (
        "e881458bf2dfee671dff202127c54fa2867ff5ce4d43a337d881f8fce52826d3"
    )
    assert hashlib.sha256(shared_bytes).hexdigest() == (
        "1b9935cba32413b46452982d8a938fd35edb30f9d558580d0e3ce5bcf029b432"
    )
    book = shared.TaxLotBook(shared.TaxParams(), cash=2000.0)
    book.buy("XYZ", 10.0, 100.0, pd.Timestamp("2025-01-01"))
    book.sell("XYZ", 10.0, 80.0, pd.Timestamp("2025-02-01"))
    book.buy("XYZ", 10.0, 70.0, pd.Timestamp(date))
    sale = book.sell("XYZ", 10.0, 100.0, pd.Timestamp("2025-06-01"))
    assert sale[0].basis == pytest.approx(basis)
    assert book.year_end(2025, pd.Timestamp("2025-12-31")) == pytest.approx(24.0)
