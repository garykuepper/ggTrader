"""Check that the audit refuses an unregistered synthetic date window."""

import pytest
from b5_c8_accounting import run_study

pytestmark = pytest.mark.study


def test_rejects_a_different_date_window() -> None:
    """A changed example window must not be mislabeled as the frozen audit."""
    with pytest.raises(ValueError, match="dates are fixed"):
        run_study("2023-01-01", "2026-01-01")
