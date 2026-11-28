"""Test that merger records preserve the identity and role of each security."""

import pytest
from alpaca_corporate_actions import summarize

pytestmark = pytest.mark.study


def test_merger_roles_duplicates_and_observation_time() -> None:
    """A buyer is not credited with the target's payout; duplicates remain visible."""
    merger = {
        "acquiree_symbol": "OLD",
        "acquirer_symbol": "BUY",
        "acquiree_cusip": "123",
        "acquirer_cusip": "456",
        "effective_date": "2024-01-01",
        "cash": 12.5,
    }
    result = summarize({"cash_mergers": [merger, merger]}, ["OLD", "BUY"], "2026-11-28T00:00:00Z")
    assert len(result["OLD"]) == len(result["BUY"]) == 2
    assert result["OLD"][0]["deal_role"] == "acquiree"
    assert result["OLD"][0]["payment_terms"]["cash"] == 12.5
    assert result["BUY"][0]["deal_role"] == "acquirer"
    assert result["BUY"][0]["payment_terms"] == {}
    assert result["OLD"][0]["security_identifier"] == "123"
    assert result["OLD"][0]["first_observed_at"] == "2026-11-28T00:00:00Z"
