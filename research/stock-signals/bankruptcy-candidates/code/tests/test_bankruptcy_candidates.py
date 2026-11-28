"""Tests for conservative bankruptcy name and filing-year candidate matching."""

import pytest
from bankruptcy_candidates import match_candidates

pytestmark = pytest.mark.study


def test_match_requires_both_normalized_name_and_year() -> None:
    """Do not infer identity or a loss from a name match."""
    cases = [{"NameCorp": "Alpha, Inc.", "YearFiled": "2004", "PrimaryKey": "1"}]
    stocks = [
        {"company_name": "ALPHA INC", "last_date": "2004-09-01", "permno": 10},
        {"company_name": "ALPHA INC", "last_date": "2003-09-01", "permno": 11},
    ]
    result = match_candidates(cases, stocks)
    assert len(result) == 1
    assert result[0]["permno"] == 10
    assert result[0]["filing_year"] == 2004
