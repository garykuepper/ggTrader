"""Test safe matches and Eastern clock handling for SEC filing timestamps."""

import pandas as pd
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from join_filings import public_time_for  # noqa: E402

pytestmark = pytest.mark.study


def test_match_uses_accession_not_ticker() -> None:
    """Use the filing ID across formats even when the symbol has changed."""
    trades = pd.DataFrame(
        {
            "accession_number": ["0000123456-25-000002", "0000123456-25-000002"],
            "ticker": ["ABC", "ABC"],
            "transaction_date": ["2025-02-01", "2025-02-02"],
        },
        index=[7, 7],
    )
    submissions = pd.DataFrame(
        {
            "adsh": ["12345625000001", "12345625000002", "0000123456-25-000002"],
            "ticker": ["ABC", "XYZ", "XYZ"],
            "accepted": ["2025-02-03 10:00:00", "2025-02-04 10:00:00", "2025-02-04 10:00:00"],
        }
    )

    result = public_time_for(trades, submissions)

    assert result.index.tolist() == [7, 7]
    assert result.match_method.tolist() == ["accession", "accession"]
    assert result.accepted_at_utc.tolist() == [pd.Timestamp("2025-02-04 15:00:00Z")] * 2


def test_unmatched_rows_stay_unmatched() -> None:
    """Retain eligible rows with no key or conflicting clocks, without ticker fallback."""
    trades = pd.DataFrame(
        {
            "accession_number": ["0000123456-25-000003", None, "0000123456-25-000004"],
            "ticker": ["ABC", "ABC", "ABC"],
            "transaction_date": ["2025-02-01"] * 3,
        }
    )
    submissions = pd.DataFrame(
        {
            "adsh": ["0000123456-25-000004", "12345625000004", None],
            "ticker": ["ABC", "ABC", "ABC"],
            "accepted": ["2025-02-03 10:00:00", "2025-02-03 10:00:01", "2025-02-03 10:00:00"],
        }
    )

    result = public_time_for(trades, submissions)
    no_key = public_time_for(trades.drop(columns="accession_number"), submissions)

    for outcome in (result, no_key):
        assert outcome.matched.dtype == bool
        assert outcome.matched.tolist() == [False, False, False]
        assert outcome.match_method.tolist() == ["unmatched"] * 3
        assert outcome.accepted_at_utc.isna().all()


def test_acceptance_time_converted_from_eastern_to_utc() -> None:
    """Apply the seasonal offset and leave an ambiguous clock without a match."""
    accessions = ["0000123456-25-000001", "0000123456-25-000002", "0000123456-25-000003"]
    trades = pd.DataFrame({"accession_number": accessions, "transaction_date": ["2025-01-01"] * 3})
    submissions = pd.DataFrame(
        {
            "adsh": accessions,
            "accepted": ["2025-01-15 17:00:36", "2025-07-15 17:00:36", "2025-11-02 01:30:00"],
        }
    )

    result = public_time_for(trades, submissions)

    assert result.accepted_at_utc.iloc[:2].tolist() == [
        pd.Timestamp("2025-01-15 22:00:36Z"),
        pd.Timestamp("2025-07-15 21:00:36Z"),
    ]
    assert pd.isna(result.accepted_at_utc.iloc[2])


def test_events_with_known_bad_dates_excluded() -> None:
    """Remove impossible and missing transaction or filing dates before matching."""
    accession = "0000123456-25-000001"
    trades = pd.DataFrame(
        {
            "accession_number": [accession] * 6,
            "transaction_date": [
                "0015-01-01",
                "2031-01-01",
                "2025-01-01",
                "2025-01-01",
                None,
                "2025-01-03",
            ],
            "filing_date": [
                "2025-01-02",
                "2025-01-02",
                "2025-01-02",
                "2031-02-01",
                "2025-01-02",
                "2025-01-02",
            ],
        }
    )
    submissions = pd.DataFrame({"adsh": [accession], "accepted": ["2025-01-02 16:00:00"]})

    result = public_time_for(trades, submissions)

    assert result.index.tolist() == [2]
    assert result.matched.tolist() == [True]
