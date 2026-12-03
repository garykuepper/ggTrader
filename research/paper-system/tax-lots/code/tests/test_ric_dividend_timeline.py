"""Check the separately precommitted synthetic year-end dividend examples."""

import pytest

pytestmark = pytest.mark.study


def test_synthetic_ric_timeline() -> None:
    """Cash arrives only on actual payment; recognition is then December 31."""
    from ric_dividend_timeline import timeline

    facts = dict(
        issuer="RIC",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=10,
        cents_per_share=125,
        character="unclassified",
        source="synthetic-1",
    )
    assert timeline(**facts, as_of="2024-12-31", actual_payment=None, payment_observed=None) == {
        "entitlement_cents": 1250,
        "recognized_date": None,
        "recognition_known_date": None,
        "cash_cents": 0,
        "cash_date": None,
    }
    pending = timeline(**facts, as_of="2025-01-31", actual_payment=None, payment_observed=None)
    assert pending["recognized_date"] is None
    assert pending["cash_cents"] == 0
    assert timeline(
        **facts, as_of="2025-01-10", actual_payment="2025-01-10", payment_observed="2025-01-10"
    ) == {
        "entitlement_cents": 1250,
        "recognized_date": "2024-12-31",
        "recognition_known_date": "2025-01-10",
        "cash_cents": 1250,
        "cash_date": "2025-01-10",
    }
    assert (
        timeline(
            **facts, as_of="2024-12-31", actual_payment="2025-01-10", payment_observed="2025-01-10"
        )["recognized_date"]
        is None
    )


def test_reit_and_invalid_facts() -> None:
    """Require qualifying issuer and dates; never accept asserted qualification."""
    from ric_dividend_timeline import timeline

    facts = dict(
        issuer="REIT",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=2,
        cents_per_share=50,
        character="unclassified",
        source="synthetic-2",
        as_of="2025-01-31",
        actual_payment="2025-01-31",
        payment_observed="2025-01-31",
    )
    result = timeline(**facts)
    assert result == {
        "entitlement_cents": 100,
        "recognized_date": "2024-12-31",
        "recognition_known_date": "2025-01-31",
        "cash_cents": 100,
        "cash_date": "2025-01-31",
    }
    for change in (
        {"issuer": "corporation"},
        {"record": "2025-01-01"},
        {"actual_payment": "2025-02-01", "payment_observed": "2025-02-01", "as_of": "2025-02-01"},
        {"character": "qualified"},
        {"source": "unknown"},
        {"declaration": "2024-02-30"},
    ):
        with pytest.raises(ValueError):
            timeline(**(facts | change))


def test_future_payment_outcomes_do_not_change_earlier_snapshot() -> None:
    """An unseen February payment cannot change a December snapshot."""
    from ric_dividend_timeline import timeline

    facts = dict(
        issuer="RIC",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=10,
        cents_per_share=125,
        character="unclassified",
        source="synthetic-1",
    )
    pending = timeline(**facts, as_of="2024-12-31", actual_payment=None, payment_observed=None)
    assert (
        timeline(
            **facts, as_of="2024-12-31", actual_payment="2025-01-10", payment_observed="2025-01-10"
        )
        == pending
    )
    assert (
        timeline(
            **facts, as_of="2024-12-31", actual_payment="2025-02-01", payment_observed="2025-02-01"
        )
        == pending
    )
    with pytest.raises(ValueError, match="January rule"):
        timeline(
            **facts, as_of="2025-02-01", actual_payment="2025-02-01", payment_observed="2025-02-01"
        )


def test_delayed_payment_evidence_controls_historical_snapshots() -> None:
    """A later report cannot make cash or recognition known earlier."""
    from ric_dividend_timeline import timeline

    facts = dict(
        issuer="RIC",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=10,
        cents_per_share=125,
        character="unclassified",
        source="synthetic-1",
    )
    pending = {
        "entitlement_cents": 1250,
        "recognized_date": None,
        "recognition_known_date": None,
        "cash_cents": 0,
        "cash_date": None,
    }
    assert (
        timeline(
            **facts, actual_payment="2025-01-10", payment_observed="2025-01-15", as_of="2025-01-14"
        )
        == pending
    )
    assert (
        timeline(**facts, actual_payment="2025-01-10", payment_observed=None, as_of="2025-01-31")
        == pending
    )
    assert (
        timeline(**facts, actual_payment=None, payment_observed=None, as_of="2025-01-31") == pending
    )
    assert timeline(
        **facts, actual_payment="2025-01-10", payment_observed="2025-01-15", as_of="2025-01-15"
    ) == {
        "entitlement_cents": 1250,
        "recognized_date": "2024-12-31",
        "recognition_known_date": "2025-01-15",
        "cash_cents": 1250,
        "cash_date": "2025-01-10",
    }


def test_payment_evidence_chronology_and_unsupported_outcomes() -> None:
    """Reject impossible evidence and reveal February failure only when observed."""
    from ric_dividend_timeline import timeline

    facts = dict(
        issuer="REIT",
        declaration="2024-11-15",
        ex_date="2024-12-02",
        record="2024-12-03",
        scheduled="2025-01-10",
        shares=2,
        cents_per_share=50,
        character="unclassified",
        source="synthetic-2",
    )
    with pytest.raises(ValueError):
        timeline(
            **facts, actual_payment="2025-01-10", payment_observed="2025-01-09", as_of="2025-01-31"
        )
    with pytest.raises(ValueError):
        timeline(**facts, actual_payment=None, payment_observed="2025-01-10", as_of="2025-01-31")
    pending = timeline(**facts, actual_payment=None, payment_observed=None, as_of="2025-02-02")
    assert (
        timeline(
            **facts, actual_payment="2025-02-01", payment_observed="2025-02-03", as_of="2025-02-02"
        )
        == pending
    )
    with pytest.raises(ValueError, match="January rule"):
        timeline(
            **facts, actual_payment="2025-02-01", payment_observed="2025-02-03", as_of="2025-02-03"
        )
    with pytest.raises(ValueError, match="January rule"):
        timeline(
            **facts, actual_payment="2024-12-03", payment_observed="2024-12-04", as_of="2024-12-04"
        )
