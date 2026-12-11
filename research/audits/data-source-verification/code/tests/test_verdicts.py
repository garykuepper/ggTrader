"""Require an evidence-backed, unique verdict for every audited source."""

import pytest
from verdicts import check_plain_labels, validate_verdicts

pytestmark = pytest.mark.study


def test_verdict_coverage_includes_one_row_per_source() -> None:
    row = {
        "source_id": "a",
        "verdict": "usable now",
        "evidence": "phases/source.md#observations",
        "earliest_usable": "unverified; calendar-date comparison only",
    }
    assert validate_verdicts([row], {"a"}) == []
    assert validate_verdicts([row, row], {"a", "b"}) == [
        "duplicate source: a",
        "missing source: b",
    ]


def test_fix_requires_scope_and_estimate() -> None:
    row = {
        "source_id": "a",
        "verdict": "usable with a fix",
        "evidence": "phases/source.md",
        "earliest_usable": "unverified",
    }
    assert validate_verdicts([row], {"a"}) == ["a: provide one fix and an estimate"]
    row["fix"] = "Verify publication dates."
    row["fix_size"] = "1–2 days"
    assert validate_verdicts([row], {"a"}) == []


def test_dead_and_unknown_verdicts_need_checks() -> None:
    row = {"source_id": "a", "verdict": "dead", "earliest_usable": ""}
    assert validate_verdicts([row], {"a"}) == [
        "a: missing evidence",
        "a: missing earliest usable date or explanation",
    ]
    row["verdict"] = "probably good"
    assert "a: unknown verdict" in validate_verdicts([row], {"a"})


def test_plain_labels_flags_retired_verdict_terms() -> None:
    assert check_plain_labels("Go, NO-GO and no go.") == ["Go", "NO-GO", "no go"]
    assert check_plain_labels("outgoing, algorithm") == []
