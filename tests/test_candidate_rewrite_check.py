"""Check preservation of candidate backlog facts."""

from scripts.check_candidate_rewrite import check

ORIGINAL = """# Batch one
- Status: pending
# A. Queue
## A1. Same title
Status: Not ready. Evidence status: 3 results.
Mechanism. It does not beat SPY by 5%.
See [report](report.md) with 7 results.

| Name | Value |
| Alpha | -4% |
| Beta | 9% |
## A2. Same title
Status: Ready with 12 observations.
# Parked
Notes 33.
# Batch two
# A. Queue
## A3. Third
Status: Ready with 21 observations.
"""


def test_flags_changed_heading() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("## A1. Same title", "## A1. Changed"))


def test_flags_missing_number_in_details() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("3 results", "results"))


def test_ignores_numbers_repeated_on_card() -> None:
    new = ORIGINAL.replace("## A1. Same title\n", "## A1. Same title\n3 and 5%\nDetails\n")
    assert not check(ORIGINAL, new)


def test_flags_number_not_in_original() -> None:
    new = ORIGINAL.replace("## A1. Same title\n", "## A1. Same title\n99\nDetails\n")
    assert check(ORIGINAL, new)


def test_flags_edited_status_line() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("Not ready", "Ready"))


def test_flags_number_moved_between_same_title_entries() -> None:
    new = ORIGINAL.replace("3 results", "12 results").replace("12 observations", "3 observations")
    assert check(ORIGINAL, new)


def test_flags_swapped_table_cells() -> None:
    new = ORIGINAL.replace("| Alpha | -4% |", "| Alpha | 9% |").replace(
        "| Beta | 9% |", "| Beta | -4% |"
    )
    assert check(ORIGINAL, new)


def test_flags_duplicated_group_heading() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("# A. Queue\n", "# A. Queue\n# A. Queue\n", 1))


def test_flags_changed_stray_batch_status_bullet() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("- Status: pending", "- Status: ready"))


def test_flags_dropped_negation_with_numbers_intact() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("does not beat", "does beat"))


def test_passes_a_faithful_card_rewrite() -> None:
    new = ORIGINAL.replace("## A1. Same title\n", "## A1. Same title\n5%\nDetails\n")
    assert check(ORIGINAL, new) == []
