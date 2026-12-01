"""Check preservation of candidate backlog facts."""

from pathlib import Path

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


def test_accepts_card_with_original_details() -> None:
    new = ORIGINAL.replace("## A1. Same title\n", "## A1. Same title\n5%\nDetails\n")
    assert check(ORIGINAL, new) == []


def test_passes_a_faithful_card_rewrite() -> None:
    original = """## A1. Example
**Mechanism.** It does not beat SPY by 5% — this long sentence has a caveat.
**Evidence status:** Preliminary evidence with 3 samples.
**Status:** untriaged.
"""
    new = """## A1. Example
- Status: untriaged
- Idea: not 5%
Details
- Mechanism: It does not beat SPY by 5%, this long sentence. It has a caveat.
- Evidence status: Preliminary evidence with 3 samples.
- Status: untriaged.
"""
    assert check(original, new) == []


def test_flags_status_negation() -> None:
    assert check(ORIGINAL, ORIGINAL.replace("Status: Not ready.", "Status: ready."))


def test_allows_rewriting_how_to_read_batch() -> None:
    assert not check(
        "### How to read this batch\nOriginal prose.\n",
        "### How to read this batch\nRewritten prose.\n",
    )


def test_reports_first_changed_heading() -> None:
    problems = check(ORIGINAL, ORIGINAL.replace("## A1. Same title", "## A1. Changed"))
    assert "A1. Same title" in problems[0] and "A1. Changed" in problems[0]


def test_detects_unicode_minus_changed_to_positive() -> None:
    original = "## A1. Test\nMechanism. Return −4%.\n"
    assert check(original, original.replace("−4%", "4%"))


def test_status_is_not_cut_at_data_from() -> None:
    original = "## A1. Test\nStatus: untriaged. Data from CRSP. Not verified.\n"
    assert check(original, original.replace("Not verified", "Verified"))


def test_moving_status_number_to_next_entry_is_flagged() -> None:
    original = "## A1. Same\nStatus: 3 results.\n## A2. Same\nMechanism. 4 results.\n"
    new = "## A1. Same\nStatus: results.\n## A2. Same\nMechanism. 4 results, 3 results.\n"
    assert check(original, new)


def test_batch_introduction_is_protected() -> None:
    original = "## 2026-01-01 batch — Ideas\nNotes are not final.\n"
    assert check(original, original.replace("not final", "final"))


def test_resolved_result_is_protected_when_labels_run_in() -> None:
    original = (
        "## A1. Example — RESOLVED\nOur result: loss of 5%.\n"
        "Mechanism. Rotate assets.\nStatus: resolved.\n"
    )
    new = original.replace("Our result: loss of 5%", "Our result: gain of 5%")
    assert check(original, new)


def test_duplicate_heading_identifies_occurrence() -> None:
    new = ORIGINAL.replace("# A. Queue\n", "# A. Queue\n# A. Queue\n", 1)
    assert "Heading 3:" in check(ORIGINAL, new)[0]


def test_candidate_external_details_preserve_numbers_and_protected_text() -> None:
    original = "### A1. Example\nStatus: not ready, 5 results.\n"
    new = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [file](candidates/example.md)\n"
    idea = (
        "# A1. Example\n\nBack to [entry](../WEB_RESEARCH_CANDIDATES.md#a1-example).\n"
        "\n## Details\nStatus: not ready, 5 results.\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("5 results", "results")})


def test_candidate_external_details_resolve_relative_links() -> None:
    original = "### A1. Example\nSee [report](README.md) and [heading](#a1-example).\n"
    new = "### A1. Example\n- [ ] Status: untriaged\n"
    idea = (
        "## Details\nSee [report](../README.md) and "
        "[heading](../WEB_RESEARCH_CANDIDATES.md#a1-example).\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("../README.md", "README.md")})


def test_candidate_idea_links_require_own_anchor_and_existing_targets(tmp_path: Path) -> None:
    from scripts.check_candidate_rewrite import idea_link_problems

    research = tmp_path / "research"
    folder = research / "candidates"
    folder.mkdir(parents=True)
    (research / "WEB_RESEARCH_CANDIDATES.md").write_text("backlog")
    (research / "report.md").write_text("report")
    path = folder / "example.md"
    good = "Back to [entry](../WEB_RESEARCH_CANDIDATES.md#a1-example-1).\n[report](../report.md)"
    assert idea_link_problems(good, path, "a1-example-1", research) == []
    assert idea_link_problems(good.replace("example-1", "example"), path, "a1-example-1", research)
    assert idea_link_problems(
        good.replace("../report.md", "report.md"), path, "a1-example-1", research
    )


def test_candidate_moved_text_left_in_main_fails() -> None:
    original = "### A1. Example\nMechanism. This is not a strategy with 5 results.\n"
    card = "### A1. Example\n- [ ] Status: untriaged\n- Idea: none stated\n"
    idea = "# A1. Example\n\n## Details\n- Mechanism: This is not a strategy with 5 results.\n"
    assert not check(original, card, {"A1": idea})
    assert check(
        original, card + "Mechanism. This is not a strategy with 5 results.\n", {"A1": idea}
    )
