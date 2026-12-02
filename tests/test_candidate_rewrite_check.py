"""Check preservation of candidate backlog facts."""

from pathlib import Path

import pytest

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
    """Preserve numbers and protected passages in idea files."""
    original = "### A1. Example\nStatus: not ready, 5 results.\n"
    new = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [file](candidates/example.md)\n"
    idea = (
        "# A1. Example\n\nBack to [entry](../WEB_RESEARCH_CANDIDATES.md#a1-example).\n"
        "\n## Details\n\n## Original status\nStatus: not ready, 5 results.\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("5 results", "results")})


def test_candidate_external_details_resolve_relative_links() -> None:
    """Compare links after resolving their relative paths."""
    original = "### A1. Example\nSee [report](README.md) and [heading](#a1-example).\n"
    new = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [file](candidates/example.md)\n"
    idea = (
        "## Details\nSee [report](../README.md) and "
        "[heading](../WEB_RESEARCH_CANDIDATES.md#a1-example).\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("../README.md", "README.md")})


def test_candidate_idea_links_require_own_anchor_and_existing_targets(tmp_path: Path) -> None:
    """Validate backlinks and relative targets."""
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
    """Reject moved text left in a converted entry."""
    original = "### A1. Example\nMechanism. This is not a strategy with 5 results.\n"
    card = (
        "### A1. Example\n- [ ] Status: untriaged\n- Idea: none stated\n"
        "- Full entry: [file](candidates/example.md)\n"
    )
    idea = "# A1. Example\n\n## Details\n- Mechanism: This is not a strategy with 5 results.\n"
    assert not check(original, card, {"A1": idea})
    assert check(
        original, card + "Mechanism. This is not a strategy with 5 results.\n", {"A1": idea}
    )


def test_candidate_partial_details_keep_unconverted_entry() -> None:
    """An unconverted entry retains the legacy comparison during a pilot."""
    original = "### A1. One\nMechanism. Value 3.\n### A2. Two\nMechanism. Value 4.\n"
    new = (
        "### A1. One\n- [ ] Status: untriaged\n- Full entry: [one](candidates/one.md)\n"
        "### A2. Two\nMechanism. Value 4.\n"
    )
    assert not check(original, new, {"A1": "## Details\nMechanism. Value 3.\n"})


def test_candidate_reflowed_leftover_and_separator() -> None:
    """Reject leftover prose in a converted block but ignore separator lines."""
    original = "### A1. Example\nMechanism. A long original sentence.\n"
    card = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [x](candidates/example.md)\n"
    idea = "## Details\nMechanism. A long original sentence.\n---\n"
    assert not check(original, card + "\n", {"A1": idea})
    assert check(original, card + "A long original\nsentence.\n", {"A1": idea})


def test_candidate_back_to_details_is_not_stripped() -> None:
    """Ordinary detail starting Back to remains evidence."""
    original = "### A1. Example\nBack to the previous 42 observations.\n"
    card = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [x](candidates/example.md)\n"
    assert not check(original, card, {"A1": "## Details\nBack to the previous 42 observations.\n"})


def test_candidate_main_partial_require_all_and_links(tmp_path: Path, monkeypatch, capsys) -> None:
    """The CLI supports a pilot, duplicate filenames, backlinks, and final strictness."""
    import sys
    from types import SimpleNamespace

    from scripts import check_candidate_rewrite as checker

    research = tmp_path / "research"
    folder = research / "candidates"
    folder.mkdir(parents=True)
    original = "### A1. Same\nValue 3.\n### A2. Same\nValue 4.\n### A3. Other\nValue 5.\n"
    card = "- [ ] Status: untriaged\n- Full entry: [file](candidates/{name})\n"
    new = (
        "### A1. Same\n"
        + card.format(name="same.md")
        + "### A2. Same\n"
        + card.format(name="same-2.md")
        + "### A3. Other\nValue 5.\n"
    )
    backlog = research / "WEB_RESEARCH_CANDIDATES.md"
    backlog.write_text(new)
    for name, heading, value, anchor in [
        ("same.md", "A1. Same", 3, "a1-same"),
        ("same-2.md", "A2. Same", 4, "a2-same"),
    ]:
        (folder / name).write_text(
            f"# {heading}\nBack to [entry](../WEB_RESEARCH_CANDIDATES.md#{anchor}).\n"
            f"## Details\nValue {value}.\n"
        )
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=original))
    monkeypatch.setattr(
        sys, "argv", ["checker", "--new", str(backlog), "--details-dir", str(folder)]
    )
    assert checker.main() == 0
    monkeypatch.setattr(sys, "argv", sys.argv + ["--require-all"])
    assert checker.main() == 1
    assert "A3" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    (folder / "same-2.md").write_text(
        (folder / "same-2.md").read_text().replace("#a2-same", "#a1-same")
    )
    assert checker.main() == 1
    backlog.write_text(new.replace("candidates/same-2.md", "candidates/same.md"))
    assert checker.main() == 1


def test_candidate_moved_line_in_other_text_is_detected() -> None:
    """Detect a moved line embedded in other backlog prose."""
    original = "### A1. Example\nA sufficiently long original detail line.\n# Notes\n---\n"
    card = (
        "### A1. Example\n- [ ] Status: untriaged\n"
        "- Full entry: [file](candidates/example.md)\n# Notes\n---\n"
    )
    idea = "## Details\nA sufficiently long original detail line.\n---\n"
    assert not check(original, card, {"A1": idea})
    assert check(
        original, card + "Prefix A sufficiently long original detail line. suffix\n", {"A1": idea}
    )


def test_candidate_shared_original_lines_are_not_leftovers() -> None:
    """Shared original boilerplate is not mistaken for unmoved text."""
    original = (
        "### A1. First\nValidation stage: Literature only.\nUnique first entry sentence.\n"
        "### A2. Second\nValidation stage: Literature only.\n"
    )
    new = (
        "### A1. First\n- [ ] Status: untriaged\n- Full entry: [x](candidates/first.md)\n"
        "### A2. Second\nValidation stage: Literature only.\n"
    )
    idea = "## Details\nValidation stage: Literature only.\nUnique first entry sentence.\n"
    assert not check(original, new, {"A1": idea})
    assert check(original, new + "Unique first entry sentence.\n", {"A1": idea})


def test_candidate_heading_date_can_appear_on_card() -> None:
    """A status date present in the entry heading is not new."""
    original = "### A1. Example — RESOLVED 2026-07-19\nMechanism. No effect.\n"
    new = (
        "### A1. Example — RESOLVED 2026-07-19\n- [x] Status: resolved 2026-07-19\n"
        "- Full entry: [x](candidates/example.md)\n"
    )
    assert not check(original, new, {"A1": "## Details\nMechanism. No effect.\n"})


def test_candidate_main_uses_scratch_backlog_directory(tmp_path: Path, monkeypatch) -> None:
    """Resolve card and idea links relative to the supplied scratch backlog."""
    import sys
    from types import SimpleNamespace

    from scripts import check_candidate_rewrite as checker

    folder = tmp_path / "candidates"
    folder.mkdir()
    original = "### A1. Example\nSee [report](report.md).\n"
    backlog = tmp_path / "WEB_RESEARCH_CANDIDATES.md"
    backlog.write_text(
        "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [x](candidates/example.md)\n"
    )
    (tmp_path / "report.md").write_text("report")
    (folder / "example.md").write_text(
        "# A1. Example\n"
        "Back to [entry](../WEB_RESEARCH_CANDIDATES.md#a1-example).\n"
        "## Details\nSee [report](../report.md).\n"
    )
    monkeypatch.setattr(checker.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=original))
    monkeypatch.setattr(
        sys, "argv", ["checker", "--new", str(backlog), "--details-dir", str(folder)]
    )
    assert checker.main() == 0


def test_candidate_shared_substring_in_original_is_not_leftover() -> None:
    """A moved line already embedded elsewhere is shared, not leftover text."""
    original = (
        "### A1. Example\nresearch/reports/specific-report.md\n"
        "Unique original detail for this entry.\n# Summary\n"
        "See research/reports/specific-report.md for the report.\n"
    )
    new = (
        "### A1. Example\n- [ ] Status: untriaged\n"
        "- Full entry: [x](candidates/example.md)\n# Summary\n"
        "See research/reports/specific-report.md for the report.\n"
    )
    idea = (
        "## Details\nresearch/reports/specific-report.md\nUnique original detail for this entry.\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new + "Unique original detail for this entry.\n", {"A1": idea})


def test_candidate_fourth_level_section_stays_in_main() -> None:
    """A nested section after an entry is an independent non-entry block."""
    original = (
        "### A1. Example\nMechanism. Result 5.\n"
        "#### Appended to existing entries this batch\nNote 7 and `code`.\n"
    )
    new = (
        "### A1. Example\n- [ ] Status: untriaged\n"
        "- Full entry: [x](candidates/example.md)\n"
        "#### Appended to existing entries this batch\nNote 7 and `code`.\n"
    )
    assert not check(original, original)
    assert not check(original, new, {"A1": "## Details\nMechanism. Result 5.\n"})


def test_candidate_title_and_status_do_not_pad_detail_counts() -> None:
    """Title and status copies cannot mask lost negation or dates in Details."""
    original = (
        "### A1. Example — RESOLVED, NO-GO 2026-07-19\n"
        "Mechanism. It does not work on 2026-07-19.\n\nStatus: not ready 2026-07-19.\n"
    )
    new = (
        "### A1. Example — RESOLVED, NO-GO 2026-07-19\n"
        "- [x] Status: resolved 2026-07-19\n- Full entry: [x](candidates/example.md)\n"
    )
    idea = (
        "### A1. Example — RESOLVED, NO-GO 2026-07-19\n"
        "## Details\nMechanism. It does not work on 2026-07-19.\n"
        "## Original status\nStatus: not ready 2026-07-19.\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("does not work", "does work")})
    assert check(original, new, {"A1": idea.replace("work on 2026-07-19", "work")})
    assert check(original, new, {"A1": idea.replace("Status: not ready", "Status: ready")})


def test_candidate_card_date_must_come_from_heading_or_status() -> None:
    """A date found only in body evidence cannot become the card status date."""
    original = "### A1. Example\nMechanism. Recorded 2026-07-19.\n\nStatus: untriaged.\n"
    new = (
        "### A1. Example\n- [x] Status: resolved 2026-07-19\n"
        "- Full entry: [x](candidates/example.md)\n"
    )
    idea = "## Details\nMechanism. Recorded 2026-07-19.\n## Original status\nStatus: untriaged.\n"
    assert check(original, new, {"A1": idea})


def test_candidate_horizontal_rules_do_not_belong_to_entries() -> None:
    """Separators can be kept or removed around converted entries and in details."""
    original = "### A1. Example\nMechanism. 5 results.\n---\n# D. Parked hypotheses\nNotes.\n"
    card = "### A1. Example\n- [ ] Status: untriaged\n- Full entry: [x](candidates/example.md)\n"
    idea = "## Details\nMechanism. 5 results.\n---\n"
    for separator in ("---\n", ""):
        assert not check(
            original, card + separator + "# D. Parked hypotheses\nNotes.\n", {"A1": idea}
        )
        assert not check(
            original,
            card + separator + "# D. Parked hypotheses\nNotes.\n",
            {"A1": idea.replace("---\n", "")},
        )


def test_candidate_horizontal_rules_are_ignored_in_all_blocks() -> None:
    """Decorative hyphens can change in non-entry blocks without altering evidence."""
    original = "# Notes\nText 3.\n---\n### A1. Example\nMechanism. 5 results.\n"
    new = "# Notes\nText 3.\n### A1. Example\nMechanism. 5 results.\n----\n"
    assert not check(original, new)


def test_candidate_new_backlog_anchor_does_not_add_numbers() -> None:
    """New backlog anchors resolve while visible link text remains checked."""
    original = "## 2026-09-23 batch\nIntro.\n### A1. Example\nMechanism. See the table.\n"
    new = (
        "## 2026-09-23 batch\nIntro.\n### A1. Example\n- [ ] Status: untriaged\n"
        "- Full entry: [x](candidates/example.md)\n"
    )
    idea = (
        "## Details\nMechanism. See [the table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch).\n"
    )
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("#2026-09-23-batch", "#2026-09-24-batch")})
    assert check(original, new, {"A1": idea.replace("[the table]", "[table 42]")})


def test_candidate_backlog_anchor_accepts_duplicate_heading_suffix() -> None:
    """Repeated heading anchors use the same numbered suffixes as the contents list."""
    original = "## Batch 2026\nIntro.\n## Batch 2026\nIntro.\n### A1. Example\nSee table.\n"
    new = (
        "## Batch 2026\nIntro.\n## Batch 2026\nIntro.\n### A1. Example\n"
        "- [ ] Status: untriaged\n- Full entry: [x](candidates/example.md)\n"
    )
    idea = "## Details\nSee [table](../WEB_RESEARCH_CANDIDATES.md#batch-2026-1).\n"
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("batch-2026-1", "batch-2026-2")})


def test_candidate_resolved_only_first_paragraph_is_protected() -> None:
    """Keep the result verbatim while allowing the later explanation to become bullets."""
    original = (
        "### 3. Hard-to-borrow / short-interest signal — RESOLVED, NO-GO "
        "(2026-07-17, free-data cut)\n"
        "`research/stock-signals/short-interest/2026-07-17-short-interest-nogo.md`. "
        "Built as `short_interest`\n"
        "strategy on a new FINRA consolidated-short-interest data pipeline\n"
        "(`src/ggTrader/lab/short_interest_data.py`, 86,793-row backfill, 150\n"
        "settlement dates 2020-04 through present). WFO (SP500, 20 folds): OOS\n"
        "Sharpe 0.27 vs SPY 0.61, WFE 0.11 (below the 0.50 floor), regime-halt 16/20\n"
        "folds, a noise/overfitting rejection, consistent with the\n"
        "value-weighted-insignificance caveat already flagged below. The paid\n"
        "cost-to-borrow/utilization version remains untested (feasibility risk, not\n"
        "attempted). Notable reusable infrastructure: `discover_settlement_dates()`\n"
        "corrects a real bug where guessing FINRA's settlement-date calendar (15th/\n"
        "month-end) silently missed 47% of real cycles (dates shift to the nearest\n"
        "business day around weekends/holidays), use it for any future FINRA\n"
        "short-interest work rather than re-deriving dates from a calendar rule.\n"
        "\n"
        "Underweight/avoid/short names transitioning from easy- to hard-to-borrow\n"
        'with rising fees. Verdad Capital "Costly Shorts" (2024) is the primary\n'
        "source; Asquith-Pathak-Ritter (JFE 2005) is real but narrower than often\n"
        "summarized, uses short interest + institutional ownership, not\n"
        "fees/utilization directly, and its headline underperformance (215bps/mo) is\n"
        "equal-weighted only, the value-weighted result (39bps/mo) is\n"
        "insignificant, meaning the effect concentrates in small/illiquid names, a\n"
        "real caveat for a large/mid-cap application. Data: FINRA short-interest is\n"
        "free but bi-monthly/low-frequency; real-time borrow-fee/utilization data\n"
        "(Ortex, IHS Markit) is paid, flag as feasibility risk before committing\n"
        "engineering time; a free-data-only (bi-monthly short interest) version is\n"
        "the first-wave-feasible fallback.\n"
    )
    heading, body = original.split("\n", 1)
    result, description = body.split("\n\n", 1)
    description = description.replace("source; Asquith", "source;\n- Sources: Asquith")
    description = description.replace("Data: FINRA", "\n- Data: FINRA")
    idea = "## Details\n" + result + "\n\n- Mechanism: " + description
    new = (
        heading + "\n- [x] Status: resolved 2026-07-17\n- Full entry: [x](candidates/example.md)\n"
    )
    assert not check(original, new, {"3": idea})
    assert check(original, new, {"3": idea.replace("Built as", "Created as")})


def test_candidate_resolved_status_remains_protected() -> None:
    """A resolved Status passage remains word-for-word evidence."""
    original = "### A1. Example — RESOLVED\nMechanism. No change.\n\nStatus: resolved 5 results.\n"
    new = (
        "### A1. Example — RESOLVED\n- [x] Status: resolved\n"
        "- Full entry: [x](candidates/example.md)\n"
    )
    idea = "## Details\nMechanism. No change.\n## Original status\nStatus: resolved 5 results.\n"
    assert not check(original, new, {"A1": idea})
    assert check(original, new, {"A1": idea.replace("resolved 5 results", "resolved 5 losses")})


def test_candidate_intentionally_rewritten_sections_are_exempt_only() -> None:
    """Keep headings and all other backlog blocks subject to preservation checks."""
    import re
    import subprocess

    root = Path(__file__).resolve().parents[1]
    available = subprocess.run(
        ["git", "cat-file", "-e", "e56205f7^{commit}"], cwd=root, capture_output=True
    )
    if available.returncode:
        pytest.skip("the pinned original commit is not in this clone (shallow checkout)")
    original = subprocess.run(
        ["git", "show", "e56205f7:research/WEB_RESEARCH_CANDIDATES.md"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rewritten = original
    for title in ("How this file gets updated", "Status legend"):
        rewritten = re.sub(
            rf"(?ms)(^## {re.escape(title)}\n).*?(?=^#{{1,6}}\s|\Z)",
            r"\1Replacement text without old tokens.\n\n",
            rewritten,
            count=1,
        )
    assert not check(original, rewritten)
    assert check(original, rewritten.replace("14 candidates, ranked", "candidates, ranked", 1))
    assert check(original, rewritten.replace("not yet a list of", "a list of", 1))
    assert check(original, rewritten.replace("## Status legend", "## Changed legend", 1))


def test_candidate_section_exemptions_keep_entry_evidence_strict() -> None:
    """Exempted guidance cannot mask numbers dropped from a card or idea."""
    original = (
        "## How this file gets updated\n`queued`\n## Status legend\n`resolved`\n"
        "### A1. Example\nMechanism. 5 results.\n"
    )
    new = (
        "## How this file gets updated\nNew guidance.\n## Status legend\nNew legend.\n"
        "### A1. Example\n- [ ] Status: untriaged\n- Idea: 5 results.\n"
        "- Full entry: [x](candidates/example.md)\n"
    )
    assert not check(original, new, {"A1": "## Details\nMechanism. 5 results.\n"})
    assert check(original, new, {"A1": "## Details\nMechanism. results.\n"})
    assert check(
        original, new.replace("Idea: 5", "Idea: 7"), {"A1": "## Details\nMechanism. 5 results.\n"}
    )


def test_candidate_how_it_works_line_accepts_only_original_numbers() -> None:
    """A mechanism card line is permitted and cannot introduce a number."""
    original = "### A1. Example\nMechanism. Uses 5 observations.\n"
    card = (
        "### A1. Example\n- [ ] Status: untriaged\n- Idea: Example.\n"
        "- How it works: Uses 5 observations.\n- Full entry: [x](candidates/example.md)\n"
    )
    idea = "## Details\nMechanism. Uses 5 observations.\n"
    assert not check(original, card, {"A1": idea})
    assert check(original, card.replace("works: Uses 5", "works: Uses 7"), {"A1": idea})


def test_basis_point_suffix_counts_as_the_number() -> None:
    """A number written as 215bps in the original matches 215 basis points in the rewrite."""
    original = ORIGINAL.replace("Notes 33.", "Notes 215bps/mo.")
    assert not check(original, original.replace("215bps/mo", "215 basis points per month"))
    assert check(original, original.replace("215bps/mo", "315 basis points per month"))
