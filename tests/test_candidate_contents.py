"""The candidates contents list must match the entry headings and status lines."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "candidate_contents", ROOT / "scripts" / "candidate_contents.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_contents_list_is_current() -> None:
    """Run `python scripts/candidate_contents.py --write` if this fails."""
    text = MODULE.BACKLOG.read_text()
    assert MODULE.current_block(text) == MODULE.build(text)


def test_every_contents_link_resolves() -> None:
    """Each contents link points at a real heading."""
    text = MODULE.BACKLOG.read_text()
    seen: dict[str, int] = {}
    anchors = {MODULE.make_slug(line, seen) for line in text.split("\n") if line.startswith("#")}
    links = re.findall(r"\]\(#([^)]+)\)", MODULE.current_block(text))
    assert links and all(link in anchors for link in links)


def card_document(entries: str) -> str:
    """Wrap entry fixtures in a minimal backlog."""
    entries = re.sub(r"(?m)^(- \[[ x]\] Status:[^\n]*)$", r"\1\n- How it works: Example.", entries)
    return f"{MODULE.START}\n\nold\n\n{MODULE.END}\n\n## 2026-01-01\n\n{entries}\n"


def test_all_eight_labels_and_boxes() -> None:
    """Cards retain their labels, dates and checkbox states."""
    labels = [
        ("untriaged", " "),
        ("queued", " "),
        ("testing", " "),
        ("resolved", "x"),
        ("resolved, infeasible", "x"),
        ("infeasible, checked", " "),
        ("built, blocked on live data", " "),
        ("parked", " "),
    ]
    for label, box in labels:
        text = card_document(
            f"### 1. Example **(RESOLVED 2020-01-01)**\n"
            f"- [{box}] Status: {label} 2026-01-02; brief\nDetails\nStatus: old"
        )
        result = MODULE.build(text)
        assert f"- [{box}] {label.capitalize()} 2026-01-02: [1. Example]" in result
        assert result.rstrip().endswith("(brief)")


def test_heading_note_exceptions_for_form_144_and_defi_arbitrage() -> None:
    """The two historical heading qualifiers take precedence over card notes."""
    text = card_document(
        "### 6. Form 144 vs. Form 4 — low priority\n- [ ] Status: untriaged; other\nDetails\n\n"
        "### 10. DeFi/tokenized-equity 24/7 arbitrage — "
        "unverified, most speculative, no source located\n- [ ] Status: untriaged; other\nDetails"
    )
    result = MODULE.build(text)
    assert "(low priority)" in result
    assert "(unverified, most speculative, no source located)" in result
    assert "(other)" not in result


def test_long_notes_stay_hidden() -> None:
    """Only notes at most 32 characters appear in contents."""
    text = card_document(
        f"### 1. Short\n- [ ] Status: queued; {'a' * 32}\nDetails\n"
        f"### 2. Long\n- [ ] Status: testing; {'b' * 33}\nDetails"
    )
    result = MODULE.build(text)
    assert f"({'a' * 32})" in result
    assert f"({'b' * 33})" not in result


def test_card_note_ends_at_next_semicolon() -> None:
    """A short qualifier remains visible before a longer explanation."""
    text = card_document(
        "### A17. ENSO-conditioned soft-commodity allocation\n"
        "- [ ] Status: untriaged; low; the ETF proxies don't cover most contracts\nDetails"
    )
    assert "(low)" in MODULE.build(text)


@pytest.mark.parametrize("status", ["- [ ] Status: Queued", "- [ ] Status: queued "])
def test_invalid_card_status_names_entry(status: str) -> None:
    """Near-miss cards fail instead of silently falling back."""
    with pytest.raises(ValueError, match=r"1\. Example"):
        MODULE.build(card_document(f"### 1. Example\n{status}\nDetails"))


@pytest.mark.parametrize("status", ["- [x] Status: untriaged", "- [ ] Status: resolved"])
def test_card_checkbox_must_match_status(status: str) -> None:
    """Both resolved labels alone require a checked box."""
    with pytest.raises(ValueError, match=r"1\. Example"):
        MODULE.build(card_document(f"### 1. Example\n{status}\nDetails"))


def test_card_status_line_is_read() -> None:
    """Card status wins over old status under Details and the heading."""
    text = card_document(
        "### 1. Example **(RESOLVED 2020-01-01)**\n"
        "- [ ] Status: testing 2026-01-02; Keep, as written!\n"
        "- Idea: Example\nDetails\nStatus: resolved 2021-01-01"
    )
    assert (
        "- [ ] Testing 2026-01-02: [1. Example](#1-example-resolved-2020-01-01) (Keep, as written!)"
        in MODULE.build(text)
    )


def test_queued_and_testing_are_counted_unticked() -> None:
    """New active labels have separate counts and unticked boxes."""
    assert MODULE.classify("1. Example", "- [ ] Status: queued") == ("queued", False, "")
    assert MODULE.classify("1. Example", "- [ ] Status: testing") == ("testing", False, "")
    text = card_document(
        "### 1. One\n- [ ] Status: queued\nDetails\n### 2. Two\n- [ ] Status: testing\nDetails"
    )
    result = MODULE.build(text)
    assert "2 candidates:** 1 queued, 1 testing." in result
    assert "- [ ] Queued:" in result and "- [ ] Testing:" in result


def test_count_order_is_resolved_queued_testing_untriaged_infeasible_built_parked() -> None:
    """Counts use the specified order regardless of entry order."""
    labels = [
        "parked",
        "built, blocked on live data",
        "infeasible, checked",
        "untriaged",
        "testing",
        "queued",
        "resolved",
    ]
    entries = "\n".join(
        f"### {i}. Example\n- [{'x' if label == 'resolved' else ' '}] Status: {label}\nDetails"
        for i, label in enumerate(labels, 1)
    )
    assert (
        "7 candidates:** 1 resolved, 1 queued, 1 testing, 1 untriaged, "
        "1 infeasible, 1 built, 1 parked." in MODULE.build(card_document(entries))
    )


def test_nested_status_is_ignored() -> None:
    """A nested heading's status cannot replace its parent card."""
    text = card_document(
        "### 1. Example\n- [ ] Status: queued\nDetails\n- Status: resolved\n"
        "#### Nested\n- Status: resolved 2026-01-01"
    )
    assert "- [ ] Queued: [1. Example]" in MODULE.build(text)


def contents_entries(text: str) -> dict[str, list[tuple[str, str]]]:
    """Return each batch's ordered candidate IDs and displayed titles."""
    groups: dict[str, list[tuple[str, str]]] = {}
    batch = ""
    for line in text.splitlines():
        batch_match = re.match(r"^\*\*\[.*\]\(#([^)]+)\)\*\*$", line)
        if batch_match:
            batch = batch_match.group(1)
            groups.setdefault(batch, [])
        row = re.match(r"^- \[[ x]\] [^:\n]+: \[(([A-Z]?\d+)\.[^\]]+)\]", line)
        if row:
            groups.setdefault(batch, []).append((row.group(2), row.group(1)))
    return groups


def test_sixty_seven_ids_boxes_and_counts() -> None:
    """Preserve original IDs and titles in batch order while statuses can change."""
    expected = (ROOT / "tests" / "data" / "candidate_contents_e56205f7.md").read_text()
    original = contents_entries(expected)
    current = contents_entries(MODULE.build(MODULE.BACKLOG.read_text()))
    originals = [entry for rows in original.values() for entry in rows]
    current_entries = [entry for rows in current.values() for entry in rows]
    ids = {code for code, _ in originals}
    assert len(originals) == 67
    assert len(current_entries) >= 67
    assert len({code for code, _ in current_entries}) == len(current_entries)
    for batch, rows in original.items():
        assert [entry for entry in current.get(batch, []) if entry[0] in ids] == rows


def test_write_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two writes leave exactly the same file bytes."""
    path = tmp_path / "backlog.md"
    path.write_text(card_document("### 1. Example\n- [ ] Status: untriaged"))
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    assert MODULE.main() == 0
    once = path.read_bytes()
    assert MODULE.main() == 0
    assert path.read_bytes() == once


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        (
            "### A17. ENSO-conditioned soft-commodity allocation — resolved",
            "enso-conditioned-soft-commodity-allocation.md",
        ),
        ('### 1. Foo (bar)/"Baz"', "foo-bar-baz.md"),
    ],
)
def test_candidate_idea_file_name(heading: str, expected: str) -> None:
    """Normalize the title into a filename."""
    assert MODULE.idea_file_name(heading) == expected


def test_candidate_file_links_vacuous_for_current_backlog() -> None:
    """Accept the backlog before cards exist."""
    assert MODULE.check_idea_files(MODULE.BACKLOG.read_text(), ROOT / "research") == []


def test_candidate_file_links_and_duplicate_names(tmp_path: Path) -> None:
    """Check linked files and repeated title names."""
    folder = tmp_path / "candidates"
    folder.mkdir()
    for name in ("example.md", "example-2.md", "example-3.md"):
        (folder / name).write_text("detail")
    text = "".join(
        f"### A{i}. Example\n- [ ] Status: untriaged\n- Full entry: [detail](candidates/{name})\n"
        for i, name in enumerate(("example.md", "example-2.md", "example-3.md"), 1)
    )
    assert MODULE.check_idea_files(text, tmp_path) == []
    assert MODULE.check_idea_files(text.replace("example-2.md", "example.md"), tmp_path)
    (folder / "example-3.md").unlink()
    assert MODULE.check_idea_files(text, tmp_path)
    (folder / "extra.md").write_text("orphan")
    assert MODULE.check_idea_files(text, tmp_path)
    assert MODULE.check_idea_files(
        text.replace("[detail]", "[a](candidates/example.md) [b]", 1), tmp_path
    )


def test_candidate_empty_filename_is_rejected() -> None:
    """An entry title must contain a letter or digit."""
    with pytest.raises(ValueError):
        MODULE.idea_file_name("### A1. !!!")
    assert MODULE.idea_file_name("### A1. Café") == "café.md"


@pytest.mark.parametrize("body", ["", "Status: untriaged", "Mechanism. Idea.\nStatus: queued"])
def test_candidate_missing_card_names_entry(body: str) -> None:
    """A missing first-line card cannot fall back to legacy status."""
    with pytest.raises(ValueError, match=r"A1\. Example"):
        MODULE.build(card_document(f"### A1. Example — RESOLVED\n{body}"))


def test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box() -> (
    None
):
    """Every numbered entry has a complete card with matching status and evidence order."""
    text = MODULE.BACKLOG.read_text()
    entries = re.findall(r"(?ms)^### ((?:\d+|[A-Z]\d+)\.[^\n]*)\n(.*?)(?=^#{1,6} |\Z)", text)
    expected = (ROOT / "tests" / "data" / "candidate_contents_e56205f7.md").read_text()
    original_ids = set(re.findall(r"(?m)^- \[[ x]\] [^\n]*?: \[([A-Z]?\d+)\.", expected))
    current_ids = {heading.split(".", 1)[0] for heading, _ in entries}
    assert len(entries) >= 67
    assert len(current_ids) == len(entries)
    assert original_ids <= current_ids
    for heading, body in entries:
        card = body.lstrip("\n").split("\n\n", 1)[0].splitlines()
        match = MODULE.CARD.fullmatch(card[0])
        assert match, heading
        assert (match.group(1) == "x") == (
            match.group(2) in ("resolved", "resolved, infeasible")
        ), heading
        for label in ("Idea", "Evidence", "Data", "Next", "Full entry"):
            assert sum(line.startswith(f"- {label}:") for line in card) == 1, (
                f"{heading}: missing or duplicated {label} line"
            )
        how = [i for i, line in enumerate(card) if line.startswith("- How it works:")]
        message = f"{heading}: missing or misplaced How it works line"
        assert len(how) == 1 and card[how[0]].removeprefix("- How it works:").strip(), message
        idea_index = next(i for i, line in enumerate(card) if line.startswith("- Idea:"))
        assert how[0] == idea_index + 1 and card[how[0] + 1].startswith("- Evidence:"), message
        evidence = next(line for line in card if line.startswith("- Evidence:"))
        assert evidence.startswith("- Evidence: Our result:") and "Paper" in evidence, heading
        assert re.search(
            r"\]\(candidates/[^)]+\.md\)",
            next(line for line in card if line.startswith("- Full entry:")),
        ), heading


def test_candidate_new_entry_survives_write_and_original_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal new entry needs no edits to the historical contents fixture."""
    import shutil

    research = tmp_path / "research"
    research.mkdir()
    shutil.copytree(ROOT / "research" / "candidates", research / "candidates")
    path = research / "WEB_RESEARCH_CANDIDATES.md"
    path.write_text(
        MODULE.BACKLOG.read_text()
        + "\n### Z99. New example\n- [ ] Status: queued\n- Idea: Example.\n"
        + "- How it works: Example.\n"
        + "- Evidence: Our result: none stated. Paper: none stated.\n"
        + "- Data: none stated.\n- Next: none stated.\n"
        + "- Full entry: [file](candidates/new-example.md)\n"
    )
    (research / "candidates" / "new-example.md").write_text("# Z99. New example\n")
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    assert MODULE.main() == 0
    assert MODULE.check_idea_files(path.read_text(), research) == []
    test_contents_list_is_current()
    test_sixty_seven_ids_boxes_and_counts()
    test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()


def test_candidate_how_it_works_is_required_ordered_and_nonempty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once a card has the line, every card needs a nonempty line in order."""
    text = re.sub(r"(?m)^- How it works:.*\n", "", MODULE.BACKLOG.read_text())
    with_lines = re.sub(r"(?m)^(- Idea:.*)$", r"\1\n- How it works: Explanation.", text)
    assert MODULE.build(with_lines) == MODULE.build(MODULE.BACKLOG.read_text())
    path = tmp_path / "backlog.md"
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    path.write_text(text)
    with pytest.raises(AssertionError):
        test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()
    path.write_text(with_lines)
    test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()
    path.write_text(with_lines.replace("- How it works: Explanation.\n", "", 1))
    with pytest.raises(AssertionError):
        test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()
    path.write_text(with_lines.replace("- How it works: Explanation.", "- How it works: ", 1))
    with pytest.raises(AssertionError):
        test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()
    path.write_text(
        with_lines.replace("- How it works: Explanation.\n- Evidence:", "- Evidence:", 1).replace(
            "- Data:", "- How it works: Explanation.\n- Data:", 1
        )
    )
    with pytest.raises(AssertionError):
        test_every_numbered_entry_has_a_card_with_five_lines_a_full_entry_link_and_matching_box()


def test_candidate_original_entry_status_can_change_after_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal status and note update does not require changing the frozen fixture."""
    text = MODULE.BACKLOG.read_text()
    expected = (ROOT / "tests" / "data" / "candidate_contents_e56205f7.md").read_text()
    original_ids = {code for rows in contents_entries(expected).values() for code, _ in rows}
    matches = list(re.finditer(r"(?m)^### ([A-Z]?\d+)\.[^\n]*\n(- \[[ x]\] Status: [^\n]*)", text))
    originals = [match for match in matches if match.group(1) in original_ids]
    if not originals:
        pytest.skip("No original numbered entry remains in the backlog")
    selected = next(
        (match for match in originals if match.group(2).startswith("- [ ] Status: untriaged")),
        originals[0],
    )
    replacement = "- [ ] Status: queued; ready for testing"
    if selected.group(2).startswith("- [ ] Status: queued"):
        replacement = "- [ ] Status: testing; ready for testing"
    updated = text[: selected.start(2)] + replacement + text[selected.end(2) :]
    path = tmp_path / "backlog.md"
    path.write_text(updated)
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    assert MODULE.main() == 0
    test_contents_list_is_current()
    test_sixty_seven_ids_boxes_and_counts()
    child = tmp_path / "addition"
    child.mkdir()
    test_candidate_new_entry_survives_write_and_original_checks(child, monkeypatch)


def test_candidate_check_rejects_missing_how_it_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command reports the entry whose mechanism line is missing."""
    path = tmp_path / "backlog.md"
    path.write_text(
        card_document("### A1. Example\n- [ ] Status: queued\n- Idea: A.\n").replace(
            "- How it works: Example.\n", ""
        )
    )
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--check"])
    assert MODULE.main() == 1


def test_candidate_check_does_not_accept_how_it_works_outside_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later paragraph cannot supply the required card line."""
    path = tmp_path / "backlog.md"
    text = card_document("### A1. Example\n- [ ] Status: queued\n- Idea: A.\n")
    text = text.replace("- How it works: Example.\n", "") + "\n- How it works: Later.\n"
    path.write_text(text)
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--check"])
    assert MODULE.main() == 1


@pytest.mark.parametrize("flag", ["--check", "--write"])
def test_candidate_cli_reports_invalid_card_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    """The command reports a missing mechanism line as one concise error."""
    path = tmp_path / "backlog.md"
    text = card_document("### A1. Example\n- [ ] Status: queued\n- Idea: A.\n")
    path.write_text(text.replace("- How it works: Example.\n", ""))
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", flag])
    assert MODULE.main() == 1
    assert capsys.readouterr().err == "A1. Example: missing How it works line\n"


def test_letter_groups_get_a_titled_subheader_once_per_batch() -> None:
    """Lettered entries sit under a group title; unlettered entries get none."""
    text = card_document(
        "### 1. Plain\n- [ ] Status: untriaged\nDetails\n\n"
        "### A1. First\n- [ ] Status: untriaged\nDetails\n\n"
        "### A2. Second\n- [ ] Status: untriaged\nDetails\n\n"
        "### B1. Third\n- [ ] Status: untriaged\nDetails"
    )
    result = MODULE.build(text)
    assert result.count("*A, Replicate*") == 1
    assert result.count("*B, Overlay*") == 1
    assert result.index("[1. Plain]") < result.index("*A, Replicate*") < result.index("[A1. First]")
    assert result.index("[A2. Second]") < result.index("*B, Overlay*") < result.index("[B1. Third]")
