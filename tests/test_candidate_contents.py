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


@pytest.fixture(autouse=True)
def isolate_synthetic_cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give generated test cards a temporary detail directory."""
    global SYNTHETIC_ROOT
    SYNTHETIC_ROOT = tmp_path
    monkeypatch.setattr(MODULE, "BACKLOG", MODULE.BACKLOG)


def card_document(entries: str) -> str:
    """Wrap entry fixtures in a minimal backlog."""
    entries = re.sub(r"(?m)^(- \[[ x]\] Status:[^\n]*)$", r"\1\n- How it works: Example.", entries)
    if "- Full entry:" not in entries:
        folder = SYNTHETIC_ROOT / "candidates"
        folder.mkdir(exist_ok=True)
        for old in folder.glob("*.md"):
            old.unlink()
        names: dict[str, int] = {}

        def add_link(match: re.Match[str]) -> str:
            heading, body = match.group(1), match.group(2)
            name = MODULE.idea_file_name(heading)
            names[name] = names.get(name, 0) + 1
            path = Path(name)
            if names[name] > 1:
                path = path.with_stem(f"{path.stem}-{names[name]}")
            (folder / path).write_text("No audit")
            return f"{heading}\n{body}\n- Full entry: [page](candidates/{path})"

        entries = re.sub(
            r"(?m)^(### (?:\d+|[A-Z]\d+)\.[^\n]*)\n"
            r"(- \[[ x]\] Status:[^\n]*\n- How it works:[^\n]*)",
            add_link,
            entries,
        )
        MODULE.BACKLOG = SYNTHETIC_ROOT / "backlog.md"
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
        assert "| [1. Example]" in result
        assert f"| {label} 2026-01-02 |" in result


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
    assert "| [1. Example](#1-example-resolved-2020-01-01) | testing 2026-01-02 |" in MODULE.build(
        text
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
    assert "| queued |" in result and "| testing |" in result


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
    assert "| [1. Example](#1-example) | queued |" in MODULE.build(text)


def contents_entries(text: str) -> dict[str, list[tuple[str, str]]]:
    """Return candidate IDs and titles from either historical list or table."""
    rows = re.findall(r"(?m)^- \[[ x]\] [^:\n]+: \[(([A-Z]?\d+)\.[^\]]+)\]", text)
    if not rows:
        rows = re.findall(r"(?m)^\| \[(([A-Z]?\d+)\.[^\]]+)\]", text)
    return {"all": [(code, title) for title, code in rows]}


def test_sixty_seven_ids_boxes_and_counts() -> None:
    """Preserve all original candidate IDs and titles."""
    expected = (ROOT / "tests" / "data" / "candidate_contents_e56205f7.md").read_text()
    original = dict(contents_entries(expected)["all"])
    current = contents_entries(MODULE.build(MODULE.BACKLOG.read_text()))["all"]
    assert len(original) == 67
    assert len({code for code, _ in current}) == len(current)
    assert original.items() <= dict(current).items()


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
    import shutil

    shutil.copytree(ROOT / "research" / "candidates", tmp_path / "candidates")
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


def test_audit_record_and_priority_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit records drive priority order; absent records stay visible."""
    research = tmp_path / "research"
    folder = research / "candidates"
    folder.mkdir(parents=True)
    monkeypatch.setattr(MODULE, "BACKLOG", research / "WEB_RESEARCH_CANDIDATES.md")
    entries = []
    for number, priority in enumerate(("low", "high", "medium"), 1):
        (folder / f"example-{number}.md").write_text(
            f"## Candidate audit 2026-12-02\n\n- Type: strategy\n- Priority: {priority}\n"
            f"- Disposition: {'blocked' if priority == 'high' else 'candidate for a test'}\n"
            "- Next action: Check A | B.\n\n"
            "**Evidence.** Detail prose.\n"
        )
        entries.append(
            f"### A{number}. Example {number}\n- [ ] Status: queued\n"
            f"- Full entry: [page](candidates/example-{number}.md)\n"
        )
    (folder / "unaudited.md").write_text("# No audit\n")
    entries.append(
        "### A4. Unaudited\n- [ ] Status: testing\n- Full entry: [page](candidates/unaudited.md)\n"
    )
    result = MODULE.build(card_document("\n".join(entries)))
    assert result.index("[A2.") < result.index("[A3.") < result.index("[A1.") < result.index("[A4.")
    assert "Check A \\| B." in result
    assert "| high | blocked |" in result
    assert "| low | candidate for a test |" in result
    assert "| — | Not yet reviewed | — | — |" in result
    assert "4 candidates:** 3 queued, 1 testing." in result


@pytest.mark.parametrize(
    "body",
    [
        "## Candidate audit bad-date\n",
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n",
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n"
        "- Priority: urgent\n- Disposition: blocked\n- Next action: Fix.\n",
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n"
        "- Priority: high\n- Disposition: blocked\n- Next action: Fix.\n- Type: overlay\n",
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n"
        "- Priority: high\n- Disposition: blocked\n- Next action: Fix.\n continuation\n",
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n"
        "- Priority: high\n- Disposition: blocked\n- Next action: Fix.\n"
        "\n## Candidate audit 2026-12-03\n",
    ],
)
def test_bad_audit_record_names_page(tmp_path: Path, body: str) -> None:
    """Malformed and duplicate audit records fail with the source page."""
    path = tmp_path / "candidate.md"
    path.write_text(body)
    with pytest.raises(ValueError, match="candidate.md"):
        MODULE.read_audit_record(path)


def test_check_reports_stale_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale generated section fails the check command."""
    path = tmp_path / "backlog.md"
    path.write_text(card_document("### 1. Example\n- [ ] Status: untriaged"))
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--check"])
    assert MODULE.main() == 1


def test_duplicate_ids_and_missing_detail_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ambiguous IDs and missing page links are rejected."""
    monkeypatch.setattr(MODULE, "BACKLOG", tmp_path / "backlog.md")
    (tmp_path / "candidates").mkdir()
    (tmp_path / "candidates" / "one.md").write_text("No audit")
    entry = "### A1. One\n- [ ] Status: queued\n- Full entry: [page](candidates/one.md)\n"
    with pytest.raises(ValueError, match="duplicate candidate ID"):
        MODULE.build(card_document(entry + entry))
    with pytest.raises(ValueError, match="Full entry"):
        MODULE.build(card_document(entry + "### A2. Two\n- [ ] Status: queued\n"))


def test_audit_continuation_after_blank_is_rejected(tmp_path: Path) -> None:
    """A blank line cannot hide a continuation of the action."""
    path = tmp_path / "example.md"
    path.write_text(
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n- Priority: high\n"
        "- Disposition: blocked\n- Next action: Fix it.\n\n  Then confirm it.\n"
    )
    with pytest.raises(ValueError, match="example.md"):
        MODULE.read_audit_record(path)


@pytest.mark.parametrize(
    "bad_link",
    [
        "",
        "- Full entry: invalid\n",
        "- Full entry: page](candidates/example.md)\n",
        "- Full entry: [x](candidates/wrong.md)\n",
        "- Full entry: [x](candidates/example.md)\n- Full entry: [x](candidates/example.md)\n",
    ],
)
def test_all_bad_detail_links_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_link: str
) -> None:
    """Every card needs exactly one link to its existing expected page."""
    folder = tmp_path / "candidates"
    folder.mkdir()
    (folder / "example.md").write_text("detail")
    (folder / "wrong.md").write_text("detail")
    monkeypatch.setattr(MODULE, "BACKLOG", tmp_path / "backlog.md")
    text = (
        f"{MODULE.START}\n\nold\n\n{MODULE.END}\n\n"
        f"### A1. Example\n- [ ] Status: queued\n- How it works: Example.\n{bad_link}"
    )
    with pytest.raises(ValueError, match="A1. Example"):
        MODULE.build(text)


def test_numeric_order_status_change_and_marker_in_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sort numeric IDs, keep audits intact on status edits and write marker text safely."""
    folder = tmp_path / "candidates"
    folder.mkdir()
    action = "Check ## How this file gets updated after changes."
    audit = (
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n- Priority: high\n"
        f"- Disposition: blocked\n- Next action: {action}\n"
    )
    for name in ("one.md", "two.md", "ten.md"):
        (folder / name).write_text(audit)
    entries = "".join(
        f"### A{number}. {title}\n- [ ] Status: queued\n- How it works: Example.\n"
        f"- Full entry: [page](candidates/{title.lower()}.md)\n\n"
        for number, title in ((10, "Ten"), (2, "Two"), (1, "One"))
    )
    path = tmp_path / "backlog.md"
    path.write_text(f"{MODULE.START}\n\nold\n\n{MODULE.END}\n\n{entries}")
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    before = {path.name: path.read_bytes() for path in folder.glob("*.md")}
    assert MODULE.main() == 0
    first = path.read_text()
    assert first.index("[A1.") < first.index("[A2.") < first.index("[A10.")
    assert action in first
    assert MODULE.main() == 0
    assert path.read_text() == first
    path.write_text(first.replace("- [ ] Status: queued", "- [ ] Status: testing", 1))
    assert MODULE.main() == 0
    updated = path.read_text()
    assert "| [A10. Ten](#a10-ten) | testing | strategy | high | blocked |" in updated
    assert {path.name: path.read_bytes() for path in folder.glob("*.md")} == before


def test_nonexistent_detail_page_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A correctly named but absent page is an error."""
    monkeypatch.setattr(MODULE, "BACKLOG", tmp_path / "backlog.md")
    text = (
        f"{MODULE.START}\n\nold\n\n{MODULE.END}\n\n"
        "### A1. Example\n- [ ] Status: queued\n- How it works: Example.\n"
        "- Full entry: [page](candidates/example.md)\n"
    )
    with pytest.raises(ValueError, match="A1. Example"):
        MODULE.build(text)


@pytest.mark.parametrize(
    "bad_target", ["candidates/wrong.md", "https://example.com/page.md", "absolute"]
)
def test_all_link_targets_checked_before_any_detail_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_target: str
) -> None:
    """No audit page is opened when any candidate target is invalid."""
    folder = tmp_path / "candidates"
    folder.mkdir()
    (folder / "one.md").write_text("detail")
    (folder / "two.md").write_text("detail")
    (folder / "wrong.md").write_text("detail")
    if bad_target == "absolute":
        bad_target = str(folder / "two.md")
    monkeypatch.setattr(MODULE, "BACKLOG", tmp_path / "backlog.md")

    def fail_on_read(path: Path) -> None:
        raise AssertionError(f"Opened {path} before validating all links")

    monkeypatch.setattr(MODULE, "read_audit_record", fail_on_read)
    text = (
        f"{MODULE.START}\n\nold\n\n{MODULE.END}\n\n"
        "### A1. One\n- [ ] Status: queued\n- How it works: Example.\n"
        "- Full entry: [page](candidates/one.md)\n\n"
        "### A2. Two\n- [ ] Status: queued\n- How it works: Example.\n"
        f"- Full entry: [page]({bad_target})\n"
    )
    with pytest.raises(ValueError, match="A2. Two"):
        MODULE.build(text)


@pytest.mark.parametrize("slashes", range(4))
def test_table_escapes_backslashes_pipes_and_link_brackets(slashes: int) -> None:
    """Every pipe stays inside its cell, even after literal backslashes."""
    text = card_document("### A1. Example ] title\n- [ ] Status: queued")
    page = SYNTHETIC_ROOT / "candidates" / "example-title.md"
    action = "Check " + "\\" * slashes + "| value"
    page.write_text(
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n- Priority: high\n"
        f"- Disposition: blocked\n- Next action: {action}\n"
    )
    row = next(line for line in MODULE.build(text).splitlines() if line.startswith("| [A1."))
    assert "Example \\] title" in row
    assert "Check " + "\\" * (2 * slashes + 1) + "| value" in row


def test_leading_zero_id_rejected() -> None:
    """IDs cannot have ambiguous numeric representations."""
    text = card_document("### A01. Example\n- [ ] Status: queued")
    with pytest.raises(ValueError, match="leading zeroes"):
        MODULE.build(text)


@pytest.mark.parametrize("extra", ["", "\n\n", " \n"])
def test_check_matches_write_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str
) -> None:
    """Check rejects boundary whitespace that write would change."""
    path = tmp_path / "backlog.md"
    path.write_text(card_document("### A1. Example\n- [ ] Status: queued"))
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    assert MODULE.main() == 0
    path.write_text(path.read_text().replace("\n\n" + MODULE.END, "\n" + extra + MODULE.END))
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--check"])
    assert MODULE.main() == 1
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--write"])
    assert MODULE.main() == 0
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", "--check"])
    assert MODULE.main() == 0


def test_link_after_blank_is_not_part_of_card() -> None:
    """Link validation and the card parser agree on blank boundaries."""
    text = card_document("### A1. Example\n- [ ] Status: queued")
    text = text.replace("- Full entry:", "\n- Full entry:")
    assert MODULE.check_idea_files(text, SYNTHETIC_ROOT, require_all=True)
    with pytest.raises(ValueError, match="Full entry"):
        MODULE.build(text)


@pytest.mark.parametrize("date, action", [("2026-02-30", "Fix."), ("2026-12-02", "   ")])
def test_invalid_audit_date_or_empty_action(tmp_path: Path, date: str, action: str) -> None:
    """Reject invalid calendar dates and whitespace-only actions."""
    path = tmp_path / "candidate.md"
    path.write_text(
        f"## Candidate audit {date}\n\n- Type: strategy\n- Priority: high\n"
        f"- Disposition: blocked\n- Next action: {action}\n"
    )
    with pytest.raises(ValueError, match="candidate.md"):
        MODULE.read_audit_record(path)


@pytest.mark.parametrize("flag", ["--check", "--write"])
def test_cli_invalid_audit_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    """Invalid audit records produce an actionable error without a traceback."""
    text = card_document("### A1. Example\n- [ ] Status: queued")
    (tmp_path / "candidates" / "example.md").write_text("## Candidate audit 2026-02-30\n")
    path = tmp_path / "backlog.md"
    path.write_text(text)
    monkeypatch.setattr(MODULE, "BACKLOG", path)
    monkeypatch.setattr(sys, "argv", ["candidate_contents.py", flag])
    assert MODULE.main() == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert (
        captured.err
        == f"{tmp_path}/candidates/example.md: malformed or repeated candidate audit section\n"
    )


def test_cross_prefix_numeric_order() -> None:
    """Sort by prefix then numeric ID, independent of input order."""
    text = card_document(
        "\n\n".join(
            f"### {code}. Example {code}\n- [ ] Status: queued"
            for code in ("B2", "A10", "2", "A2", "10", "B1")
        )
    )
    result = MODULE.build(text)
    positions = [result.index(f"[{code}.") for code in ("2", "10", "A2", "A10", "B1", "B2")]
    assert positions == sorted(positions)


def test_rendered_link_title_and_code_span() -> None:
    """Brackets stay in the link, and code spans retain their literal backslashes."""
    from markdown_it import MarkdownIt

    text = card_document("### A1. Example [ title\n- [ ] Status: queued")
    page = SYNTHETIC_ROOT / "candidates" / "example-title.md"
    page.write_text(
        "## Candidate audit 2026-12-02\n\n- Type: strategy\n- Priority: high\n"
        "- Disposition: blocked\n- Next action: Use `foo\\bar` and `x\\|y`.\n"
    )
    html = MarkdownIt("commonmark").enable("table").render(MODULE.build(text))
    assert '<a href="#a1-example--title">A1. Example [ title</a>' in html
    assert "<code>foo\\bar</code>" in html
    assert "<code>x\\|y</code>" in html


def test_rendered_title_code_span_preserves_brackets() -> None:
    """Brackets within code remain literal, while the whole label stays linked."""
    from markdown_it import MarkdownIt

    text = card_document("### A1. Use `[x]` now\n- [ ] Status: queued")
    html = MarkdownIt("commonmark").enable("table").render(MODULE.build(text))
    assert '<a href="#a1-use-x-now">A1. Use <code>[x]</code> now</a>' in html


def test_rendered_title_code_preserves_title_shortening_characters() -> None:
    """Title shortening must leave literal code content inside its link intact."""
    from markdown_it import MarkdownIt

    text = card_document(
        "### A1. Use `price(x) * y — [z] \\ path` now — queued\n- [ ] Status: queued"
    )
    html = MarkdownIt("commonmark").enable("table").render(MODULE.build(text))
    assert "A1. Use <code>price(x) * y — [z] \\ path</code> now</a>" in html
    assert " — queued</a>" not in html


def test_escaped_backtick_does_not_hide_real_code_span() -> None:
    """Escaped backticks stay literal and do not prevent later title cleanup."""
    from markdown_it import MarkdownIt

    text = card_document(
        "### A1. Quote \\` (method) and use `price(x) * y — z` now — queued\n- [ ] Status: queued"
    )
    html = MarkdownIt("commonmark").enable("table").render(MODULE.build(text))
    assert "A1. Quote ` and use <code>price(x) * y — z</code> now</a>" in html


def test_backtick_after_escaped_backtick_opens_code_span() -> None:
    """An adjacent unescaped backtick starts code after the literal backtick."""
    from markdown_it import MarkdownIt

    text = card_document(
        "### A1. Quote \\``price(x) * y — z` now (method) — queued\n- [ ] Status: queued"
    )
    html = MarkdownIt("commonmark").enable("table").render(MODULE.build(text))
    assert "A1. Quote `<code>price(x) * y — z</code> now</a>" in html
