"""The roadmap and the phase plans share one format, and each page agrees with the others."""

import re
from dataclasses import dataclass
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
ROADMAP = DOCS / "roadmap.md"
PHASES = DOCS / "phases"
STATUS_WORDS = ("Done", "Running", "Waiting", "Planned")
MAIN_FILES = {
    1: "find-ideas.md",
    2: "check-the-data.md",
    3: "fast-screen.md",
    4: "fresh-test.md",
    5: "paper-trade.md",
    6: "real-money.md",
}
HEADING = re.compile(r"^### Phase (\d): (.+) \((Done|Running|Waiting|Planned)\)$")
PLAN_LINK = re.compile(r"\]\((phases/[^)#\s]+)#([^)\s]+)\)")
STATUS_LINE = re.compile(r"^Status: (\w+)\b")
EXEMPT_FROM_STATUS = {"contents", "standing-work"}


@dataclass
class RoadmapPhase:
    """One phase block of the roadmap."""

    number: int
    name: str
    heading_status: str
    rows: list[tuple[str, str, str]]


def slug(heading: str) -> str:
    """Return the GitHub anchor for a heading: lowercase, spaces to hyphens, no punctuation."""
    text = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"\s", "-", text)


def derive_status(statuses: list[str]) -> str:
    """Apply the roadmap's rule for a phase's status from its milestone statuses."""
    if "Running" in statuses:
        return "Running"
    if all(status == "Done" for status in statuses):
        return "Done"
    if all(status in ("Done", "Waiting") for status in statuses):
        return "Waiting"
    return "Planned"


def parse_roadmap() -> list[RoadmapPhase]:
    """Read every phase heading and its milestone table from the roadmap."""
    phases: list[RoadmapPhase] = []
    for line in ROADMAP.read_text().splitlines():
        heading = HEADING.match(line)
        if heading:
            phases.append(
                RoadmapPhase(int(heading.group(1)), heading.group(2), heading.group(3), [])
            )
        elif phases and line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells[0] == "Milestone" or set(cells[0]) <= {"-", " "}:
                continue
            if len(cells) == 3:
                phases[-1].rows.append((cells[0], cells[1], cells[2]))
            else:
                phases[-1].rows.append((cells[0], "MALFORMED", ""))
    assert phases, "no phase heading in the shared form: ### Phase N: Name (Status)"
    return phases


def headings_of(path: Path) -> list[str]:
    """Return the text of every `##` and `###` heading in a file."""
    return [
        line.lstrip("#").strip()
        for line in path.read_text().splitlines()
        if re.match(r"^#{2,3} ", line)
    ]


def sections_of(path: Path) -> list[tuple[str, list[str]]]:
    """Return each `##` section as (slug, its lines after the heading)."""
    sections: list[tuple[str, list[str]]] = []
    for line in path.read_text().splitlines():
        if re.match(r"^## ", line):
            sections.append((slug(line[3:]), []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def status_of(path: Path, section_slug: str) -> str | None:
    """Return the word on a section's `Status:` line, or None when it has no such line."""
    for name, lines in sections_of(path):
        if name == section_slug:
            for line in lines[:6]:
                match = STATUS_LINE.match(line)
                if match:
                    return match.group(1)
    return None


def test_roadmap_has_six_phases() -> None:
    """Phases 1 to 6 each have a heading in the shared form."""
    assert [phase.number for phase in parse_roadmap()] == [1, 2, 3, 4, 5, 6]


def test_every_row_has_one_word_status_and_a_plan_link() -> None:
    """Each milestone row holds one status word and one link into docs/phases."""
    bad = []
    for phase in parse_roadmap():
        if not phase.rows:
            bad.append(f"Phase {phase.number}: no milestone rows")
        for milestone, status, plan in phase.rows:
            if status not in STATUS_WORDS or len(PLAN_LINK.findall(plan)) != 1:
                bad.append(f"Phase {phase.number}: {milestone}")
    assert not bad, f"rows break the shared format: {bad}"


def test_plan_links_resolve_to_a_heading() -> None:
    """Every Plan link lands on a heading that exists in the linked file."""
    bad = []
    for phase in parse_roadmap():
        for milestone, _status, plan in phase.rows:
            for target, anchor in PLAN_LINK.findall(plan):
                path = DOCS / target
                if not path.exists() or anchor not in {slug(h) for h in headings_of(path)}:
                    bad.append(f"Phase {phase.number}: {milestone} -> {target}#{anchor}")
    assert not bad, f"plan links do not resolve: {bad}"


def test_heading_status_follows_the_rule() -> None:
    """A phase heading shows the status the milestone rows imply."""
    bad = [
        f"Phase {phase.number}: heading {phase.heading_status}"
        for phase in parse_roadmap()
        if derive_status([row[1] for row in phase.rows]) != phase.heading_status
    ]
    assert not bad, f"heading disagrees with its rows: {bad}"


def test_phase_file_status_matches_roadmap() -> None:
    """The `Phase status:` line of each main phase file equals the roadmap heading."""
    bad = []
    for phase in parse_roadmap():
        text = (PHASES / MAIN_FILES[phase.number]).read_text()
        match = re.search(r"^Phase status: (\w+)", text, re.MULTILINE)
        if not match or match.group(1) != phase.heading_status:
            bad.append(f"Phase {phase.number}: {match.group(1) if match else 'missing'}")
    assert not bad, f"phase file disagrees with the roadmap: {bad}"


def test_every_section_has_a_status_line() -> None:
    """Each `##` section of a main file opens with a `Status:` line of one status word."""
    bad = []
    for name in MAIN_FILES.values():
        for section, lines in sections_of(PHASES / name):
            if section in EXEMPT_FROM_STATUS:
                continue
            found = [STATUS_LINE.match(line) for line in lines[:6]]
            if not any(m and m.group(1) in STATUS_WORDS for m in found):
                bad.append(f"{name}#{section}")
    assert not bad, f"sections without a status line: {bad}"


def test_contents_table_lists_every_section() -> None:
    """Each main file opens with a Contents table that links its other sections in order."""
    bad = []
    for name in MAIN_FILES.values():
        sections = sections_of(PHASES / name)
        table = dict(sections).get("contents")
        if table is None:
            bad.append(f"{name}: no Contents section")
            continue
        linked = re.findall(r"\]\(#([^)\s]+)\)", "\n".join(table))
        expected = [section for section, _ in sections if section != "contents"]
        if linked != expected:
            bad.append(f"{name}: {linked} != {expected}")
    assert not bad, f"contents table does not match the sections: {bad}"


def test_row_status_matches_its_linked_section() -> None:
    """A roadmap row shows the same status as the `Status:` line of the section it links to."""
    bad = []
    for phase in parse_roadmap():
        for milestone, status, plan in phase.rows:
            for target, anchor in PLAN_LINK.findall(plan):
                found = status_of(DOCS / target, anchor)
                if found != status:
                    bad.append(f"Phase {phase.number}: {milestone}: row {status}, section {found}")
    assert not bad, f"row and section statuses disagree: {bad}"


def test_contents_status_matches_each_section() -> None:
    """A Contents row shows its section's status, and standing work shows none."""
    bad = []
    for name in MAIN_FILES.values():
        path = PHASES / name
        for line in path.read_text().splitlines():
            row = re.match(r"^\| \[[^\]]+\]\(#([^)\s]+)\) \| ([^|]*) \|", line)
            if not row:
                continue
            anchor, shown = row.group(1), row.group(2).strip()
            expected = "" if anchor == "standing-work" else status_of(path, anchor)
            if shown != expected:
                bad.append(f"{name}#{anchor}: shows {shown!r}, section says {expected!r}")
    assert not bad, f"contents statuses disagree: {bad}"


def test_forward_collection_sections_carry_a_status() -> None:
    """The collector milestone file also opens its sections with a status line."""
    bad = [
        section
        for section, _ in sections_of(PHASES / "forward-collection.md")
        if section not in EXEMPT_FROM_STATUS
        and status_of(PHASES / "forward-collection.md", section) not in STATUS_WORDS
    ]
    assert not bad, f"collector sections without a status line: {bad}"


def test_no_dashes_in_roadmap_and_phase_prose() -> None:
    """Prose in the roadmap and phase plans uses no em or en dashes outside code."""
    bad = []
    for path in [ROADMAP, *sorted(PHASES.glob("*.md"))]:
        in_code = False
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.startswith("```"):
                in_code = not in_code
            if not in_code and re.search("[–—]", re.sub(r"`[^`]*`", "", line)):
                bad.append(f"{path.name}:{number}")
    assert not bad, f"dashes found: {bad}"
