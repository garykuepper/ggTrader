"""Build or check the 'Candidates at a glance' list in research/WEB_RESEARCH_CANDIDATES.md."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKLOG = ROOT / "research" / "WEB_RESEARCH_CANDIDATES.md"
START = "## Candidates at a glance"
END = "## How this file gets updated"
ENTRY = re.compile(r"^### (?:\d+|[A-Z]\d+)\.")
FULL_ENTRY = re.compile(r"^- Full entry: \[[^\]\n]+\]\(([^()\s]+)\)$")
CARD = re.compile(
    r"^- \[([ x])\] Status: "
    r"(resolved, infeasible|infeasible, checked|built, blocked on live data|"
    r"untriaged|queued|testing|resolved|parked)"
    r"( \d{4}-\d{2}-\d{2})?(?:; (.*))?$"
)
MAX_NOTE = 32
BACKTICK_RUN = re.compile(r"`+")
CODE_SPAN = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)")


def code_spans(text: str) -> list[re.Match[str]]:
    """Find code spans, ignoring opening backticks escaped by an odd number of slashes."""
    matches: list[re.Match[str]] = []
    position = 0
    while run := BACKTICK_RUN.search(text, position):
        start = run.start()
        preceding = start - len(text[:start].rstrip("\\"))
        # An escape consumes one backtick and leaves the rest of the run available.
        start += preceding % 2
        if start < run.end() and (match := CODE_SPAN.match(text, start)):
            matches.append(match)
            position = match.end()
        else:
            position = run.end()
    return matches


def make_slug(heading: str, seen: dict[str, int]) -> str:
    """Return the GitHub anchor for a heading, numbering repeats as GitHub does."""
    text = re.sub(r"^#+\s*", "", heading).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE).replace(" ", "-")
    count = seen.get(text, 0)
    seen[text] = count + 1
    return text if count == 0 else f"{text}-{count}"


def idea_file_name(heading: str) -> str:
    """Return the base filename, retaining accented letters."""
    title = re.sub(r"^#+\s*", "", heading).split(" — ", 1)[0]
    title = re.sub(r"^(?:[A-Z]+)?\d+\.\s*", "", title)
    name = re.sub(r"[\W_]+", "-", title.lower()).strip("-")
    if not name:
        raise ValueError(f"Entry title has no letters or digits: {heading}")
    return name + ".md"


def check_idea_files(
    text: str, research: Path, details_dir: Path | None = None, require_all: bool = False
) -> list[str]:
    """Check card links, unique filenames and orphan idea files."""
    problems: list[str] = []
    names: dict[str, int] = {}
    linked: dict[Path, int] = {}
    folder = details_dir if details_dir is not None else research / "candidates"
    sections = re.split(r"(?m)(?=^#{1,6} )", text)
    for section in sections:
        lines = section.splitlines()
        if not lines or not ENTRY.match(lines[0]):
            continue
        name = idea_file_name(lines[0])
        names[name] = names.get(name, 0) + 1
        path = Path(name)
        if names[name] > 1:
            path = path.with_stem(f"{path.stem}-{names[name]}")
        body = lines[1:]
        while body and not body[0].strip():
            body.pop(0)
        body = re.split(r"\n[ \t]*\n", "\n".join(body), maxsplit=1)[0].splitlines()
        full_lines = [line for line in body if line.startswith("- Full entry:")]
        if not full_lines and not require_all:
            continue
        if not body or not CARD.fullmatch(body[0]):
            problems.append(f"{lines[0]}: missing card")
        match = FULL_ENTRY.fullmatch(full_lines[0]) if len(full_lines) == 1 else None
        expected = (folder / path).resolve()
        if not match:
            problems.append(f"{lines[0]}: expected one Full entry link")
            continue
        link = match.group(1)
        target = (research / link).resolve()
        linked[target] = linked.get(target, 0) + 1
        if Path(link).is_absolute() or "://" in link or target != expected or not target.is_file():
            problems.append(f"{lines[0]}: invalid idea file {link}")
    for path in folder.glob("*.md"):
        if linked.get(path.resolve(), 0) != 1:
            problems.append(f"{path}: expected one card link")
    return problems


def classify(head: str, status: str | None) -> tuple[str, bool, str]:
    """Return the status text, checkbox state and note from the required card."""
    card = CARD.fullmatch(status or "")
    if not card:
        raise ValueError(f"Missing or invalid card status for {head}")
    box, label, date, note = card.groups()
    if (box == "x") != (label in ("resolved", "resolved, infeasible")):
        raise ValueError(f"Card checkbox does not match status for {head}")
    note = (note or "").split(";", 1)[0].strip()
    if head.startswith(("6. Form 144 vs. Form 4", "10. DeFi/tokenized-equity 24/7 arbitrage")):
        note = head.rsplit(" — ", 1)[1].strip() if " — " in head else ""
    elif len(note) > MAX_NOTE:
        note = ""
    return f"{label}{date or ''}", box == "x", note


def clean_title(head: str) -> str:
    """Return a short title: no trailing status, no parentheses, a crypto tag kept."""
    spans: list[str] = []

    def mask_span(match: re.Match[str]) -> str:
        spans.append(match.group())
        return f"\x00{len(spans) - 1}\x00"

    title = head
    for match in reversed(code_spans(head)):
        title = title[: match.start()] + mask_span(match) + title[match.end() :]
    crypto = bool(re.search(r"\(crypto[,)]", title))
    title = re.sub(r"\*\([^)]*\)\*", "", title)
    title = title.split(" — ")[0] if " — " in title else title
    title = re.sub(r"\s*\([^)]*\)", "", title).replace("*", "").strip()
    title = re.sub(r"^(\w+)\. ", r"\1. ", title)
    title = re.sub(r"\x00(\d+)\x00", lambda match: spans[int(match.group(1))], title)
    return f"{title} (crypto)" if crypto else title


def short_batch(title: str) -> str:
    """Return a batch label without its trailing parenthetical."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", title)


def parse(lines: list[str]) -> list[tuple]:
    """Return ('batch', title, anchor) and ('entry', heading, anchor, status) tuples."""
    seen: dict[str, int] = {}
    items: list[tuple] = []
    current: list | None = None
    first_line = False
    how_seen = False
    card_open = False
    for line in lines:
        if line.startswith("#"):
            if current is not None and current[2] is not None and not how_seen:
                raise ValueError(f"{current[0]}: missing How it works line")
            how_seen = False
            card_open = False
            anchor = make_slug(line, seen)
            current = None
            first_line = False
            if line.startswith("## 20"):
                items.append(("batch", re.sub(r"^## ", "", line).replace(" — ", ": "), anchor))
            elif ENTRY.match(line):
                current = [re.sub(r"^### ", "", line), anchor, None, None]
                items.append(("entry", current))
                first_line = True
        elif current is not None and first_line and line.strip():
            first_line = False
            if CARD.fullmatch(line):
                current[2] = line
                card_open = True
            elif line.startswith("- [") and "Status:" in line:
                raise ValueError(f"Invalid card status for {current[0]}: {line}")
            else:
                raise ValueError(f"Missing or invalid card status for {current[0]}")
        elif current is not None and card_open:
            if not line.strip():
                card_open = False
            elif line.startswith("- Full entry:"):
                match = FULL_ENTRY.fullmatch(line)
                if match:
                    current[3] = match.group(1)
            elif line.startswith("- How it works:"):
                how_seen = bool(line.removeprefix("- How it works:").strip())
    if current is not None and current[2] is not None and not how_seen:
        raise ValueError(f"{current[0]}: missing How it works line")
    return items


def read_audit_record(path: Path) -> dict[str, str] | None:
    """Read the ordered fields from a candidate's audit section."""
    text = path.read_text()
    headings = list(re.finditer(r"(?m)^## Candidate audit[^\n]*$", text))
    if not headings:
        return None

    def invalid() -> ValueError:
        return ValueError(f"{path}: malformed or repeated candidate audit section")

    if len(headings) != 1:
        raise invalid()
    heading = headings[0]
    match = re.fullmatch(r"## Candidate audit (\d{4}-\d{2}-\d{2})", heading.group())
    if not match:
        raise invalid()
    try:
        date.fromisoformat(match.group(1))
    except ValueError as exc:
        raise invalid() from exc
    section = re.split(r"(?m)^## ", text[heading.end() :], maxsplit=1)[0]
    lines = section.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    record: dict[str, str] = {}
    for name in ("Type", "Priority", "Disposition", "Next action"):
        if not lines or not lines[0].startswith(f"- {name}: "):
            raise invalid()
        value = lines.pop(0).removeprefix(f"- {name}: ").strip()
        if not value:
            raise invalid()
        record[name] = value
    if lines and lines[0].strip():
        raise invalid()
    first_prose = next((line for line in lines if line.strip()), "")
    if first_prose.startswith((" ", "\t")):
        raise invalid()
    if any(re.match(r"^- (?:Type|Priority|Disposition|Next action):", line) for line in lines):
        raise invalid()
    allowed = {
        "Type": {"strategy", "overlay", "method"},
        "Priority": {"high", "medium", "low"},
        "Disposition": {
            "candidate for a test",
            "needs investigation",
            "blocked",
            "retain existing conclusion",
            "method to apply elsewhere",
        },
    }
    if any(record[name] not in values for name, values in allowed.items()):
        raise invalid()
    return record


def build(text: str) -> str:
    """Return the generated candidate priority table and status counts."""
    start, end = block_bounds(text)
    kept = (text[:start] + text[end:]).split("\n")
    rows: list[tuple[tuple[int, str, int], str]] = []
    counts: dict[str, int] = {}
    items = parse(kept)
    ids: set[str] = set()
    for item in items:
        if item[0] != "entry":
            continue
        head, _, status, _ = item[1]
        identifier = head.split(".", 1)[0]
        if re.fullmatch(r"[A-Z]?0\d+", identifier):
            raise ValueError(f"{head}: candidate ID has leading zeroes")
        if identifier in ids:
            raise ValueError(f"{head}: duplicate candidate ID {identifier}")
        ids.add(identifier)
        classify(head, status)
    problems = check_idea_files("\n".join(kept), BACKLOG.parent, require_all=True)
    if problems:
        raise ValueError(problems[0])
    for item in items:
        if item[0] != "entry":
            continue
        head, anchor, status, link = item[1]
        if not link:
            raise ValueError(f"{head}: missing Full entry link")
        label, _, _ = classify(head, status)
        key = label.split(",")[0].split(" 20")[0]
        counts[key] = counts.get(key, 0) + 1
        try:
            record = read_audit_record(BACKLOG.parent / link) if link else None
        except OSError as exc:
            raise ValueError(f"{head}: cannot read detail page {link}") from exc
        record = record or {}
        priority = record.get("Priority", "Not yet reviewed")
        candidate_id = re.match(r"([A-Z]?)(\d+)", head)
        assert candidate_id is not None
        rank = {"high": 0, "medium": 1, "low": 2, "Not yet reviewed": 3}[priority]

        def escape(value: str, *, title: bool = False) -> str:
            def escape_text(part: str) -> str:
                def escape_slashes(match: re.Match[str]) -> str:
                    text = match.group()
                    count = len(text.rstrip("`"))
                    escaped_tick = text.endswith("`") and count % 2 == 1
                    return "\\" * (2 * count - escaped_tick) + ("`" if text.endswith("`") else "")

                part = re.sub(r"\\+`?", escape_slashes, part)
                return part.replace("[", "\\[").replace("]", "\\]") if title else part

            parts = []
            position = 0
            for match in code_spans(value):
                parts.extend((escape_text(value[position : match.start()]), match.group()))
                position = match.end()
            parts.append(escape_text(value[position:]))
            value = "".join(parts)
            return value.replace("|", "\\|")

        title = escape(clean_title(head), title=True)
        fields = [
            label,
            record.get("Type", "—"),
            priority,
            record.get("Disposition", "—"),
            record.get("Next action", "—"),
        ]
        row = f"| [{title}](#{anchor}) | " + " | ".join(map(escape, fields)) + " |"
        rows.append(((rank, candidate_id.group(1), int(candidate_id.group(2))), row))
    total = sum(counts.values())
    order = ["resolved", "queued", "testing", "untriaged", "infeasible", "built", "parked"]
    parts = [f"{counts[k]} {k}" for k in order if k in counts]
    parts += [f"{v} {k}" for k, v in counts.items() if k not in order]
    summary = f"**{total} candidates:** " + ", ".join(parts) + "."
    intro = (
        "Candidates are ordered by audit priority, then ID. Each link opens its card and "
        "full entry. Run `python scripts/candidate_contents.py --write` after changes."
    )
    header = "| Candidate | Current status | Type | Priority | Audit disposition | Next action |"
    return (
        "\n".join(
            [
                START,
                "",
                intro,
                "",
                summary,
                "",
                header,
                "| --- | --- | --- | --- | --- | --- |",
                *(row for _, row in sorted(rows)),
            ]
        )
        + "\n"
    )


def block_bounds(text: str) -> tuple[int, int]:
    """Locate the generated section using complete heading lines."""
    start = re.search(r"(?m)^" + re.escape(START) + r"$", text)
    end = re.search(r"(?m)^" + re.escape(END) + r"$", text)
    if not start or not end or start.start() >= end.start():
        raise ValueError("Missing or misplaced candidate contents markers")
    return start.start(), end.start()


def current_block(text: str) -> str:
    """Return the existing contents block from the backlog text."""
    start, end = block_bounds(text)
    return text[start:end].removesuffix("\n")


def main() -> int:
    """Print, check or rewrite the contents block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the block in the backlog")
    parser.add_argument("--check", action="store_true", help="exit 1 if the block is stale")
    args = parser.parse_args()
    text = BACKLOG.read_text()
    try:
        block = build(text)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.write:
        start, end = block_bounds(text)
        new = text[:start] + block + "\n" + text[end:]
        BACKLOG.write_text(new)
        return 0
    if args.check:
        return 0 if current_block(text) == block else 1
    sys.stdout.write(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
