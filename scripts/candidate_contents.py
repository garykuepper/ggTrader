"""Build or check the 'Candidates at a glance' list in research/WEB_RESEARCH_CANDIDATES.md."""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKLOG = ROOT / "research" / "WEB_RESEARCH_CANDIDATES.md"
START = "## Candidates at a glance"
END = "## How this file gets updated"
ENTRY = re.compile(r"^### (?:\d+|[A-Z]\d+)\.")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CARD = re.compile(
    r"^- \[([ x])\] Status: "
    r"(resolved, infeasible|infeasible, checked|built, blocked on live data|"
    r"untriaged|queued|testing|resolved|parked)"
    r"( \d{4}-\d{2}-\d{2})?(?:; (.*))?$"
)
MAX_NOTE = 32
INTRO = (
    "Status first, then the candidate. A ticked box means resolved: tested and written up, "
    "or closed. Each link goes to the full entry, where the result is. After you merge a new "
    "entry, run `python scripts/candidate_contents.py --write` to refresh this list."
)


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
        body = [line for line in lines[1:] if line.strip()]
        full_lines = [line for line in body if line.startswith("- Full entry:")]
        if not full_lines and not require_all:
            continue
        if not body or not CARD.fullmatch(body[0]):
            problems.append(f"{lines[0]}: missing card")
        links = re.findall(r"\]\(([^)]+)\)", "\n".join(full_lines))
        expected = (folder / path).resolve()
        if len(full_lines) != 1 or len(links) != 1:
            problems.append(f"{lines[0]}: expected one Full entry link")
        for link in links:
            target = (research / link).resolve()
            linked[target] = linked.get(target, 0) + 1
            if target != expected or not target.is_file():
                problems.append(f"{lines[0]}: invalid idea file {link}")
    for path in folder.glob("*.md"):
        if linked.get(path.resolve(), 0) != 1:
            problems.append(f"{path}: expected one card link")
    return problems


def short_note(status: str | None) -> str:
    """Return a short qualifier from a Status line, or an empty string."""
    if not status:
        return ""
    match = re.match(r"Status: (?:untriaged|parked)[;.,:]?\s*(.*)", status)
    if not match:
        return ""
    rest = match.group(1).strip()
    first = re.split(r"[;.]", rest)[0].strip()
    if not first or len(first) > MAX_NOTE or first.lower().startswith("see"):
        return ""
    return first


def classify(head: str, status: str | None) -> tuple[str, bool, str]:
    """Return (status text, done, note) for one entry heading and its Status line."""
    card = CARD.fullmatch(status or "")
    if card:
        box, label, date, note = card.groups()
        if (box == "x") != (label in ("resolved", "resolved, infeasible")):
            raise ValueError(f"Card checkbox does not match status for {head}")
        note = (note or "").split(";", 1)[0].strip()
        if head.startswith(("6. Form 144 vs. Form 4", "10. DeFi/tokenized-equity 24/7 arbitrage")):
            note = head.rsplit(" — ", 1)[1].strip() if " — " in head else ""
        elif len(note) > MAX_NOTE:
            note = ""
        return f"{label}{date or ''}", box == "x", note
    found = DATE.search(head) or DATE.search(status or "")
    date = found.group(0) if found else ""
    if "RESOLVED" in head or (status and re.match(r"Status: (RESOLVED|resolved|CLOSED)", status)):
        label = "resolved, infeasible" if "INFEASIBLE" in head else "resolved"
        return f"{label} {date}".strip(), True, ""
    if "INFEASIBLE" in head:
        return f"infeasible, checked {date}".strip(", "), False, ""
    if "BUILT, BLOCKED" in head:
        return "built, blocked on live data", False, ""
    # Temporary legacy path until every entry has a card.
    if status and status in ("Status: queued", "Status: testing"):
        return status.removeprefix("Status: "), False, ""
    if status and status.startswith("Status: parked"):
        return "parked", False, short_note(status)
    note = short_note(status)
    plain = re.sub(r"\*\([^)]*\)\*", "", head)
    if not note and " — " in plain:
        tail = plain.rsplit(" — ", 1)[1].strip()
        note = "" if DATE.search(tail) else tail
    return "untriaged", False, note


def clean_title(head: str) -> str:
    """Return a short title: no trailing status, no parentheses, a crypto tag kept."""
    crypto = bool(re.search(r"\(crypto[,)]", head))
    title = re.sub(r"\*\([^)]*\)\*", "", head)
    title = title.split(" — ")[0] if " — " in title else title
    title = re.sub(r"\s*\([^)]*\)", "", title).replace("*", "").strip()
    title = re.sub(r"^(\w+)\. ", r"\1. ", title)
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
    for line in lines:
        if line.startswith("#"):
            anchor = make_slug(line, seen)
            current = None
            first_line = False
            if line.startswith("## 20"):
                items.append(("batch", re.sub(r"^## ", "", line).replace(" — ", ": "), anchor))
            elif ENTRY.match(line):
                current = [re.sub(r"^### ", "", line), anchor, None]
                items.append(("entry", current))
                first_line = True
        elif current is not None and first_line and line.strip():
            first_line = False
            if CARD.fullmatch(line):
                current[2] = line
            elif line.startswith("- [") and "Status:" in line:
                raise ValueError(f"Invalid card status for {current[0]}: {line}")
            elif "Status:" in line:
                current[2] = line[line.index("Status:") :]
        elif current is not None and current[2] is None and "Status:" in line:
            current[2] = line[line.index("Status:") :]
    return items


def build(text: str) -> str:
    """Return the full 'Candidates at a glance' block for the backlog text."""
    lines = text.split("\n")
    kept = lines[: lines.index(START)] + lines[lines.index(END) :]
    rows: list[str] = []
    counts: dict[str, int] = {}
    for item in parse(kept):
        if item[0] == "batch":
            rows += ["", f"**[{short_batch(item[1])}](#{item[2]})**", ""]
            continue
        head, anchor, status = item[1]
        label, done, note = classify(head, status)
        key = label.split(",")[0].split(" 20")[0]
        counts[key] = counts.get(key, 0) + 1
        tail = f" ({note})" if note else ""
        title = clean_title(head)
        rows.append(
            f"- [{'x' if done else ' '}] {label[0].upper() + label[1:]}: [{title}](#{anchor}){tail}"
        )
    total = sum(counts.values())
    order = ["resolved", "queued", "testing", "untriaged", "infeasible", "built", "parked"]
    parts = [f"{counts[k]} {k}" for k in order if k in counts]
    parts += [f"{v} {k}" for k, v in counts.items() if k not in order]
    summary = f"**{total} candidates:** " + ", ".join(parts) + "."
    return "\n".join([START, "", INTRO, "", summary, *rows]) + "\n"


def current_block(text: str) -> str:
    """Return the existing contents block from the backlog text."""
    return text[text.index(START) : text.index(END)].rstrip("\n") + "\n"


def main() -> int:
    """Print, check or rewrite the contents block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the block in the backlog")
    parser.add_argument("--check", action="store_true", help="exit 1 if the block is stale")
    args = parser.parse_args()
    text = BACKLOG.read_text()
    block = build(text)
    if args.write:
        new = text[: text.index(START)] + block + "\n" + text[text.index(END) :]
        BACKLOG.write_text(new)
        return 0
    if args.check:
        return 0 if current_block(text) == block else 1
    sys.stdout.write(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
