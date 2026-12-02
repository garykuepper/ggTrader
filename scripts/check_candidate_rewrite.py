"""Check that a candidate backlog rewrite retains its original evidence."""

import argparse
import re
import subprocess
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
ENTRY = re.compile(r"(?:[A-Z]+)?\d+\.\s")
TOKEN = re.compile(
    r"`[^`\n]+`|https?://[^\s<>)}\]]+|(?<=\]\()[^\s)]+(?=\))|"
    r"(?<![\w])[-+−]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?:(?=bps?\b)|(?!\w))"
)
LABEL = re.compile(
    r"(?<!\w)(?:Status:|Evidence status:|Mechanism[.:]|Source\(s\)[.:]|"
    r"Sources?[.:]|Why it's plausible[.:]|Data requirements[.:]|"
    r"How it differs from what's already been tried[.:]|Rule correspondence:|"
    r"Implementation class:|Validation stage:)"
)
STATUS = re.compile(r"(?<!\w)Status:")
NUMBER = re.compile(r"(?<![\w])[-+−]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?:(?=bps?\b)|(?!\w))")
NEGATION = re.compile(r"\b(?:not|no|nothing|never|without|none)\b|n['’]t\b", re.IGNORECASE)
EXEMPT_SECTIONS = {"## How this file gets updated", "## Status legend"}
BATCH = re.compile(r"^## \d{4}-\d{2}-\d{2}\s+batch\b", re.IGNORECASE)


def without_separators(text: str) -> str:
    """Remove decorative horizontal-rule lines before comparing documents."""
    return re.sub(r"(?m)^[ \t]*-{3,}[ \t]*(?:\r?\n|$)", "", text)


def blocks(text: str) -> list[tuple[str, str, bool]]:
    """Split at each heading, retaining the introductory block."""
    matches = list(HEADING.finditer(text))
    result = [("", text[: matches[0].start()] if matches else text, False)]
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        title = match.group(2)
        result.append((match.group(0).strip(), text[match.end() : end], bool(ENTRY.match(title))))
    return result


def normalized(text: str) -> str:
    """Normalize whitespace and permitted markup changes."""
    text = text.replace("**", "")
    text = re.sub(r"(?m)^\s*[-*]\s+", "", text)
    text = re.sub(
        r"(?m)^(Mechanism|Source\(s\)|Sources?|Data requirements|Why it's plausible)\.",
        r"\1:",
        text,
    )
    return " ".join(text.split())


def protected(body: str, entry: bool, batch: bool, resolved: bool) -> list[str]:
    """Collect status passages, results, batch introductions and table rows."""
    passages = []
    clean = body.replace("**", "")
    first_paragraph = True
    for paragraph in re.split(r"\n\s*\n", clean):
        lines = paragraph.splitlines()
        passages.extend(line.strip() for line in lines if line.strip().startswith("|"))
        prose = "\n".join(line for line in lines if not line.strip().startswith("|"))
        if batch:
            passages.append(prose)
        if entry and resolved and first_paragraph and prose.strip():
            first_label = LABEL.search(prose)
            lead = prose[: first_label.start()] if first_label else prose
            if TOKEN.search(lead):
                passages.append(lead)
        if prose.strip():
            first_paragraph = False
        for status in STATUS.finditer(prose):
            following = LABEL.search(prose, status.end())
            end = following.start() if following else None
            passages.append(prose[status.start() : end])
    return [normalized(passage) for passage in passages if passage.strip()]


def link_tokens(text: str, base: Path) -> Counter[str]:
    """Resolve local links relative to the document containing them."""
    tokens = Counter(TOKEN.findall(text))
    for target in re.findall(r"(?<=\]\()[^\s)]+(?=\))", text):
        parts = urlsplit(target)
        if parts.scheme or parts.netloc:
            continue
        tokens[target] -= 1
        path = (
            (base / unquote(parts.path)).resolve()
            if parts.path
            else base / "WEB_RESEARCH_CANDIDATES.md"
        )
        tokens[f"{path}#{parts.fragment}"] += 1
    return +tokens


def idea_link_problems(
    idea: str, path: Path, anchor: str, research: Path, backlog: Path | None = None
) -> list[str]:
    """Check the backlink and local targets in one idea file."""
    problems = []
    back = re.findall(r"(?m)^Back to .*?\]\(([^)]+)\)", idea)
    if (
        len(back) != 1
        or urlsplit(back[0]).fragment != anchor
        or (path.parent / urlsplit(back[0]).path).resolve()
        != (backlog or research / "WEB_RESEARCH_CANDIDATES.md").resolve()
    ):
        problems.append(f"{path}: invalid back link")
    for target in re.findall(r"(?<=\]\()[^\s)]+(?=\))", idea):
        parts = urlsplit(target)
        if not parts.scheme and not parts.netloc and parts.path:
            if not (path.parent / unquote(parts.path)).is_file():
                problems.append(f"{path}: broken link {target}")
    return problems


def split_status(body: str) -> tuple[str, list[str]]:
    """Separate original Status passages from the remaining entry body."""
    statuses: list[str] = []
    paragraphs = []
    for paragraph in re.split(r"(\n\s*\n)", body.replace("**", "")):
        parts = []
        cursor = 0
        for status in STATUS.finditer(paragraph):
            if status.start() < cursor:
                continue
            following = LABEL.search(paragraph, status.end())
            end = following.start() if following else len(paragraph)
            parts.append(paragraph[cursor : status.start()])
            statuses.append(paragraph[status.start() : end].strip())
            cursor = end
        parts.append(paragraph[cursor:])
        paragraphs.append("".join(parts))
    return "".join(paragraphs), statuses


def check(
    original: str,
    new: str,
    details: dict[str, str] | None = None,
    research: Path | None = None,
    details_dir: Path | None = None,
) -> list[str]:
    """Return preservation problems in the rewritten backlog."""
    original = without_separators(original)
    new = without_separators(new)
    if details is not None:
        details = {code: without_separators(idea) for code, idea in details.items()}
    old_blocks = blocks(original)
    new_blocks = blocks(new)
    problems = []
    for index, (old, updated) in enumerate(zip_longest(old_blocks, new_blocks)):
        old_heading = old[0] if old else None
        new_heading = updated[0] if updated else None
        if old_heading != new_heading:
            return [f"Heading {index}: old={old_heading!r}, new={new_heading!r}"]
    research = research or ROOT / "research"
    if __package__:
        from scripts.candidate_contents import make_slug
    else:
        from candidate_contents import make_slug
    seen: dict[str, int] = {}
    anchors = {make_slug(line, seen) for line in new.splitlines() if re.match(r"^#{1,6}\s", line)}
    main_text = normalized(
        "\n".join(
            line
            for heading, body, _ in new_blocks
            if heading not in EXEMPT_SECTIONS
            for line in body.splitlines()
            if not line.startswith("#")
            and not re.match(
                r"^- (?:\[[ x]\] Status:|Idea:|How it works:|Evidence:|Data:|Next:|Full entry:)",
                line,
            )
        )
    )
    for index, ((heading, old_body, entry), (_, new_body, _)) in enumerate(
        zip(old_blocks, new_blocks, strict=True)
    ):
        if heading in EXEMPT_SECTIONS:
            continue
        converted = (
            entry and details is not None and bool(re.search(r"(?m)^- Full entry:", new_body))
        )
        comparison_body = old_body
        status_passages: list[str] = []
        protected_text = ""
        if converted:
            comparison_body, status_passages = split_status(old_body)
            code = re.match(r"^#+\s*((?:[A-Z]+)?\d+)\.", heading).group(1)
            if code not in details:
                problems.append(f"{heading}: missing idea file")
                continue
            idea = details[code]
            detail_match = re.search(
                r"(?ms)^## Details\s*\n(.*?)(?=^## Original status\s*$|\Z)", idea
            )
            detail = detail_match.group(1) if detail_match else ""
            status_match = re.search(r"(?ms)^## Original status\s*\n(.*)\Z", idea)
            status_copy = status_match.group(1) if status_match else ""
            if normalized(status_copy) != normalized("\n".join(status_passages)):
                problems.append(f"{heading}: changed original status")
            protected_text = normalized(detail + "\n" + status_copy)
            for anchor in re.findall(
                r"(?<=\]\()\.\./WEB_RESEARCH_CANDIDATES\.md#([^)]*)\)",
                detail + "\n" + status_copy,
            ):
                if unquote(anchor) not in anchors:
                    problems.append(f"{heading}: invalid backlog anchor {anchor}")
            card_status = re.search(r"(?m)^- \[[ x]\] Status:[^\n]*", new_body)
            if card_status:
                dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", card_status.group()))
                allowed_dates = set(
                    re.findall(
                        r"\b\d{4}-\d{2}-\d{2}\b", heading + "\n" + "\n".join(status_passages)
                    )
                )
                if dates - allowed_dates:
                    problems.append(f"{heading}: card status has an unsupported date")
            allowed = re.compile(
                r"^- (?:\[[ x]\] Status:|Idea:|How it works:|Evidence:|Data:|Next:|Full entry:)"
            )
            if any(line.strip() and not allowed.match(line) for line in new_body.splitlines()):
                problems.append(f"{heading}: non-card text remains in entry")
            other_original = normalized(
                "\n".join(
                    body
                    for i, (title, body, _) in enumerate(old_blocks)
                    if i != index and title not in EXEMPT_SECTIONS
                )
            )
            moved = (normalized(line) for line in detail.splitlines() if not line.startswith("#"))
            if any(
                len(line) >= 20
                and any(c.isalpha() for c in line)
                and line in main_text
                and line not in other_original
                for line in moved
            ):
                problems.append(f"{heading}: moved text remains in main file")
        elif entry:
            detail = re.split(r"^Details\s*$", new_body, maxsplit=1, flags=re.MULTILINE)[-1]
        else:
            detail = new_body
        old_tokens = link_tokens(comparison_body, research)
        base = (details_dir or research / "candidates") if converted else research
        details_tokens = link_tokens(detail, base)
        missing = old_tokens - details_tokens
        number_detail = (
            re.sub(r"(?<=\]\()\.\./WEB_RESEARCH_CANDIDATES\.md#[^)]*", "", detail)
            if converted
            else detail
        )
        extra = set(
            NUMBER.findall(re.sub(r"(?m)^- Full entry:.*$", "", new_body) + "\n" + number_detail)
        ) - set(NUMBER.findall(heading + "\n" + old_body))
        if missing:
            problems.append(f"{heading}: missing tokens {dict(missing)}")
        if entry and extra:
            problems.append(f"{heading}: new tokens {sorted(extra)}")
        detail_text = normalized(detail)
        if len(NEGATION.findall(detail)) < len(NEGATION.findall(comparison_body)):
            problems.append(f"{heading}: negation count decreased")
        batch = bool(BATCH.match(heading))
        resolved = bool(
            re.search(r"\b(?:resolved|no-go)\b", heading, re.IGNORECASE)
            or re.search(r"Status:\*\*?\s*resolved\b|Status:\s*resolved\b", old_body, re.IGNORECASE)
        )
        for passage in protected(old_body, entry, batch, resolved):
            if normalized(passage) not in (protected_text if converted else detail_text):
                problems.append(f"{heading}: changed protected passage: {passage[:100]}")
    return problems


def main() -> int:
    """Compare a git revision with a rewritten candidate file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-rev", default="e56205f7")
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--details-dir", type=Path, help="directory containing idea files")
    parser.add_argument(
        "--require-all", action="store_true", help="require every entry to be converted"
    )
    args = parser.parse_args()
    if __package__:
        from scripts import candidate_contents as contents
    else:
        import candidate_contents as contents

    original = subprocess.run(
        ["git", "show", f"{args.original_rev}:research/WEB_RESEARCH_CANDIDATES.md"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    new = without_separators(args.new.read_text(encoding="utf-8"))
    idea_texts = None
    problems = []
    if args.details_dir is not None:
        idea_texts = {}
        names: Counter[str] = Counter()
        problems.extend(
            contents.check_idea_files(
                new, args.new.resolve().parent, args.details_dir, args.require_all
            )
        )
        seen: dict[str, int] = {}
        anchors = []
        for line in new.splitlines():
            if re.match(r"^#{1,6}\s", line):
                anchor = contents.make_slug(line, seen)
                if HEADING.fullmatch(line):
                    anchors.append(anchor)
        anchor_iter = iter(anchors)
        for heading, body, entry in blocks(new):
            anchor = next(anchor_iter) if heading else ""
            if not entry:
                continue
            code = re.match(r"^#+\s*((?:[A-Z]+)?\d+)\.", heading).group(1)
            name = contents.idea_file_name(heading)
            names[name] += 1
            path = Path(name)
            if names[name] > 1:
                path = path.with_stem(f"{path.stem}-{names[name]}")
            path = args.details_dir / path
            if not re.search(r"(?m)^- Full entry:", body) or not path.is_file():
                continue
            idea = path.read_text(encoding="utf-8")
            idea_texts[code] = idea
            problems.extend(
                idea_link_problems(idea, path, anchor, args.new.resolve().parent, args.new)
            )
    check_problems = check(original, new, idea_texts, args.new.resolve().parent, args.details_dir)
    if args.details_dir is not None:
        check_problems = [
            problem for problem in check_problems if not problem.endswith("missing idea file")
        ]
    problems.extend(check_problems)
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
