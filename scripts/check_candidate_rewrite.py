"""Check that a candidate backlog rewrite retains its original evidence."""

import argparse
import importlib.util
import re
import subprocess
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)
ENTRY = re.compile(r"(?:[A-Z]+)?\d+\.\s")
TOKEN = re.compile(
    r"`[^`\n]+`|https?://[^\s<>)}\]]+|(?<=\]\()[^\s)]+(?=\))|"
    r"(?<![\w])[-+−]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?!\w)"
)
LABEL = re.compile(
    r"(?<!\w)(?:Status:|Evidence status:|Mechanism[.:]|Source\(s\)[.:]|"
    r"Sources?[.:]|Why it's plausible[.:]|Data requirements[.:]|"
    r"How it differs from what's already been tried[.:]|Rule correspondence:|"
    r"Implementation class:|Validation stage:)"
)
STATUS = re.compile(r"(?<!\w)Status:")
NUMBER = re.compile(r"(?<![\w])[-+−]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?!\w)")
NEGATION = re.compile(r"\b(?:not|no|nothing|never|without|none)\b|n['’]t\b", re.IGNORECASE)
BATCH = re.compile(r"^## \d{4}-\d{2}-\d{2}\s+batch\b", re.IGNORECASE)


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
    for paragraph in re.split(r"\n\s*\n", clean):
        lines = paragraph.splitlines()
        passages.extend(line.strip() for line in lines if line.strip().startswith("|"))
        prose = "\n".join(line for line in lines if not line.strip().startswith("|"))
        if batch:
            passages.append(prose)
        if entry and resolved:
            first_label = LABEL.search(prose)
            lead = prose[: first_label.start()] if first_label else prose
            if TOKEN.search(lead):
                passages.append(lead)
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


def idea_link_problems(idea: str, path: Path, anchor: str, research: Path) -> list[str]:
    """Check the backlink and local targets in one idea file."""
    problems = []
    back = re.findall(r"(?m)^Back to .*?\]\(([^)]+)\)", idea)
    if (
        len(back) != 1
        or urlsplit(back[0]).fragment != anchor
        or (path.parent / urlsplit(back[0]).path).resolve()
        != (research / "WEB_RESEARCH_CANDIDATES.md").resolve()
    ):
        problems.append(f"{path}: invalid back link")
    for target in re.findall(r"(?<=\]\()[^\s)]+(?=\))", idea):
        parts = urlsplit(target)
        if not parts.scheme and not parts.netloc and parts.path:
            if not (path.parent / unquote(parts.path)).is_file():
                problems.append(f"{path}: broken link {target}")
    return problems


def check(original: str, new: str, details: dict[str, str] | None = None) -> list[str]:
    """Return preservation problems in the rewritten backlog."""
    old_blocks = blocks(original)
    new_blocks = blocks(new)
    problems = []
    for index, (old, updated) in enumerate(zip_longest(old_blocks, new_blocks)):
        old_heading = old[0] if old else None
        new_heading = updated[0] if updated else None
        if old_heading != new_heading:
            return [f"Heading {index}: old={old_heading!r}, new={new_heading!r}"]
    main_lines = {
        normalized(line)
        for line in new.splitlines()
        if line.strip()
        and not line.startswith("#")
        and not re.match(r"^- (?:\[[ x]\] Status:|Idea:|Evidence:|Data:|Next:|Full entry:)", line)
    }
    for (heading, old_body, entry), (_, new_body, _) in zip(old_blocks, new_blocks, strict=True):
        if entry and details is not None:
            code = re.match(r"^#+\s*((?:[A-Z]+)?\d+)\.", heading).group(1)
            if code not in details:
                problems.append(f"{heading}: missing idea file")
                continue
            detail = re.sub(r"(?m)^# .*$|^Back to .*\n?", "", details[code])
            old_lines = {normalized(line) for line in old_body.splitlines() if line.strip()}
            moved = {normalized(line) for line in detail.splitlines() if line.strip()}
            if old_lines & moved & main_lines:
                problems.append(f"{heading}: moved text remains in main file")
        elif entry:
            detail = re.split(r"^Details\s*$", new_body, maxsplit=1, flags=re.MULTILINE)[-1]
        else:
            detail = new_body
        old_tokens = link_tokens(old_body, ROOT / "research")
        base = (
            ROOT / "research" / "candidates" if entry and details is not None else ROOT / "research"
        )
        details_tokens = link_tokens(detail, base)
        missing = old_tokens - details_tokens
        extra = set(
            NUMBER.findall(re.sub(r"(?m)^- Full entry:.*$", "", new_body) + "\n" + detail)
        ) - set(NUMBER.findall(old_body))
        if missing:
            problems.append(f"{heading}: missing tokens {dict(missing)}")
        if entry and extra:
            problems.append(f"{heading}: new tokens {sorted(extra)}")
        detail_text = normalized(detail)
        if entry and len(NEGATION.findall(detail)) < len(NEGATION.findall(old_body)):
            problems.append(f"{heading}: negation count decreased")
        batch = bool(BATCH.match(heading))
        resolved = bool(
            re.search(r"\b(?:resolved|no-go)\b", heading, re.IGNORECASE)
            or re.search(r"Status:\*\*?\s*resolved\b|Status:\s*resolved\b", old_body, re.IGNORECASE)
        )
        for passage in protected(old_body, entry, batch, resolved):
            if normalized(passage) not in detail_text:
                problems.append(f"{heading}: changed protected passage: {passage[:100]}")
    return problems


def main() -> int:
    """Compare a git revision with a rewritten candidate file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-rev", default="e56205f7")
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--details-dir", type=Path, help="directory containing idea files")
    args = parser.parse_args()
    original = subprocess.run(
        ["git", "show", f"{args.original_rev}:research/WEB_RESEARCH_CANDIDATES.md"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    new = args.new.read_text(encoding="utf-8")
    idea_texts = None
    problems = []
    if args.details_dir is not None:
        spec = importlib.util.spec_from_file_location(
            "candidate_contents", ROOT / "scripts/candidate_contents.py"
        )
        contents = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contents)
        idea_texts = {}
        names: Counter[str] = Counter()
        linked: Counter[Path] = Counter()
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
            full_lines = re.findall(r"(?m)^- Full entry:.*$", body)
            links = re.findall(r"\]\(([^)]+)\)", "\n".join(full_lines))
            if (
                len(full_lines) != 1
                or len(links) != 1
                or (ROOT / "research" / links[0]).resolve() != path.resolve()
            ):
                problems.append(f"{heading}: invalid Full entry link")
            for link in links:
                linked[(ROOT / "research" / link).resolve()] += 1
            if not path.is_file():
                problems.append(f"{heading}: missing idea file {path}")
                continue
            idea = path.read_text(encoding="utf-8")
            idea_texts[code] = idea
            problems.extend(idea_link_problems(idea, path, anchor, ROOT / "research"))
        for path in args.details_dir.glob("*.md"):
            if linked[path.resolve()] != 1:
                problems.append(f"{path}: linked {linked[path.resolve()]} times")
    problems.extend(check(original, new, idea_texts))
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
