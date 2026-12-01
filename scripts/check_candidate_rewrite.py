"""Check that a candidate backlog rewrite retains its original evidence."""

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)
ENTRY = re.compile(r"(?:[A-Z]+)?\d+\.\s")
TOKEN = re.compile(
    r"`[^`\n]+`|https?://[^\s<>)}\]]+|(?<=\]\()[^\s)]+(?=\))|"
    r"(?<![\w])[-+]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?!\w)"
)
LABEL = re.compile(
    r"(?<!\w)(?:Status:|Evidence status:|Mechanism\.|Source\(s\)\.|"
    r"Sources?\.|Rule correspondence:|Data[^\n:.]*[.:]|Implementation[^\n:.]*[.:])"
)
STATUS = re.compile(r"(?<!\w)Status:")
NUMBER = re.compile(r"(?<![\w])[-+]?\d+(?:[.,:/-]\d+)*(?:%|x)?(?!\w)")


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
    """Collapse whitespace for comparisons of wrapped prose."""
    return " ".join(text.split())


def protected(body: str, entry: bool, batch: bool) -> list[str]:
    """Collect passages whose wording or row association must survive."""
    passages = []
    for paragraph in re.split(r"\n\s*\n", body):
        lines = paragraph.splitlines()
        passages.extend(line.strip() for line in lines if line.strip().startswith("|"))
        prose = "\n".join(line for line in lines if not line.strip().startswith("|"))
        if batch or (entry and TOKEN.search(prose)):
            passages.append(normalized(prose))
        for status in STATUS.finditer(prose):
            following = LABEL.search(prose, status.end())
            end = following.start() if following else None
            passages.append(normalized(prose[status.start() : end]))
    return [passage for passage in passages if passage]


def check(original: str, new: str) -> list[str]:
    """Return preservation problems in the rewritten backlog."""
    old_blocks = blocks(original)
    new_blocks = blocks(new)
    problems = []
    if [block[0] for block in old_blocks] != [block[0] for block in new_blocks]:
        problems.append("Headings differ in content, order, or occurrence")
        return problems
    for (heading, old_body, entry), (_, new_body, _) in zip(old_blocks, new_blocks, strict=True):
        details = re.split(r"^Details\s*$", new_body, maxsplit=1, flags=re.MULTILINE)[-1]
        if not entry:
            details = new_body
        old_tokens = Counter(TOKEN.findall(old_body))
        details_tokens = Counter(TOKEN.findall(details))
        missing = old_tokens - details_tokens
        extra = set(NUMBER.findall(new_body)) - set(NUMBER.findall(old_body))
        if missing:
            problems.append(f"{heading}: missing tokens {dict(missing)}")
        if entry and extra:
            problems.append(f"{heading}: new tokens {sorted(extra)}")
        detail_text = normalized(details)
        batch = bool(re.search(r"\bbatch\b", heading, re.IGNORECASE))
        for passage in protected(old_body, entry, batch):
            if normalized(passage) not in detail_text:
                problems.append(f"{heading}: changed protected passage: {passage[:100]}")
    return problems


def main() -> int:
    """Compare a git revision with a rewritten candidate file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-rev", default="e56205f7")
    parser.add_argument("--new", type=Path, required=True)
    args = parser.parse_args()
    original = subprocess.run(
        ["git", "show", f"{args.original_rev}:research/WEB_RESEARCH_CANDIDATES.md"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    problems = check(original, args.new.read_text(encoding="utf-8"))
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
