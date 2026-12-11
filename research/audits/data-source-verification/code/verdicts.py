"""Validate a complete source scoreboard with traceable verdicts."""

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence

ALLOWED_VERDICTS = ("usable now", "usable with a fix", "dead")
_ESTIMATE = re.compile(r"\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?\s+(?:hours?|days?)", re.IGNORECASE)
_PLAIN_LABEL = re.compile(r"\b(?:no[ -]?go|go)\b", re.IGNORECASE)


def validate_verdicts(
    rows: Sequence[Mapping[str, str]], inventory_ids: Collection[str]
) -> list[str]:
    """Verify source coverage, evidence and an actionable fix where required."""
    counts = Counter(row.get("source_id", "").strip() for row in rows)
    problems = [
        f"duplicate source: {source}" for source, count in sorted(counts.items()) if count > 1
    ]
    problems.extend(
        f"missing source: {source}" for source in sorted(set(inventory_ids) - counts.keys())
    )
    problems.extend(
        f"unknown source: {source}" for source in sorted(counts.keys() - set(inventory_ids))
    )
    for row in rows:
        source = row.get("source_id", "").strip()
        verdict = row.get("verdict", "")
        if verdict not in ALLOWED_VERDICTS:
            problems.append(f"{source}: unknown verdict")
        if not row.get("evidence", "").strip():
            problems.append(f"{source}: missing evidence")
        if not row.get("earliest_usable", "").strip():
            problems.append(f"{source}: missing earliest usable date or explanation")
        if verdict == "usable with a fix":
            fix = row.get("fix", "").strip()
            size = row.get("fix_size", "").strip()
            if not fix or re.search(r"[.!?]\s+\S", fix) or not _ESTIMATE.fullmatch(size):
                problems.append(f"{source}: provide one fix and an estimate")
    return problems


def check_plain_labels(text: str) -> list[str]:
    """Return verdict labels that the study has retired."""
    return _PLAIN_LABEL.findall(text)
