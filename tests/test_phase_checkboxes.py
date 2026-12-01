"""Phase plan checkboxes must be ticked exactly when the item's status word is Done."""

import re
from pathlib import Path

PHASES = Path(__file__).resolve().parents[1] / "docs" / "phases"
ITEM = re.compile(r"^(\d+)\. \[( |x)\] (Done|Running|Waiting|Planned|Conditional)\b")
BARE = re.compile(r"^\d+\. (Done|Running|Waiting|Planned|Conditional)\b")


def test_checkbox_matches_status_word() -> None:
    """A box is ticked if and only if its status word is Done."""
    bad = []
    for path in sorted(PHASES.glob("*.md")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            match = ITEM.match(line)
            if match and (match.group(2) == "x") != (match.group(3) == "Done"):
                bad.append(f"{path.name}:{number}")
    assert not bad, f"checkbox and status word disagree: {bad}"


def test_every_status_item_has_a_checkbox() -> None:
    """No status item may be missing its checkbox."""
    bare = [
        f"{path.name}:{number}"
        for path in sorted(PHASES.glob("*.md"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if BARE.match(line)
    ]
    assert not bare, f"items without a checkbox: {bare}"


def test_headlines_stay_short() -> None:
    """The first line of each item stays scannable (the detail goes in bullets below)."""
    long = [
        f"{path.name}:{number}"
        for path in sorted(PHASES.glob("*.md"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if ITEM.match(line) and len(line) > 140
    ]
    assert not long, f"headline too long: {long}"
