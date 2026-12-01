"""The candidates contents list must match the entry headings and status lines."""

import importlib.util
import re
from pathlib import Path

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
