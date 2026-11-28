"""Validate the registered screen's preconditions."""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ggTrader.utils.study import repo_root

START = "2001-02-01"
END = "2023-12-29"


def git_dirty() -> bool:
    """Return whether tracked files differ from the current commit."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root(__file__),
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


def validate_screen(args: argparse.Namespace) -> None:
    """Refuse changed dates, an existing result, or tracked edits."""
    if (args.eval_start, args.eval_end) != (START, END):
        raise SystemExit("dates differ from registration")
    if args.out.exists():
        raise SystemExit("output already exists")
    if git_dirty():
        raise SystemExit("dirty git tree")


def claim_screen(path: Path) -> None:
    """Create the one-shot claim exclusively."""
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"timestamp": datetime.now(timezone.utc).isoformat()}, handle)
    except FileExistsError as exc:
        raise SystemExit("screen already claimed") from exc


def main() -> None:
    """Reject execution until the scoring driver and regression guard are complete."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--eval-end", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.parse_args()
    raise SystemExit("screen driver is incomplete; no data read and no claim written")


if __name__ == "__main__":
    main()
