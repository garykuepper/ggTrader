"""Driver placeholder for b5-c8-historical-backtests (unified orchestration added in Task 5)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ggTrader.utils.paths import EVAL_END_17, EVAL_START_17
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser with pinned evaluation bounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default=EVAL_START_17, help="first evaluation date")
    parser.add_argument("--eval-end", default=EVAL_END_17, help="last evaluation date")
    parser.add_argument(
        "--out",
        type=Path,
        default=study_dir(__file__) / "_summary.json",
        help="results JSON to write",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments; unified orchestration across datasets is wired in Task 5."""
    build_parser().parse_args(argv)
    raise NotImplementedError("unified b5-c8-historical-backtests driver is implemented in Task 5")


if __name__ == "__main__":
    raise SystemExit(main())
