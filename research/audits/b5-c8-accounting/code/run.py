"""Driver for the b5-c8-accounting study: run it with --help for the options."""

from __future__ import annotations

import argparse
from pathlib import Path

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_c8_accounting  # noqa: E402  (found on sys.path through bootstrap)


def build_parser() -> argparse.ArgumentParser:
    """The command line: the evaluation window is pinned, never "today"."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default="2023-01-01", help="first evaluation date")
    parser.add_argument("--eval-end", default="2025-12-31", help="last evaluation date")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="scratch results JSON to write; preserve the original evidence",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the study and write its results JSON with a provenance block."""
    args = build_parser().parse_args(argv)
    original = study_dir(__file__) / "_b5_c8_accounting_results.json"
    if args.out.resolve() == original.resolve():
        raise ValueError("Output must be a scratch path, not the original evidence")
    result = b5_c8_accounting.run_study(args.eval_start, args.eval_end)
    payload = {
        "study": "b5-c8-accounting",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "result": result,
        "provenance": binding(ROOT),
    }
    write_json(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
