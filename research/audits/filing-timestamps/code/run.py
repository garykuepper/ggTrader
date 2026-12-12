"""Measure public SEC filing-clock coverage without writing to the database."""

import argparse
from pathlib import Path

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from filing_coverage import FilingCoverage  # noqa: E402
from join_filings import EVAL_END, EVAL_START  # noqa: E402

HELD = Path("/media/thesix/ggTrader-data/market-data/kaggle/explore-2026-11-22")
SUBMISSIONS = HELD / "company-facts-2/submissions.csv"
INSIDER = HELD / "us-sec-insider-trading-dataset-3m-transactions/insider_transactions_us.parquet"


def main(argv: list[str] | None = None) -> int:
    """Read the selected data and write coverage and evidence details to JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default=EVAL_START, help="earliest eligible date")
    parser.add_argument("--eval-end", default=EVAL_END, help="latest eligible date")
    parser.add_argument(
        "--submissions", type=Path, default=SUBMISSIONS, help="held submissions CSV"
    )
    parser.add_argument("--insider-trades", type=Path, default=INSIDER, help="held trades Parquet")
    parser.add_argument("--out", type=Path, help="result JSON (default: study folder)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = study_dir(__file__) / "_filing_coverage.json"
    result = FilingCoverage(args.eval_start, args.eval_end).measure(
        args.submissions, args.insider_trades
    )
    payload = {
        "study": "filing-timestamps",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "result": result,
        "provenance": binding(ROOT),
    }
    write_json(args.out, payload, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
