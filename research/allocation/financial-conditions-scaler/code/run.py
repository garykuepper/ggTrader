"""Build the NFCI input table from archived, dated ALFRED CSVs."""

import argparse
from pathlib import Path

from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from vintages import weekly_vintage_table  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Write all numeric readings from the archive to a CSV in release order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True, help="dated ALFRED CSV folder")
    parser.add_argument("--out", type=Path, help="destination CSV (default: study folder)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = study_dir(__file__) / "_nfci_vintage_table.csv"
    table = weekly_vintage_table(args.archive_dir)
    if table.empty:
        parser.error(f"no dated ALFRED CSVs in {args.archive_dir}")
    table.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
