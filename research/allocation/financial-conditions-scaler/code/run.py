"""Build the NFCI input table from archived, dated ALFRED CSVs."""

import argparse
from pathlib import Path

from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from vintages import api_vintage_table, weekly_vintage_table  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Describe the archived CSV and FRED JSON inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, help="dated ALFRED CSV folder")
    parser.add_argument("--observations", type=Path, help="FRED output_type=2 JSON")
    parser.add_argument("--vintage-dates", type=Path, help="FRED vintage dates JSON")
    parser.add_argument("--out", type=Path, help="destination CSV (default: study folder)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write numeric readings from the archive to a CSV in release order."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if bool(args.archive_dir) == bool(args.observations) or bool(args.observations) != bool(
        args.vintage_dates
    ):
        parser.error("choose --archive-dir or both --observations and --vintage-dates")
    if args.out is None:
        args.out = study_dir(__file__) / "_nfci_vintage_table.csv"
    table = (
        weekly_vintage_table(args.archive_dir)
        if args.archive_dir
        else api_vintage_table(args.observations, args.vintage_dates)
    )
    if table.empty:
        parser.error(f"no dated ALFRED CSVs in {args.archive_dir}")
    table.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
