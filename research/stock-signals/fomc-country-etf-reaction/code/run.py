"""Build the country ETF input table from saved evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from events import event_table  # noqa: E402

STUDY = study_dir(__file__)


def main(argv: list[str] | None = None) -> int:
    """Write the event and ETF rows in the pinned historical inventory window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, default=STUDY / "_event_calendar.json")
    parser.add_argument("--eval-start", default="1994-02-04", help="first event date to inventory")
    parser.add_argument("--eval-end", default="2026-10-28", help="last event date to inventory")
    parser.add_argument("--output", type=Path, default=STUDY / "_event_table.csv")
    args = parser.parse_args(argv)

    start = pd.Timestamp(args.eval_start)
    end = pd.Timestamp(args.eval_end)
    if start > end:
        parser.error("--eval-start must be on or before --eval-end")
    table = event_table(args.workbook, args.calendar)
    window = table.loc[table.event_date.between(start, end)]
    window.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
