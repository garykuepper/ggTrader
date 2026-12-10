"""Driver for the b5-volatility-overlay study: run it with --help for the options."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_volatility_overlay  # noqa: E402  (found on sys.path through bootstrap)
from volatility_signal import FrozenCalibrationPrefix  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Require explicitly selected evaluation dates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", required=True, help="first evaluation date")
    parser.add_argument("--eval-end", required=True, help="last evaluation date")
    parser.add_argument("--settlement-cutoff", required=True, help="Eastern settlement deadline")
    parser.add_argument("--ledger-root", type=Path, help="offline capture ledger to replay")
    parser.add_argument("--pin-file", type=Path, help="JSON pin for the capture ledger")
    parser.add_argument("--frozen-prefix-file", type=Path, help="JSON pinned 273-close SPY prefix")
    parser.add_argument(
        "--out",
        type=Path,
        default=study_dir(__file__) / "_b5_volatility_overlay_results.json",
        help="results JSON to write",
    )
    return parser


def _frozen_prefix(path: Path) -> FrozenCalibrationPrefix:
    """Read the dated prefix and its independently supplied digest."""
    data = json.loads(path.read_bytes())
    return FrozenCalibrationPrefix(
        tuple(date.fromisoformat(day) for day in data["sessions"]),
        tuple(data["returns"]),
        data["sha256"],
    )


def main(argv: list[str] | None = None) -> int:
    """Run the study and write its results JSON with a provenance block."""
    parser = build_parser()
    args = parser.parse_args(argv)
    capture_paths = (args.ledger_root, args.pin_file, args.frozen_prefix_file)
    if any(capture_paths) and not all(capture_paths):
        parser.error("--ledger-root, --pin-file and --frozen-prefix-file are required together")
    pin = json.loads(args.pin_file.read_bytes()) if args.pin_file else None
    prefix = _frozen_prefix(args.frozen_prefix_file) if args.frozen_prefix_file else None
    with TemporaryDirectory(prefix="ggt-b5-") as work:
        result = b5_volatility_overlay.run_study(
            Path(work),
            args.eval_start,
            args.eval_end,
            args.settlement_cutoff,
            ledger_root=args.ledger_root,
            pin=pin,
            frozen_prefix=prefix,
        )
    payload = {
        "study": "b5-volatility-overlay",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "settlement_cutoff": result["settlement_cutoff"],
        "result": result,
        "provenance": binding(ROOT),
    }
    write_json(args.out, payload, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
