"""Driver for the b5-volatility-overlay study: run it with --help for the options."""

from __future__ import annotations

import argparse
import json
import math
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
    """Require explicitly selected mode and evaluation dates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", required=True, help="first evaluation date")
    parser.add_argument("--eval-end", required=True, help="last evaluation date")
    parser.add_argument("--settlement-cutoff", required=True, help="Eastern settlement deadline")
    parser.add_argument(
        "--fixture", action="store_true", help="replay the synthetic Case (h) fixture"
    )
    parser.add_argument("--ledger-root", type=Path, help="offline capture ledger to replay")
    parser.add_argument("--pin-file", type=Path, help="JSON pin for the capture ledger")
    parser.add_argument("--frozen-prefix-file", type=Path, help="JSON pinned 273-close SPY prefix")
    parser.add_argument(
        "--opening-wealth",
        type=float,
        default=b5_volatility_overlay.OPENING_WEALTH,
        help="opening cash per arm",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="results JSON to write (required for capture replay)",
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
    if args.fixture and any(capture_paths):
        parser.error("--fixture cannot be combined with capture arguments")
    if not args.fixture and not all(capture_paths):
        parser.error(
            "provide either --fixture or all three of "
            "--ledger-root, --pin-file and --frozen-prefix-file"
        )
    if not math.isfinite(args.opening_wealth) or args.opening_wealth <= 0:
        parser.error("--opening-wealth must be a positive finite number")
    fixture_out = study_dir(__file__) / "_b5_volatility_overlay_results.json"
    out_path = fixture_out if (args.fixture and args.out is None) else args.out
    if (
        args.fixture
        and out_path.resolve() == fixture_out.resolve()
        and args.opening_wealth != b5_volatility_overlay.OPENING_WEALTH
    ):
        parser.error("custom --opening-wealth in --fixture mode requires a distinct --out path")
    if not args.fixture:
        if args.out is None:
            parser.error("--out is required when replaying capture evidence")
        if args.out.resolve() == fixture_out.resolve():
            parser.error("refusing to overwrite the synthetic Case (h) fixture results JSON")
        if args.out.exists():
            try:
                existing = json.loads(args.out.read_bytes())
            except (OSError, ValueError):
                existing = None
            if (
                isinstance(existing, dict)
                and isinstance(existing.get("result"), dict)
                and isinstance(existing["result"].get("input_provenance"), dict)
                and "fixture" in existing["result"]["input_provenance"]
            ):
                parser.error(
                    "refusing to overwrite synthetic fixture results; pass a distinct --out"
                )
    pin = json.loads(args.pin_file.read_bytes()) if args.pin_file else None
    prefix = _frozen_prefix(args.frozen_prefix_file) if args.frozen_prefix_file else None
    with TemporaryDirectory(prefix="ggt-b5-") as work:
        result = b5_volatility_overlay.run_study(
            Path(work),
            args.eval_start,
            args.eval_end,
            args.settlement_cutoff,
            fixture=args.fixture,
            ledger_root=args.ledger_root,
            pin=pin,
            frozen_prefix=prefix,
            opening_wealth=args.opening_wealth,
        )
    payload = {
        "study": "b5-volatility-overlay",
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "settlement_cutoff": result["settlement_cutoff"],
        "result": result,
        "provenance": binding(ROOT),
    }
    write_json(out_path, payload, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
