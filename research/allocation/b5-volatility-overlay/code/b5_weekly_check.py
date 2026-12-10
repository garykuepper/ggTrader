"""Check the prospective B5 capture ledger without modifying it."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from ggTrader.lab.etf_capture import CaptureError, decision_available_at, verify_ledger
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from b5_option_a_pilot import _read_pin_payload  # noqa: E402
from volatility_signal import EASTERN, next_nyse_session, nyse_sessions_between  # noqa: E402

START = date(2026, 12, 9)
SYMBOLS = ("SPY", "BIL")


def check_ledger(
    ledger_root: Path, pin_file: Path, registration: Path, repo_root: Path, today: date
) -> list[str]:
    """Return integrity, code hash and completed-session capture problems."""
    problems: list[str] = []
    try:
        hashes = json.loads(registration.read_text())["provenance"]["code_sha256"]
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError("empty code hash map")
        for name, expected in hashes.items():
            try:
                actual = hashlib.sha256((repo_root / name).read_bytes()).hexdigest()
            except OSError as exc:
                problems.append(f"Pinned file {name} cannot be read: {exc}")
                continue
            if actual != expected:
                problems.append(f"Pinned file hash changed: {name}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        problems.append(f"Invalid registration: {exc}")

    try:
        records = verify_ledger(ledger_root, expected_pin=_read_pin_payload(pin_file))
    except (CaptureError, OSError, ValueError, KeyError, TypeError) as exc:
        return problems + [f"Ledger verification or pin failed: {exc}"]

    end = today - timedelta(days=1)
    if end < START:
        return problems
    sessions = nyse_sessions_between(START, end)
    prices: dict[tuple[date, str], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("record_kind") != "price" or record.get("instrument") not in SYMBOLS:
            continue
        try:
            day = date.fromisoformat(record["source_id"])
            prices.setdefault((day, record["instrument"]), []).append(record)
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"Invalid price session: {exc}")
    for day in sessions:
        evening = datetime.combine(day, time(20, 30), EASTERN)
        fallback = datetime.combine(next_nyse_session(day), time(9), EASTERN)
        for symbol in SYMBOLS:
            rows = prices.get((day, symbol), [])
            if not rows:
                problems.append(f"Missing {symbol} price for NYSE session {day}")
                continue
            try:
                available = min(decision_available_at(row, prospective=True) for row in rows)
            except (KeyError, TypeError, ValueError) as exc:
                problems.append(f"Invalid {symbol} availability for {day}: {exc}")
                continue
            if available > evening:
                suffix = "after fallback" if available > fallback else "before fallback"
                problems.append(
                    f"Late {symbol} price for {day}: {available.isoformat()} ({suffix})"
                )
    return problems


def main(argv: list[str] | None = None) -> int:
    """Print the check result; exit 1 on any problem so the unit's OnFailure alert fires."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--ledger-pin", type=Path, required=True)
    parser.add_argument(
        "--registration",
        type=Path,
        default=study_dir(__file__) / "_b5_volatility_overlay_prospective_registration.json",
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--today", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    problems = check_ledger(
        args.ledger_root,
        args.ledger_pin,
        args.registration,
        args.repo_root,
        args.today or datetime.now(EASTERN).date(),
    )
    if not problems:
        print("B5 weekly ledger check: healthy")
        return 0
    message = "B5 weekly ledger check failed:\n" + "\n".join(problems)
    print(message)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
