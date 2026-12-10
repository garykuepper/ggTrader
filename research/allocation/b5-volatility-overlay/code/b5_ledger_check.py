"""Check the prospective B5 capture ledger without modifying it."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from ggTrader.lab.etf_capture import (
    CaptureError,
    _select_matching_revision,
    _verified_blob,
    decision_available_at,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS, _nyse_close
from ggTrader.lab.etf_provider_contract import raw_massive_prices
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from b5_capture_lock import LOCK_TIMEOUT, capture_lock  # noqa: E402
from b5_option_a_pilot import _read_pin_payload  # noqa: E402
from volatility_signal import EASTERN, next_nyse_session, nyse_sessions_between  # noqa: E402

SYMBOLS = ("SPY", "BIL")


class CaptureBusy(TimeoutError):
    """The capture lock stayed busy; carries problems found before waiting for it."""

    def __init__(self, message: str, problems: list[str]) -> None:
        super().__init__(message)
        self.problems = problems


def check_ledger(
    ledger_root: Path,
    pin_file: Path,
    registration: Path,
    repo_root: Path,
    today: date,
    *,
    summary: dict[str, int] | None = None,
) -> list[str]:
    """Return integrity, code hash and completed-session capture problems."""
    problems: list[str] = []
    try:
        registered = json.loads(registration.read_text())
        start = date.fromisoformat(registered["signal_baseline_session"])
        terminal = datetime.fromisoformat(registered["terminal_accounting_cutoff"]).date()
        hashes = registered["provenance"]["code_sha256"]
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
        return [f"Invalid registration: {exc}"]
    held = False
    try:
        with capture_lock(ledger_root):
            held = True
            records = verify_ledger(ledger_root, expected_pin=_read_pin_payload(pin_file))
            blobs = {
                record["record_sha256"]: _verified_blob(ledger_root, record)
                for record in records
                if record["record_kind"] in ("price", "action_coverage", "payable", "receipt")
            }
    except TimeoutError as exc:
        if not held:
            raise CaptureBusy(str(exc), problems) from exc
        return problems + [f"Ledger verification, pin or capture lock failed: {exc}"]
    except (CaptureError, OSError, ValueError, KeyError, TypeError) as exc:
        return problems + [f"Ledger verification, pin or capture lock failed: {exc}"]

    end = min(today - timedelta(days=1), terminal)
    sessions = nyse_sessions_between(start, end) if end >= start else ()
    fallbacks = 0
    for day in sessions:
        evening = datetime.combine(day, time(20, 30), EASTERN)
        fallback = datetime.combine(next_nyse_session(day), time(9), EASTERN)
        morning = datetime.combine(day, time(9), EASTERN)
        by_symbol = {
            symbol: [
                r
                for r in records
                if r["record_kind"] == "price"
                and r["instrument"] == symbol
                and r["source"] == "massive"
                and r["source_id"] == day.isoformat()
            ]
            for symbol in SYMBOLS
        }
        # The replay reads both references at 20:30 only when each has a row by then,
        # otherwise both at the 09:00 fallback, so the cutoff is chosen for the pair.
        pair_by_evening = all(
            rows and any(decision_available_at(r, prospective=True) <= evening for r in rows)
            for rows in by_symbol.values()
        )
        for symbol in SYMBOLS:
            rows = by_symbol[symbol]
            if not rows:
                problems.append(f"Missing {symbol} price for NYSE session {day}")
            else:
                try:
                    first = min(decision_available_at(r, prospective=True) for r in rows)
                    cutoff = (
                        evening
                        if pair_by_evening
                        else max(fallback.astimezone(timezone.utc), first)
                    )
                    selected = _select_matching_revision(rows, cutoff, prospective=True)
                    available = decision_available_at(selected, prospective=True)
                    if first > fallback:
                        problems.append(f"Late {symbol} price for {day}: {first.isoformat()}")
                    elif first > evening:
                        print(f"fallback used: {symbol} {day}")
                        fallbacks += 1
                    if available < _nyse_close(day):
                        raise CaptureError("price evidence precedes the close")
                    row = json.loads(blobs[selected["record_sha256"]])
                    if not isinstance(row, dict):
                        raise CaptureError("price row must be an object")
                    raw_massive_prices(row, session_date=day)
                except (CaptureError, ValueError, KeyError, TypeError, UnicodeError) as exc:
                    problems.append(f"Invalid {symbol} price for {day}: {exc}")
            for stream in ("split", "distribution"):
                ident = f"{stream}:{day}"
                matches = [
                    r
                    for r in records
                    if r["record_kind"] == "action_coverage"
                    and r["instrument"] == symbol
                    and r["source"] == "massive"
                    and r["source_id"] == ident
                    and decision_available_at(r, prospective=True) <= morning
                ]
                if not matches:
                    problems.append(f"morning capture missed: {symbol} {ident}")
                else:
                    try:
                        record = _select_matching_revision(matches, morning, prospective=True)
                        row = json.loads(blobs[record["record_sha256"]])
                        if not isinstance(row, dict):
                            raise ValueError("coverage row must be an object")
                        if (
                            row.get("stream") != stream
                            or row.get("start_date") != str(day)
                            or row.get("end_date") != str(day)
                            or row.get("complete") is not True
                            or not isinstance(row.get("events"), list)
                        ):
                            raise ValueError("invalid coverage")
                    except (CaptureError, ValueError, TypeError, UnicodeError) as exc:
                        problems.append(f"Invalid morning coverage {symbol} {ident}: {exc}")
    receipts = set()
    payables = {}
    for record in records:
        if (
            record["record_kind"] not in ("payable", "receipt")
            or record["instrument"] not in _B5_ISSUERS
            or record["source"] not in ("massive", _B5_ISSUERS[record["instrument"]])
        ):
            continue
        try:
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict):
                raise ValueError("settlement row must be an object")
            key = (record["instrument"], row.get("event_id", record["source_id"]))
            if record["record_kind"] == "receipt":
                receipts.add(key)
            else:
                payables.setdefault(
                    (record["instrument"], record["source"], record["source_id"]), []
                ).append(record)
        except (ValueError, TypeError, UnicodeError) as exc:
            problems.append(f"Invalid settlement evidence: {exc}")
    for revisions in payables.values():
        try:
            record = _select_matching_revision(
                revisions, datetime.max.replace(tzinfo=timezone.utc), prospective=True
            )
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict):
                raise ValueError("settlement row must be an object")
            key = (record["instrument"], row.get("event_id", record["source_id"]))
            if date.fromisoformat(row["pay_date"]) < today and key not in receipts:
                problems.append(f"receipt intake overdue: {key[0]} {key[1]}")
        except (CaptureError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"Invalid payable evidence: {exc}")
    if summary is not None:
        summary["fallbacks"] = fallbacks
    return problems


def main(argv: list[str] | None = None) -> int:
    """Print the check result and return a failure code when problems exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--ledger-pin", type=Path, required=True)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--today", type=date.fromisoformat)
    parser.add_argument("--acknowledged", type=Path)
    args = parser.parse_args(argv)
    registration = (
        args.registration
        or study_dir(__file__) / "_b5_volatility_overlay_prospective_registration.json"
    )
    summary: dict[str, int] = {}
    skipped = False
    try:
        problems = check_ledger(
            args.ledger_root,
            args.ledger_pin,
            registration,
            args.repo_root,
            args.today or datetime.now(EASTERN).date(),
            summary=summary,
        )
    except CaptureBusy as busy:
        problems = busy.problems
        skipped = True
        print(
            f"skipped: capture in progress (lock busy after {LOCK_TIMEOUT:g} s); "
            "the next run will check the ledger"
        )
    acknowledged: set[str] = set()
    if args.acknowledged is not None:
        try:
            values = json.loads(args.acknowledged.read_text())
            if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
                raise ValueError("expected a JSON list of problem strings")
            acknowledged = set(values)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, UnicodeError) as exc:
            problems.append(f"Invalid acknowledgement file: {exc}")
    accepted = 0
    outstanding = 0
    for problem in problems:
        if problem in acknowledged:
            print(f"acknowledged: {problem}")
            accepted += 1
        else:
            print(problem)
            outstanding += 1
    print(
        f"B5 ledger check: {'failed' if outstanding else 'skipped' if skipped else 'healthy'}; "
        f"fallbacks: {summary.get('fallbacks', 0)}; "
        f"acknowledged: {accepted}; problems: {outstanding}"
    )
    return int(bool(outstanding))


if __name__ == "__main__":
    raise SystemExit(main())
