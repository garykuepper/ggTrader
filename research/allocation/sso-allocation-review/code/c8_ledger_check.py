"""Check the prospective C8 capture ledger without modifying it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pandas_market_calendars import get_calendar

from ggTrader.lab.etf_capture import (
    ACTION_STREAMS,
    CaptureError,
    _select_matching_revision,
    _verified_blob,
    decision_available_at,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _C8_ISSUERS, _nyse_close
from ggTrader.lab.etf_provider_contract import raw_massive_prices
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from c8_capture_lock import LOCK_TIMEOUT, capture_lock  # noqa: E402

EASTERN = ZoneInfo("America/New_York")
SYMBOLS = ("SPY", "SSO")
SESSION_CUTOFF_HMS = (23, 59, 59)
DEPLOY_SUBDIR = Path("deploy") / "c8_capture"
UNIT_SUFFIXES = (".service", ".timer")
AMENDMENTS_FILENAME = "_sso_allocation_prospective_amendments.json"
# The one-shot reminder is removed after use, so its absence is not drift.
ONE_SHOT_UNIT_MARKER = "q4-reminder"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class CaptureBusy(TimeoutError):
    """The capture lock stayed busy; carries problems found before waiting for it."""

    def __init__(self, message: str, problems: list[str]) -> None:
        super().__init__(message)
        self.problems = problems


def _read_pin_payload(path: Path) -> dict[str, Any]:
    """Load and validate an external C8 Option A pin payload from disk."""
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise CaptureError(f"invalid external pin JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise CaptureError("invalid external pin payload")
    pin = payload["ledger_pin"] if "ledger_pin" in payload else payload
    if (
        not isinstance(pin, dict)
        or set(pin.keys()) != {"record_count", "final_record_sha256"}
        or type(pin.get("record_count")) is not int
        or pin["record_count"] < 0
        or not isinstance(pin.get("final_record_sha256"), str)
        or not _SHA256_RE.fullmatch(pin["final_record_sha256"])
    ):
        raise CaptureError("invalid external pin payload")
    return pin


def _nyse_sessions_between(start: date, end: date) -> tuple[date, ...]:
    """Return scheduled NYSE trading sessions within [start, end] inclusive."""
    if end < start:
        return ()
    return tuple(stamp.date() for stamp in get_calendar("NYSE").valid_days(start, end))


def _default_systemd_user_dir() -> Path:
    """Resolve the active user's systemd unit directory."""
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return config_home / "systemd" / "user"


def _load_registration(registration: Path | Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept either a parsed registration dict or a path to the registration JSON."""
    if isinstance(registration, Path):
        loaded = json.loads(registration.read_text())
        if not isinstance(loaded, dict):
            raise ValueError("registration JSON must be an object")
        return loaded
    if isinstance(registration, Mapping):
        return registration
    raise TypeError("registration must be a dict or Path")


def _amended_hashes(registration: Path | Mapping[str, Any]) -> dict[str, set[str]]:
    """Read owner-approved hash amendments that sit beside the registration file.

    An amendment only counts for a file whose registered hash it names, so it cannot
    hide a change to some other version of that file.
    """
    if not isinstance(registration, Path):
        return {}
    path = registration.with_name(AMENDMENTS_FILENAME)
    if not path.exists():
        return {}
    registered = _load_registration(registration)["provenance"]["code_sha256"]
    accepted: dict[str, set[str]] = {}
    for amendment in json.loads(path.read_text())["amendments"]:
        for name, entry in amendment["files"].items():
            if registered.get(name) == entry["registered"]:
                accepted.setdefault(name, set()).add(entry["amended"])
    return accepted


def _check_unit_drift(repo_root: Path, systemd_user_dir: Path) -> list[str]:
    """Compare every deploy/c8_capture unit file byte-for-byte with the live unit."""
    deploy_dir = repo_root / DEPLOY_SUBDIR
    if not deploy_dir.is_dir():
        return [f"Missing deploy unit directory: {DEPLOY_SUBDIR}"]
    unit_files = sorted(
        path
        for path in deploy_dir.iterdir()
        if path.is_file() and path.suffix in UNIT_SUFFIXES and ONE_SHOT_UNIT_MARKER not in path.name
    )
    if not unit_files:
        return [f"No deploy unit files found in {DEPLOY_SUBDIR}"]
    problems: list[str] = []
    for repo_unit in unit_files:
        live_unit = systemd_user_dir / repo_unit.name
        try:
            expected = repo_unit.read_bytes()
        except OSError as exc:
            problems.append(f"Repo unit cannot be read: {repo_unit.name}: {exc}")
            continue
        if not live_unit.exists():
            problems.append(f"Live unit missing: {repo_unit.name}")
            continue
        try:
            actual = live_unit.read_bytes()
        except OSError as exc:
            problems.append(f"Live unit cannot be read: {repo_unit.name}: {exc}")
            continue
        if actual != expected:
            problems.append(f"Live unit differs from repo copy: {repo_unit.name}")
    return problems


def _filter_acknowledged(
    problems: list[str], acknowledged: set[str] | None
) -> tuple[list[str], int]:
    """Print acknowledged problems without failing them and return the remaining ones."""
    if not acknowledged:
        return problems, 0
    outstanding: list[str] = []
    accepted = 0
    for problem in problems:
        if problem in acknowledged:
            print(f"acknowledged: {problem}")
            accepted += 1
        else:
            outstanding.append(problem)
    return outstanding, accepted


def _check_prices_and_coverage(
    records: list[dict[str, Any]],
    blobs: dict[str, bytes],
    sessions: tuple[date, ...],
    *,
    require_action_coverage: bool,
) -> tuple[list[str], dict[tuple[str, str, date], set[str]]]:
    """Verify per-session prices and evening action coverage for SPY and SSO."""
    problems: list[str] = []
    covered_events: dict[tuple[str, str, date], set[str]] = {}
    action_records_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        if (
            record["record_kind"] in ACTION_STREAMS
            and record["instrument"] in SYMBOLS
            and record["source"] == "massive"
        ):
            action_records_by_key.setdefault(
                (record["instrument"], record["record_kind"]), []
            ).append(record)

    for day in sessions:
        session_cutoff = datetime.combine(day, time(*SESSION_CUTOFF_HMS), EASTERN)
        for symbol in SYMBOLS:
            price_rows = [
                r
                for r in records
                if r["record_kind"] == "price"
                and r["instrument"] == symbol
                and r["source"] == "massive"
                and r["source_id"] == day.isoformat()
            ]
            if not price_rows:
                problems.append(f"Missing {symbol} price for NYSE session {day}")
            else:
                try:
                    first = min(decision_available_at(r, prospective=True) for r in price_rows)
                    if first > session_cutoff:
                        problems.append(f"Late {symbol} price for {day}: {first.isoformat()}")
                        cutoff = first.astimezone(timezone.utc)
                    else:
                        cutoff = session_cutoff
                    selected = _select_matching_revision(price_rows, cutoff, prospective=True)
                    available = decision_available_at(selected, prospective=True)
                    if available < _nyse_close(day):
                        raise CaptureError("price evidence precedes the close")
                    row = json.loads(blobs[selected["record_sha256"]])
                    if not isinstance(row, dict):
                        raise CaptureError("price row must be an object")
                    raw_massive_prices(row, session_date=day)
                except (CaptureError, ValueError, KeyError, TypeError, UnicodeError) as exc:
                    problems.append(f"Invalid {symbol} price for {day}: {exc}")

            for stream in ACTION_STREAMS:
                ident = f"{stream}:{day}"
                all_matches = [
                    r
                    for r in records
                    if r["record_kind"] == "action_coverage"
                    and r["instrument"] == symbol
                    and r["source"] == "massive"
                    and r["source_id"] == ident
                ]
                timely = [
                    r
                    for r in all_matches
                    if decision_available_at(r, prospective=True) <= session_cutoff
                ]
                if not timely:
                    if require_action_coverage:
                        if all_matches:
                            problems.append(f"Late evening coverage: {symbol} {ident}")
                        else:
                            problems.append(f"Missing evening coverage: {symbol} {ident}")
                    continue
                try:
                    record = _select_matching_revision(timely, session_cutoff, prospective=True)
                    row = json.loads(blobs[record["record_sha256"]])
                    if not isinstance(row, dict):
                        raise ValueError("coverage row must be an object")
                    events = row.get("events")
                    if (
                        row.get("stream") != stream
                        or row.get("start_date") != str(day)
                        or row.get("end_date") != str(day)
                        or row.get("complete") is not True
                        or not isinstance(events, list)
                        or not all(isinstance(item, str) and item for item in events)
                        or len(set(events)) != len(events)
                    ):
                        raise ValueError("invalid coverage")
                    covered_events[(symbol, stream, day)] = set(events)
                    for event_id in events:
                        event_matches = [
                            r
                            for r in action_records_by_key.get((symbol, stream), [])
                            if decision_available_at(r, prospective=True) <= session_cutoff
                            and _action_event_id(r, blobs) == event_id
                        ]
                        if not event_matches:
                            problems.append(
                                f"Missing covered {stream} record: {symbol} {event_id} ({day})"
                            )
                except (CaptureError, ValueError, TypeError, UnicodeError) as exc:
                    problems.append(f"Invalid evening coverage {symbol} {ident}: {exc}")
    return problems, covered_events


def _action_event_id(record: dict[str, Any], blobs: dict[str, bytes]) -> str:
    """Read an action record's canonical event_id, falling back to source_id."""
    try:
        row = json.loads(blobs[record["record_sha256"]])
        if isinstance(row, dict) and isinstance(row.get("event_id"), str) and row["event_id"]:
            return row["event_id"]
    except (ValueError, TypeError, UnicodeError):
        pass
    return str(record["source_id"])


def _check_uncovered_actions(
    records: list[dict[str, Any]],
    blobs: dict[str, bytes],
    covered_events: dict[tuple[str, str, date], set[str]],
    start: date,
    end: date,
) -> list[str]:
    """Fail if any in-window split or distribution record lacks matching action coverage."""
    problems: list[str] = []
    seen_uncovered: set[tuple[str, str, str, date]] = set()
    for record in records:
        stream = record["record_kind"]
        symbol = record["instrument"]
        if stream not in ACTION_STREAMS or symbol not in SYMBOLS or record["source"] != "massive":
            continue
        try:
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict):
                raise ValueError("action row must be an object")
            event_id = row.get("event_id", record["source_id"])
            if not isinstance(event_id, str) or not event_id:
                raise ValueError("missing event_id")
            date_field = "execution_date" if stream == "split" else "ex_dividend_date"
            day_text = row.get("effective_date") or row.get(date_field)
            if not isinstance(day_text, str):
                raise ValueError(f"missing {date_field}")
            eff_day = date.fromisoformat(day_text)
        except (ValueError, TypeError, UnicodeError) as exc:
            problems.append(f"Invalid {stream} record {symbol} {record['source_id']}: {exc}")
            continue
        if start <= eff_day <= end and event_id not in covered_events.get(
            (symbol, stream, eff_day), set()
        ):
            key = (symbol, stream, event_id, eff_day)
            if key not in seen_uncovered:
                seen_uncovered.add(key)
                problems.append(
                    f"Uncovered {stream} without action coverage: {symbol} {event_id} ({eff_day})"
                )
    return problems


def _check_overdue_receipts(
    records: list[dict[str, Any]], blobs: dict[str, bytes], today: date
) -> list[str]:
    """Flag any captured payout whose payable date has passed without an approved receipt."""
    problems: list[str] = []
    receipts: set[tuple[str, str]] = set()
    payables: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    distributions: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for record in records:
        kind = record["record_kind"]
        instrument = record["instrument"]
        if (
            kind not in ("payable", "receipt", "distribution")
            or instrument not in _C8_ISSUERS
            or record["source"] not in ("massive", _C8_ISSUERS[instrument])
        ):
            continue
        try:
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict):
                raise ValueError("settlement row must be an object")
            key = (instrument, row.get("event_id", record["source_id"]))
            if kind == "receipt":
                receipts.add(key)
            elif kind == "payable":
                payables.setdefault((instrument, record["source"], record["source_id"]), []).append(
                    record
                )
            elif record["source"] == "massive":
                distributions.setdefault(
                    (instrument, record["source"], record["source_id"]), []
                ).append(record)
        except (ValueError, TypeError, UnicodeError) as exc:
            problems.append(f"Invalid settlement evidence: {exc}")

    due_dates: dict[tuple[str, str], date] = {}
    max_utc = datetime.max.replace(tzinfo=timezone.utc)
    for revisions in payables.values():
        try:
            record = _select_matching_revision(revisions, max_utc, prospective=True)
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict):
                raise ValueError("settlement row must be an object")
            key = (record["instrument"], row.get("event_id", record["source_id"]))
            due_dates[key] = date.fromisoformat(row["pay_date"])
        except (CaptureError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"Invalid payable evidence: {exc}")

    for revisions in distributions.values():
        try:
            record = _select_matching_revision(revisions, max_utc, prospective=True)
            row = json.loads(blobs[record["record_sha256"]])
            if not isinstance(row, dict) or not row.get("pay_date"):
                continue
            key = (record["instrument"], row.get("event_id", record["source_id"]))
            due_dates.setdefault(key, date.fromisoformat(row["pay_date"]))
        except (CaptureError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"Invalid distribution payable evidence: {exc}")

    for key, pay_day in sorted(due_dates.items()):
        if pay_day < today and key not in receipts:
            problems.append(f"receipt intake overdue: {key[0]} {key[1]}")
    return problems


def check_ledger(  # noqa: PLR0913
    ledger_root: Path,
    pin_file: Path,
    registration: Path | Mapping[str, Any],
    repo_root: Path,
    today: date,
    *,
    acknowledged: Sequence[str] | None = None,
    systemd_user_dir: Path | None = None,
    require_action_coverage: bool = True,
    summary: dict[str, int] | None = None,
) -> list[str]:
    """Return integrity, code hash, unit drift, and completed-session capture problems."""
    problems: list[str] = []
    try:
        registered = _load_registration(registration)
        start = date.fromisoformat(registered["signal_baseline_session"])
        terminal = datetime.fromisoformat(registered["terminal_accounting_cutoff"]).date()
        hashes = registered["provenance"]["code_sha256"]
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError("empty code hash map")
        amended = _amended_hashes(registration)
        for name, expected in hashes.items():
            try:
                actual = hashlib.sha256((repo_root / name).read_bytes()).hexdigest()
            except OSError as exc:
                problems.append(f"Pinned file {name} cannot be read: {exc}")
                continue
            if actual != expected and actual not in amended.get(name, set()):
                problems.append(f"Pinned file hash changed: {name}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raw_problems = [f"Invalid registration: {exc}"]
        outstanding, accepted = _filter_acknowledged(
            raw_problems, set(acknowledged) if acknowledged is not None else None
        )
        if summary is not None:
            summary["acknowledged"] = accepted
        return outstanding

    unit_dir = systemd_user_dir if systemd_user_dir is not None else _default_systemd_user_dir()
    problems.extend(_check_unit_drift(repo_root, unit_dir))

    held = False
    try:
        with capture_lock(ledger_root):
            held = True
            records = verify_ledger(ledger_root, expected_pin=_read_pin_payload(pin_file))
            blobs = {
                record["record_sha256"]: _verified_blob(ledger_root, record)
                for record in records
                if record["record_kind"]
                in ("price", "action_coverage", "split", "distribution", "payable", "receipt")
            }
    except TimeoutError as exc:
        if not held:
            raise CaptureBusy(str(exc), problems) from exc
        problems.append(f"Ledger verification, pin or capture lock failed: {exc}")
        outstanding, accepted = _filter_acknowledged(
            problems, set(acknowledged) if acknowledged is not None else None
        )
        if summary is not None:
            summary["acknowledged"] = accepted
        return outstanding
    except (CaptureError, OSError, ValueError, KeyError, TypeError) as exc:
        problems.append(f"Ledger verification, pin or capture lock failed: {exc}")
        outstanding, accepted = _filter_acknowledged(
            problems, set(acknowledged) if acknowledged is not None else None
        )
        if summary is not None:
            summary["acknowledged"] = accepted
        return outstanding

    end = min(today - timedelta(days=1), terminal)
    sessions = _nyse_sessions_between(start, end)
    session_problems, covered_events = _check_prices_and_coverage(
        records, blobs, sessions, require_action_coverage=require_action_coverage
    )
    problems.extend(session_problems)
    if end >= start:
        problems.extend(_check_uncovered_actions(records, blobs, covered_events, start, end))
    problems.extend(_check_overdue_receipts(records, blobs, today))

    outstanding, accepted = _filter_acknowledged(
        problems, set(acknowledged) if acknowledged is not None else None
    )
    if summary is not None:
        summary["acknowledged"] = accepted
    return outstanding


def main(argv: list[str] | None = None) -> int:
    """Print the check result and return a failure code when problems exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, required=True)
    parser.add_argument("--ledger-pin", type=Path, required=True)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--today", type=date.fromisoformat)
    parser.add_argument("--acknowledged", type=Path)
    parser.add_argument("--systemd-user-dir", type=Path)
    parser.add_argument(
        "--skip-action-coverage",
        action="store_true",
        help="skip per-session evening action_coverage presence checks",
    )
    args = parser.parse_args(argv)
    registration = (
        args.registration or study_dir(__file__) / "_sso_allocation_prospective_registration.json"
    )
    ack_values: list[str] | None = None
    ack_error: str | None = None
    if args.acknowledged is not None:
        try:
            values = json.loads(args.acknowledged.read_text())
            if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
                raise ValueError("expected a JSON list of problem strings")
            ack_values = values
        except FileNotFoundError:
            ack_values = []
        except (OSError, ValueError, UnicodeError) as exc:
            ack_error = f"Invalid acknowledgement file: {exc}"

    summary: dict[str, int] = {}
    skipped = False
    try:
        outstanding = check_ledger(
            args.ledger_root,
            args.ledger_pin,
            registration,
            args.repo_root,
            args.today or datetime.now(EASTERN).date(),
            acknowledged=ack_values,
            systemd_user_dir=args.systemd_user_dir,
            require_action_coverage=not args.skip_action_coverage,
            summary=summary,
        )
        accepted = summary.get("acknowledged", 0)
    except CaptureBusy as busy:
        skipped = True
        print(
            f"skipped: capture in progress (lock busy after {LOCK_TIMEOUT:g} s); "
            "the next run will check the ledger"
        )
        outstanding, accepted = _filter_acknowledged(
            busy.problems, set(ack_values) if ack_values is not None else None
        )

    if ack_error is not None:
        outstanding.append(ack_error)
    for problem in outstanding:
        print(problem)
    print(
        f"C8 ledger check: {'failed' if outstanding else 'skipped' if skipped else 'healthy'}; "
        f"acknowledged: {accepted}; problems: {len(outstanding)}"
    )
    return int(bool(outstanding))


if __name__ == "__main__":
    raise SystemExit(main())
