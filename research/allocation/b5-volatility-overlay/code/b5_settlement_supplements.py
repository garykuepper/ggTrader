"""Append modeled B5 payout receipts to the prospective capture ledger."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import time
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from ggTrader.lab.etf_capture import (
    CaptureError,
    _verified_blob,
    capture_raw,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from b5_option_a_pilot import _read_pin_payload, write_json  # noqa: E402

LOCK_PATH = (
    Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "ggtrader-b5-capture.lock"
)
LOCK_TIMEOUT = 10.0
EASTERN = ZoneInfo("America/New_York")


@contextmanager
def _capture_lock() -> Iterator[None]:
    """Serialize verification, append, and pin update with the capture timers."""
    with LOCK_PATH.open("a") as lock:
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for capture lock: {LOCK_PATH}") from None
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _rows(root: Path, records: list[dict[str, Any]], kind: str) -> list[tuple[dict, dict]]:
    """Read verified source rows of one kind."""
    return [
        (record, json.loads(_verified_blob(root, record)))
        for record in records
        if record["record_kind"] == kind
        and record["instrument"] in _B5_ISSUERS
        and record["source"] in ("massive", _B5_ISSUERS[record["instrument"]])
    ]


def _modeled_receipt(
    event_id: str,
    actual_date: date,
    observed_per_share: float,
    receipt_id: str,
    revision: str,
    pay_date: date,
) -> dict[str, Any]:
    """Define the pending owner-recommended modeled receipt rule in one place."""
    if actual_date != pay_date:
        raise CaptureError("modeled receipt date must equal payable date")
    return {
        "event_id": event_id,
        "actual_date": actual_date.isoformat(),
        "observed_per_share": observed_per_share,
        "receipt_id": receipt_id,
        "revision": revision,
        "pay_date": pay_date.isoformat(),
        "basis": "modeled_receipt",
    }


def _append_locked(
    ledger_root: Path,
    pin_file: Path,
    *,
    instrument: str,
    event_id: str,
    actual_date: date,
    observed_at: datetime,
    observed_per_share: float,
    receipt_id: str,
    revision: str,
) -> dict[str, Any]:
    """Validate source facts and append while the shared lock is held."""
    if instrument not in _B5_ISSUERS or any(
        not isinstance(x, str) or not x.strip() or x != x.strip()
        for x in (event_id, receipt_id, revision)
    ):
        raise CaptureError("invalid receipt identity")
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise CaptureError("receipt observation must include a timezone")
    if actual_date > observed_at.astimezone(EASTERN).date():
        raise CaptureError("receipt cannot be observed before its actual date")
    if (
        isinstance(observed_per_share, bool)
        or not math.isfinite(observed_per_share)
        or observed_per_share <= 0
    ):
        raise CaptureError("receipt per-share amount must be positive and finite")
    records = verify_ledger(ledger_root, expected_pin=_read_pin_payload(pin_file))
    payables = [
        (rec, row)
        for rec, row in _rows(ledger_root, records, "payable")
        if rec["instrument"] == instrument
        and row.get("event_id", rec["source_id"]) == event_id
        and datetime.fromisoformat(rec["observed_at_utc"]) <= observed_at
    ]
    if not payables:
        raise CaptureError("unknown or unavailable payable event")
    pay_dates = {row.get("pay_date") for _, row in payables}
    if len(pay_dates) != 1:
        raise CaptureError("conflicting payable dates")
    try:
        pay_date = date.fromisoformat(next(iter(pay_dates)))
    except (ValueError, TypeError) as exc:
        raise CaptureError("invalid payable date") from exc
    if actual_date < pay_date:
        raise CaptureError("receipt date precedes payable date")
    distributions = [
        row
        for rec, row in _rows(ledger_root, records, "distribution")
        if rec["instrument"] == instrument
        and rec["source_id"] == event_id
        and rec["source"] == "massive"
        and datetime.fromisoformat(rec["observed_at_utc"]) <= observed_at
    ]
    amounts = {row.get("cash_amount") for row in distributions}
    if len(amounts) != 1 or next(iter(amounts)) != observed_per_share:
        raise CaptureError("receipt amount does not match captured distribution")
    receipts = _rows(ledger_root, records, "receipt")
    if any(
        row.get("receipt_id") == receipt_id
        or (rec["instrument"] == instrument and row.get("event_id", rec["source_id"]) == event_id)
        for rec, row in receipts
    ):
        raise CaptureError("duplicate receipt ID or event")
    row = _modeled_receipt(
        event_id, actual_date, observed_per_share, receipt_id, revision, pay_date
    )
    record = capture_raw(
        ledger_root,
        instrument=instrument,
        record_kind="receipt",
        source=_B5_ISSUERS[instrument],
        source_id=event_id,
        observed_at=observed_at,
        raw=json.dumps(row, sort_keys=True).encode(),
    )
    pin = ledger_pin([*records, record])
    write_json(pin_file, {"ledger_pin": pin, "updated_at": observed_at.isoformat()}, strict=True)
    return pin


def append_b5_receipt(
    ledger_root: Path,
    pin_file: Path,
    *,
    instrument: str,
    event_id: str,
    actual_date: date,
    observed_at: datetime,
    observed_per_share: float,
    receipt_id: str,
    revision: str,
) -> dict[str, Any]:
    """Append a validated modeled receipt and atomically refresh its sidecar pin."""
    with _capture_lock():
        return _append_locked(
            ledger_root,
            pin_file,
            instrument=instrument,
            event_id=event_id,
            actual_date=actual_date,
            observed_at=observed_at,
            observed_per_share=observed_per_share,
            receipt_id=receipt_id,
            revision=revision,
        )


def _candidates(root: Path, records: list[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    """Find captured, due payout events without a receipt."""
    receipts = {
        (r["instrument"], row.get("event_id", r["source_id"]))
        for r, row in _rows(root, records, "receipt")
    }
    distributions = {
        (r["instrument"], r["source_id"]): row
        for r, row in _rows(root, records, "distribution")
        if datetime.fromisoformat(r["observed_at_utc"]) <= now
    }
    candidates = {}
    for rec, row in _rows(root, records, "payable"):
        if datetime.fromisoformat(rec["observed_at_utc"]) > now:
            continue
        ident = row.get("event_id", rec["source_id"])
        key = rec["instrument"], ident
        pay_date = date.fromisoformat(row["pay_date"])
        if key in receipts or pay_date > now.astimezone(EASTERN).date():
            continue
        if key not in distributions:
            raise CaptureError(f"payable has no captured distribution: {key}")
        amount = distributions[key].get("cash_amount")
        candidate = {
            "instrument": key[0],
            "event_id": ident,
            "actual_date": pay_date,
            "observed_at": now,
            "observed_per_share": amount,
            "receipt_id": f"modeled:{key[0]}:{ident}",
            "revision": "modeled-v1",
        }
        if key in candidates and candidates[key] != candidate:
            raise CaptureError(f"conflicting payable dates: {key}")
        candidates[key] = candidate
    return list(candidates.values())


def main(argv: list[str] | None = None) -> int:
    """Run manual receipt intake or propose/append all due modeled receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["receipt"])
    parser.add_argument("--ledger-root", required=True, type=Path)
    parser.add_argument("--ledger-pin", required=True, type=Path)
    parser.add_argument("--auto-from-payable", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--as-of", type=datetime.fromisoformat)
    parser.add_argument("--instrument", choices=tuple(_B5_ISSUERS))
    parser.add_argument("--event-id")
    parser.add_argument("--actual-date", type=date.fromisoformat)
    parser.add_argument("--observed-per-share", type=float)
    parser.add_argument("--receipt-id")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    now = args.as_of or datetime.now(EASTERN)
    if now.tzinfo is None or now.utcoffset() is None:
        parser.error("--as-of must include a timezone")
    with _capture_lock():
        records = verify_ledger(args.ledger_root, expected_pin=_read_pin_payload(args.ledger_pin))
        if args.auto_from_payable:
            candidates = _candidates(args.ledger_root, records, now)
        else:
            fields = (
                args.instrument,
                args.event_id,
                args.actual_date,
                args.observed_per_share,
                args.receipt_id,
                args.revision,
            )
            if any(value is None for value in fields):
                parser.error(
                    "manual receipt requires instrument, event, date, amount, ID and revision"
                )
            candidates = [
                dict(
                    zip(
                        (
                            "instrument",
                            "event_id",
                            "actual_date",
                            "observed_per_share",
                            "receipt_id",
                            "revision",
                        ),
                        fields,
                    ),
                    observed_at=now,
                )
            ]
        for candidate in candidates:
            print(json.dumps(candidate, default=str, sort_keys=True))
            if not args.dry_run:
                _append_locked(args.ledger_root, args.ledger_pin, **candidate)
        if not candidates:
            print("No due receipts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
