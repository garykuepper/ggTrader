"""Append modeled B5 payout receipts to the prospective capture ledger."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ggTrader.lab.etf_capture import (
    CaptureError,
    _select_matching_revision,
    _verified_blob,
    capture_raw,
    decision_available_at,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from b5_capture_lock import capture_lock  # noqa: E402
from b5_option_a_pilot import _read_pin_payload  # noqa: E402

EASTERN = ZoneInfo("America/New_York")


def _now() -> datetime:
    """Return the current time for receipt observation."""
    return datetime.now(timezone.utc)


def _rows(root: Path, records: list[dict[str, Any]], kind: str) -> list[tuple[dict, dict]]:
    """Read verified source rows of one kind."""
    rows = []
    for record in records:
        if (
            record["record_kind"] != kind
            or record["instrument"] not in _B5_ISSUERS
            or record["source"] not in ("massive", _B5_ISSUERS[record["instrument"]])
        ):
            continue
        try:
            row = json.loads(_verified_blob(root, record))
        except (ValueError, UnicodeError) as exc:
            raise CaptureError(f"invalid {kind} evidence") from exc
        if not isinstance(row, dict):
            raise CaptureError(f"invalid {kind} evidence: expected an object")
        rows.append((record, row))
    return rows


def _eligible_rows(
    root: Path, records: list[dict[str, Any]], kind: str, cutoff: datetime
) -> list[tuple[dict, dict]]:
    """Select the latest available revision for each provider identity."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        if (
            record["record_kind"] != kind
            or record["instrument"] not in _B5_ISSUERS
            or record["source"] not in ("massive", _B5_ISSUERS[record["instrument"]])
            or (kind == "distribution" and record["source"] != "massive")
            or decision_available_at(record, prospective=True) > cutoff
        ):
            continue
        key = record["instrument"], record["source"], record["source_id"]
        groups.setdefault(key, []).append(record)
    selected = [
        _select_matching_revision(rows, cutoff, prospective=True) for rows in groups.values()
    ]
    return _rows(root, selected, kind)


def _pay_date(row: dict[str, Any]) -> date:
    """Parse a captured payable date or fail closed."""
    try:
        return date.fromisoformat(row.get("pay_date"))
    except (TypeError, ValueError) as exc:
        raise CaptureError("invalid payable date") from exc


def _amount(value: Any) -> Decimal:
    """Validate numeric money values before comparing decimal representations."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise CaptureError("invalid receipt amount")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise CaptureError("invalid receipt amount") from exc
    if not amount.is_finite() or amount <= 0:
        raise CaptureError("invalid receipt amount")
    return amount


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
    amount = _amount(observed_per_share)
    if observed_at > _now():
        raise CaptureError("receipt observation is later than the current time")
    records = verify_ledger(ledger_root, expected_pin=_read_pin_payload(pin_file))
    if records and observed_at < max(datetime.fromisoformat(r["observed_at_utc"]) for r in records):
        raise CaptureError("receipt observation predates the latest ledger record")
    payables = [
        (rec, row)
        for rec, row in _eligible_rows(ledger_root, records, "payable", observed_at)
        if rec["instrument"] == instrument and row.get("event_id", rec["source_id"]) == event_id
    ]
    if not payables:
        raise CaptureError("unknown or unavailable payable event")
    pay_dates = {_pay_date(row) for _, row in payables}
    if len(pay_dates) != 1:
        raise CaptureError("conflicting payable dates")
    pay_date = next(iter(pay_dates))
    if actual_date < pay_date:
        raise CaptureError("receipt date precedes payable date")
    distributions = [
        row
        for rec, row in _eligible_rows(ledger_root, records, "distribution", observed_at)
        if rec["instrument"] == instrument and rec["source_id"] == event_id
    ]
    if len(distributions) != 1 or _amount(distributions[0].get("cash_amount")) != amount:
        raise CaptureError("receipt amount does not match captured distribution")
    distribution_date = distributions[0].get("pay_date")
    if distribution_date is not None and _pay_date(distributions[0]) != pay_date:
        raise CaptureError("distribution and payable dates disagree")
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
    write_json(
        pin_file,
        {"ledger_pin": pin, "updated_at": observed_at.astimezone(timezone.utc).isoformat()},
        strict=True,
    )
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
    with capture_lock(ledger_root):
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
        for r, row in _eligible_rows(root, records, "receipt", now)
    }
    distributions = {
        (r["instrument"], r["source_id"]): row
        for r, row in _eligible_rows(root, records, "distribution", now)
    }
    candidates = {}
    for rec, row in _eligible_rows(root, records, "payable", now):
        ident = row.get("event_id", rec["source_id"])
        key = rec["instrument"], ident
        pay_date = _pay_date(row)
        if key in receipts or pay_date > now.astimezone(EASTERN).date():
            continue
        if key not in distributions:
            raise CaptureError(f"payable has no captured distribution: {key}")
        distribution = distributions[key]
        amount = distribution.get("cash_amount")
        _amount(amount)
        if distribution.get("pay_date") is not None and _pay_date(distribution) != pay_date:
            raise CaptureError("distribution and payable dates disagree")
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
    parser.add_argument("--instrument", choices=("SPY", "BIL"))
    parser.add_argument("--event-id")
    parser.add_argument("--actual-date", type=date.fromisoformat)
    parser.add_argument("--observed-per-share", type=float)
    parser.add_argument("--receipt-id")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    if args.as_of and not args.dry_run:
        parser.error("--as-of requires --dry-run")
    if args.auto_from_payable and any(
        value is not None
        for value in (
            args.instrument,
            args.event_id,
            args.actual_date,
            args.observed_per_share,
            args.receipt_id,
            args.revision,
        )
    ):
        parser.error("--auto-from-payable cannot be combined with manual receipt flags")
    now = args.as_of or _now()
    if now.tzinfo is None or now.utcoffset() is None:
        parser.error("--as-of must include a timezone")
    with capture_lock(args.ledger_root):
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
