"""Append-only file capture primitives for ETF research inputs."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CAPTURE_SCHEMA = 1
INSTRUMENTS = ("SPY", "SSO", "BIL")
PROVISIONAL_INSTRUMENTS = ("BIL",)
_ZERO_HASH = "0" * 64


class CaptureError(ValueError):
    """Raised when a capture violates the research input contract."""


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CaptureError("timestamps must include a timezone")
    return value.astimezone(timezone.utc)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _ensure_manifest(root: Path) -> str:
    manifest = {
        "schema": CAPTURE_SCHEMA,
        "instruments": list(INSTRUMENTS),
        "provisional_instruments": list(PROVISIONAL_INSTRUMENTS),
    }
    digest = hashlib.sha256(_canonical(manifest)).hexdigest()
    path = root / "manifest.json"
    root.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != _canonical({**manifest, "manifest_sha256": digest}) + b"\n":
            raise CaptureError("capture manifest differs from the fixed instrument contract")
    else:
        try:
            with path.open("xb") as stream:
                stream.write(_canonical({**manifest, "manifest_sha256": digest}) + b"\n")
        except FileExistsError:
            return _ensure_manifest(root)
    return digest


def capture_raw(
    root: Path,
    *,
    instrument: str,
    record_kind: str,
    source: str,
    source_id: str,
    observed_at: datetime,
    raw: bytes,
    published_at: datetime | None = None,
) -> dict[str, Any]:
    """Store source bytes by digest and append a hash-chained observation record."""
    if instrument not in INSTRUMENTS:
        raise CaptureError(f"instrument is outside the fixed manifest: {instrument}")
    if not all((record_kind, source, source_id)) or not raw:
        raise CaptureError("record kind, source, source id and non-empty raw bytes are required")
    observed = _utc(observed_at)
    published = _utc(published_at) if published_at else None
    manifest_sha256 = _ensure_manifest(root)
    digest = hashlib.sha256(raw).hexdigest()
    blobs = root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    blob = blobs / digest
    if not blob.exists():
        try:
            with blob.open("xb") as stream:
                stream.write(raw)
        except FileExistsError:
            pass
    if hashlib.sha256(blob.read_bytes()).hexdigest() != digest:
        raise CaptureError(f"raw blob checksum mismatch: {digest}")

    ledger = root / "observations.jsonl"
    previous = _ZERO_HASH
    if ledger.exists():
        previous = verify_ledger(root)[-1]["record_sha256"]
    record: dict[str, Any] = {
        "schema": CAPTURE_SCHEMA,
        "instrument": instrument,
        "record_kind": record_kind,
        "source": source,
        "source_id": source_id,
        "observed_at_utc": observed.isoformat(),
        "published_at_utc": published.isoformat() if published else None,
        "manifest_sha256": manifest_sha256,
        "raw_blob": f"blobs/{digest}",
        "raw_sha256": digest,
        "previous_record_sha256": previous,
    }
    record["record_sha256"] = hashlib.sha256(_canonical(record)).hexdigest()
    with ledger.open("ab") as stream:
        stream.write(_canonical(record) + b"\n")
    return record


def verify_ledger(root: Path) -> list[dict[str, Any]]:
    """Verify raw blobs and record-chain hashes without modifying captured files."""
    ledger = root / "observations.jsonl"
    if not ledger.exists():
        return []
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise CaptureError("capture manifest is missing")
    try:
        manifest_record = json.loads(manifest_path.read_bytes())
    except json.JSONDecodeError as exc:
        raise CaptureError("capture manifest is invalid JSON") from exc
    manifest_hash = manifest_record.pop("manifest_sha256", None)
    expected_manifest = {
        "schema": CAPTURE_SCHEMA,
        "instruments": list(INSTRUMENTS),
        "provisional_instruments": list(PROVISIONAL_INSTRUMENTS),
    }
    if (
        manifest_record != expected_manifest
        or hashlib.sha256(_canonical(manifest_record)).hexdigest() != manifest_hash
    ):
        raise CaptureError("capture manifest identity or checksum mismatch")
    verified: list[dict[str, Any]] = []
    previous = _ZERO_HASH
    for line_number, line in enumerate(ledger.read_bytes().splitlines(), start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CaptureError(f"invalid ledger JSON on line {line_number}") from exc
        record_hash = record.pop("record_sha256", None)
        if record.get("previous_record_sha256") != previous:
            raise CaptureError(f"broken record chain on line {line_number}")
        if record.get("manifest_sha256") != manifest_hash:
            raise CaptureError(f"manifest identity mismatch on line {line_number}")
        if hashlib.sha256(_canonical(record)).hexdigest() != record_hash:
            raise CaptureError(f"record checksum mismatch on line {line_number}")
        blob = root / record["raw_blob"]
        if hashlib.sha256(blob.read_bytes()).hexdigest() != record["raw_sha256"]:
            raise CaptureError(f"raw blob checksum mismatch on line {line_number}")
        record["record_sha256"] = record_hash
        previous = record_hash
        verified.append(record)
    return verified


def validate_action_coverage(
    *,
    expected_instruments: tuple[str, ...],
    covered_instruments: set[str],
    required_records: set[str],
    present_records: set[str],
) -> None:
    """Stop scoring on any uncovered instrument or missing required action record."""
    missing_instruments = set(expected_instruments) - covered_instruments
    missing_records = required_records - present_records
    if missing_instruments or missing_records:
        details = []
        if missing_instruments:
            details.append(f"uncovered instruments: {sorted(missing_instruments)}")
        if missing_records:
            details.append(f"missing required records: {sorted(missing_records)}")
        raise CaptureError("; ".join(details))


def decision_available_at(record: dict[str, Any]) -> datetime:
    """Use source publication time, or conservatively the actual observation time."""
    value = record.get("published_at_utc") or record["observed_at_utc"]
    return _utc(datetime.fromisoformat(value))


def require_as_of(record: dict[str, Any], decision_at: datetime) -> None:
    """Reject an input that was not demonstrably available by the decision cutoff."""
    if decision_available_at(record) > _utc(decision_at):
        raise CaptureError("record was not available by the decision timestamp")


def split_position(
    shares: float, price: float, basis_per_share: float, ratio: float
) -> tuple[float, float, float]:
    """Apply a split as shares per old share while preserving value and aggregate basis."""
    if min(shares, price, basis_per_share, ratio) <= 0 or not all(
        math.isfinite(value) for value in (shares, price, basis_per_share, ratio)
    ):
        raise CaptureError("split inputs must be finite and positive")
    return shares * ratio, price / ratio, basis_per_share / ratio


def total_return_from_raw(prior_close: float, current_close: float, distribution: float) -> float:
    """Compute one-period return from raw prices and an explicit cash distribution."""
    if prior_close <= 0 or current_close < 0 or distribution < 0:
        raise CaptureError("prices and distributions are outside valid bounds")
    return (current_close + distribution) / prior_close - 1.0


def total_return_from_adjusted(prior_adjusted_close: float, current_adjusted_close: float) -> float:
    """Compute total return from already adjusted closes, without adding event cash again."""
    if prior_adjusted_close <= 0 or current_adjusted_close < 0:
        raise CaptureError("adjusted closes are outside valid bounds")
    return current_adjusted_close / prior_adjusted_close - 1.0


def order_quantity(target_dollars: float, known_reference_price: float) -> int:
    """Size whole shares from decision-time information, before any future fill exists."""
    if target_dollars < 0 or known_reference_price <= 0:
        raise CaptureError("target dollars must be non-negative and reference price positive")
    return math.floor(target_dollars / known_reference_price)
