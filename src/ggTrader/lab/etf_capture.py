"""Append-only file capture primitives for ETF research inputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

CAPTURE_SCHEMA = 1
INSTRUMENTS = ("SPY", "SSO", "BIL")
PROVISIONAL_INSTRUMENTS = ("BIL",)
ACTION_STREAMS = ("split", "distribution")
_ZERO_HASH = "0" * 64


class CaptureError(ValueError):
    """Raised when a capture violates the research input contract."""


@dataclass(frozen=True)
class PublishedRevision:
    """Publication timestamp tied to the digest of one exact source revision."""

    published_at: datetime
    raw_sha256: str


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CaptureError("timestamps must include a timezone")
    return value.astimezone(timezone.utc)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _manifest_payload() -> dict[str, Any]:
    return {
        "schema": CAPTURE_SCHEMA,
        "instruments": list(INSTRUMENTS),
        "provisional_instruments": list(PROVISIONAL_INSTRUMENTS),
    }


def _ensure_manifest(root: Path) -> str:
    manifest = _manifest_payload()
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


def _recover_interrupted_append(root: Path) -> None:
    """Quarantine an incomplete final write before a later append."""
    ledger = root / "observations.jsonl"
    if not ledger.exists():
        return
    payload = ledger.read_bytes()
    if not payload or payload.endswith(b"\n"):
        return
    fragment_start = payload.rfind(b"\n") + 1
    fragment = payload[fragment_start:]
    if not fragment:
        return
    recovery = root / "recovery"
    recovery.mkdir(exist_ok=True)
    digest = hashlib.sha256(fragment).hexdigest()
    fragment_path = recovery / f"{digest}.partial"
    if fragment_path.exists() and fragment_path.read_bytes() != fragment:
        raise CaptureError("interrupted append recovery checksum collision")
    if not fragment_path.exists():
        with fragment_path.open("xb") as stream:
            stream.write(fragment)
            stream.flush()
            os.fsync(stream.fileno())
    with ledger.open("r+b") as stream:
        stream.truncate(fragment_start)
        stream.flush()
        os.fsync(stream.fileno())


def _verify_ledger(root: Path) -> list[dict[str, Any]]:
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
    expected_manifest = _manifest_payload()
    if (
        manifest_record != expected_manifest
        or hashlib.sha256(_canonical(manifest_record)).hexdigest() != manifest_hash
    ):
        raise CaptureError("capture manifest identity or checksum mismatch")
    payload = ledger.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise CaptureError("ledger has an interrupted final append")
    verified: list[dict[str, Any]] = []
    previous = _ZERO_HASH
    for line_number, line in enumerate(payload.splitlines(), start=1):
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
        try:
            blob_bytes = blob.read_bytes()
        except OSError as exc:
            raise CaptureError(f"raw blob is missing on line {line_number}") from exc
        if hashlib.sha256(blob_bytes).hexdigest() != record["raw_sha256"]:
            raise CaptureError(f"raw blob checksum mismatch on line {line_number}")
        record["record_sha256"] = record_hash
        previous = record_hash
        verified.append(record)
    return verified


def ledger_pin(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the count and head digest to retain outside the capture directory."""
    return {
        "record_count": len(records),
        "final_record_sha256": records[-1]["record_sha256"] if records else _ZERO_HASH,
    }


def capture_raw(
    root: Path,
    *,
    instrument: str,
    record_kind: str,
    source: str,
    source_id: str,
    observed_at: datetime,
    raw: bytes,
    publication: PublishedRevision | None = None,
) -> dict[str, Any]:
    """Store source bytes by digest and append a hash-chained observation record."""
    if instrument not in INSTRUMENTS:
        raise CaptureError(f"instrument is outside the fixed manifest: {instrument}")
    if not all((record_kind, source, source_id)) or not raw:
        raise CaptureError("record kind, source, source id and non-empty raw bytes are required")
    observed = _utc(observed_at)
    published = _utc(publication.published_at) if publication else None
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
    _recover_interrupted_append(root)
    records = _verify_ledger(root)
    previous = records[-1]["record_sha256"] if records else _ZERO_HASH
    record: dict[str, Any] = {
        "schema": CAPTURE_SCHEMA,
        "instrument": instrument,
        "record_kind": record_kind,
        "source": source,
        "source_id": source_id,
        "observed_at_utc": observed.isoformat(),
        "published_at_utc": published.isoformat() if published else None,
        "published_revision_sha256": publication.raw_sha256 if publication else None,
        "manifest_sha256": manifest_sha256,
        "raw_blob": f"blobs/{digest}",
        "raw_sha256": digest,
        "previous_record_sha256": previous,
    }
    record["record_sha256"] = hashlib.sha256(_canonical(record)).hexdigest()
    with ledger.open("ab") as stream:
        stream.write(_canonical(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def verify_ledger(root: Path, *, expected_pin: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify the ledger against a count/head pin retained outside the capture directory."""
    verified = _verify_ledger(root)
    if ledger_pin(verified) != expected_pin:
        raise CaptureError("ledger does not match the external ledger pin")
    return verified


def require_action_coverage(
    root: Path, *, start: str, end: str, expected_pin: dict[str, Any]
) -> dict[str, list[str]]:
    """Read dated split and distribution coverage evidence and return action identifiers."""
    try:
        requested_start = date.fromisoformat(start)
        requested_end = date.fromisoformat(end)
    except ValueError as exc:
        raise CaptureError("coverage dates must use YYYY-MM-DD") from exc
    if requested_start > requested_end:
        raise CaptureError("coverage start date must not follow end date")

    records = verify_ledger(root, expected_pin=expected_pin)
    coverage: dict[tuple[str, str], list[str]] = {}
    for record in records:
        if record["record_kind"] != "action_coverage":
            continue
        try:
            evidence = json.loads((root / record["raw_blob"]).read_bytes())
            stream = evidence["stream"]
            evidence_start = date.fromisoformat(evidence["start_date"])
            evidence_end = date.fromisoformat(evidence["end_date"])
            events = evidence["events"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise CaptureError(f"invalid action coverage evidence: {record['source_id']}") from exc
        if (
            stream not in ACTION_STREAMS
            or evidence.get("complete") is not True
            or not isinstance(events, list)
            or not all(isinstance(event, str) and event for event in events)
            or not record.get("source")
            or not record.get("source_id")
        ):
            raise CaptureError(f"incomplete action coverage evidence: {record['source_id']}")
        if evidence_start <= requested_start and evidence_end >= requested_end:
            coverage[(record["instrument"], stream)] = events

    missing = [
        f"{instrument}:{stream}"
        for instrument in INSTRUMENTS
        for stream in ACTION_STREAMS
        if (instrument, stream) not in coverage
    ]
    if missing:
        raise CaptureError(f"missing dated action coverage: {', '.join(missing)}")
    actions: dict[str, list[str]] = {}
    for (instrument, stream), events in coverage.items():
        if events:
            actions[f"{instrument}:{stream}"] = events
    return actions


def decision_available_at(record: dict[str, Any]) -> datetime:
    """Use publication time only when it identifies the exact captured revision."""
    published = record.get("published_at_utc")
    exact_revision = published is not None and record.get(
        "published_revision_sha256"
    ) == record.get("raw_sha256")
    value = published if exact_revision else record["observed_at_utc"]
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


def total_return_from_adjusted(
    prior_adjusted_close: float,
    current_adjusted_close: float,
    *,
    distribution: float | None = None,
) -> float:
    """Compute return from adjusted closes, which already include distributions."""
    if distribution is not None:
        raise CaptureError("adjusted close already includes distributions")
    if prior_adjusted_close <= 0 or current_adjusted_close < 0:
        raise CaptureError("adjusted closes are outside valid bounds")
    return current_adjusted_close / prior_adjusted_close - 1.0


def order_quantity(
    target_dollars: float, known_reference_price: float, *, price_basis: str = "raw"
) -> int:
    """Size whole shares from a decision-time raw reference price, before any fill exists."""
    if price_basis != "raw":
        raise CaptureError("execution prices must be raw")
    if target_dollars < 0 or known_reference_price <= 0:
        raise CaptureError("target dollars must be non-negative and reference price positive")
    return math.floor(target_dollars / known_reference_price)
