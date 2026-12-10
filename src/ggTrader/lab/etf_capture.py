"""Append-only file capture primitives for ETF research inputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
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


@dataclass(frozen=True)
class ExecutionReference:
    """One decision-time price reference with its basis and availability time."""

    price: float
    price_basis: str
    available_at: datetime


@dataclass(frozen=True)
class ActionStreamEvidence:
    """Selected coverage claim and its in-interval actions for one stream."""

    stream: str
    coverage: dict[str, str]
    actions: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class ActionCoverageV1:
    """Pinned synthetic evidence selected for a dated request."""

    start: str
    end: str
    decision_at: datetime
    streams: tuple[ActionStreamEvidence, ...]
    schema_version = 1


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CaptureError("timestamps must include a timezone")
    return value.astimezone(timezone.utc)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _is_sha256(value: Any) -> bool:
    """Return whether a value is a nonempty, lowercase SHA-256 digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _sync_directory(path: Path) -> None:
    """Persist directory entry changes before dependent file mutations."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
        descriptor, temporary_name = tempfile.mkstemp(prefix=".recovery-", dir=recovery)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(fragment)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, fragment_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    else:
        with fragment_path.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_directory(recovery)
    _sync_directory(root)
    with ledger.open("r+b") as stream:
        stream.truncate(fragment_start)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(root)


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


def _record_identity(record: dict[str, Any]) -> dict[str, str]:
    """Return the source-qualified identity of a verified ledger record."""
    return {
        key: record[key]
        for key in ("instrument", "record_kind", "source", "source_id", "record_sha256")
    }


def _verified_blob(root: Path, record: dict[str, Any]) -> bytes:
    """Verify the exact bytes passed to the parser after ledger verification."""
    try:
        raw = (root / record["raw_blob"]).read_bytes()
    except OSError as exc:
        raise CaptureError(f"raw blob is missing: {record['source_id']}") from exc
    if hashlib.sha256(raw).hexdigest() != record["raw_sha256"]:
        raise CaptureError(f"raw blob checksum mismatch: {record['source_id']}")
    return raw


def _coverage_evidence(root: Path, record: dict[str, Any]) -> tuple[str, date, date, list[str]]:
    """Parse and validate one coverage record's source-backed interval."""
    raw = _verified_blob(root, record)
    try:
        evidence = json.loads(raw)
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
        or len(set(events)) != len(events)
        or not record.get("source")
        or not record.get("source_id")
    ):
        raise CaptureError(f"incomplete action coverage evidence: {record['source_id']}")
    if evidence_start > evidence_end:
        raise CaptureError(f"invalid action coverage dates: {record['source_id']}")
    return stream, evidence_start, evidence_end, events


def _event_action(
    root: Path,
    event_id: str,
    instrument: str,
    stream: str,
    source: str,
    action_records: dict[str, list[dict[str, Any]]],
    prospective_cutoff: datetime | None,
) -> tuple[dict[str, str], date, Decimal, str | None]:
    """Resolve a coverage event to its pinned record and economic action value."""
    matches = [
        event_record
        for event_record in action_records.get(event_id, [])
        if event_record["instrument"] == instrument
        and event_record["record_kind"] == stream
        and event_record["source"] == source
    ]
    if not matches:
        raise CaptureError(f"missing action event {event_id} for {instrument}:{stream}")
    if prospective_cutoff is not None:
        action_record = _select_matching_revision(matches, prospective_cutoff, prospective=True)
    else:
        if len({item["raw_sha256"] for item in matches}) > 1:
            raise CaptureError(f"unresolved action revision conflict: {event_id}")
        action_record = min(matches, key=decision_available_at)
    action_value_key = "amount" if stream == "distribution" else "ratio"
    raw = _verified_blob(root, action_record)
    try:
        evidence = json.loads(raw, parse_float=Decimal)
        effective_date = date.fromisoformat(evidence["effective_date"])
        raw_value = evidence[action_value_key]
        if isinstance(raw_value, bool):
            raise ValueError("boolean is not an action value")
        action_value = Decimal(str(raw_value))
    except (KeyError, TypeError, ValueError, InvalidOperation, json.JSONDecodeError) as exc:
        raise CaptureError(f"invalid {action_value_key} for action event: {event_id}") from exc
    if not action_value.is_finite() or action_value <= 0:
        raise CaptureError(f"invalid {action_value_key} for action event: {event_id}")
    tax_character = evidence.get("tax_character") if stream == "distribution" else None
    if stream == "distribution" and (
        not isinstance(tax_character, str) or not tax_character.strip()
    ):
        raise CaptureError(f"invalid tax character for action event: {event_id}")
    if tax_character is not None:
        tax_character = tax_character.strip().casefold()
    return _record_identity(action_record), effective_date, action_value, tax_character


def _validate_coverage_instruments(instruments: tuple[str, ...]) -> None:
    """Reject empty, repeated or unknown action coverage instruments."""
    if (
        not instruments
        or any(instrument not in INSTRUMENTS for instrument in instruments)
        or len(set(instruments)) != len(instruments)
    ):
        raise CaptureError("invalid action coverage instruments")


def _missing_action_coverage(
    coverage: dict[tuple[str, str], ActionStreamEvidence],
    instruments: tuple[str, ...] = INSTRUMENTS,
) -> list[str]:
    """List requested action streams without complete dated evidence."""
    _validate_coverage_instruments(instruments)
    return [
        f"{instrument}:{stream}"
        for instrument in instruments
        for stream in ACTION_STREAMS
        if (instrument, stream) not in coverage
    ]


def _resolve_coverage_events(
    root: Path,
    record: dict[str, Any],
    stream: str,
    dates: tuple[date, date, date, date],
    events: list[str],
    action_records: dict[str, list[dict[str, Any]]],
    prospective_cutoff: datetime | None,
) -> list[tuple[dict[str, str], date, Decimal, str | None]]:
    """Resolve a complete claim's event IDs to records from its own source."""
    evidence_start, evidence_end, requested_start, requested_end = dates
    resolved: list[tuple[dict[str, str], date, Decimal, str | None]] = []
    for event_id in events:
        identity, effective_date, action_value, tax_character = _event_action(
            root,
            event_id,
            record["instrument"],
            stream,
            record["source"],
            action_records,
            prospective_cutoff,
        )
        if not evidence_start <= effective_date <= evidence_end:
            raise CaptureError(f"action event {event_id} is outside coverage dates")
        if requested_start <= effective_date <= requested_end:
            resolved.append((identity, effective_date, action_value, tax_character))
    return resolved


def _coverage_claims_conflict(
    source: str,
    events: list[tuple[dict[str, str], date, Decimal, str | None]],
    other_source: str,
    other_events: list[tuple[dict[str, str], date, Decimal, str | None]],
    shared_start: date,
    shared_end: date,
) -> bool:
    """Compare overlapping claims without treating provider-local IDs as global IDs."""
    current_shared = [event for event in events if shared_start <= event[1] <= shared_end]
    other_shared = [event for event in other_events if shared_start <= event[1] <= shared_end]
    if source == other_source:
        return sorted(
            (item[0]["source_id"], item[1], item[2], item[3] or "") for item in current_shared
        ) != sorted(
            (item[0]["source_id"], item[1], item[2], item[3] or "") for item in other_shared
        )
    return sorted(
        (event_date, action_value, tax_character or "")
        for _, event_date, action_value, tax_character in current_shared
    ) != sorted(
        (event_date, action_value, tax_character or "")
        for _, event_date, action_value, tax_character in other_shared
    )


def _parse_coverage_dates(start: str, end: str) -> tuple[date, date]:
    """Parse and order requested coverage endpoints."""
    try:
        requested_start = date.fromisoformat(start)
        requested_end = date.fromisoformat(end)
    except ValueError as exc:
        raise CaptureError("coverage dates must use YYYY-MM-DD") from exc
    if requested_start > requested_end:
        raise CaptureError("coverage start date must not follow end date")
    return requested_start, requested_end


def require_action_coverage(
    root: Path,
    *,
    start: str,
    end: str,
    decision_at: datetime,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...] = INSTRUMENTS,
) -> dict[str, list[dict[str, str]]]:
    """Resolve source-qualified action identities available by the decision cutoff."""
    result = _read_action_coverage(
        root,
        start=start,
        end=end,
        decision_at=decision_at,
        expected_pin=expected_pin,
        prefer_first=False,
        instruments=instruments,
    )
    return {
        f"{item.coverage['instrument']}:{item.stream}": list(item.actions)
        for item in result.streams
        if item.actions
    }


def read_action_coverage_v1(
    root: Path,
    *,
    start: str,
    end: str,
    decision_at: datetime,
    expected_pin: dict[str, Any],
    instruments: tuple[str, ...] = INSTRUMENTS,
    prospective: bool = False,
) -> ActionCoverageV1:
    """Return the first eligible full claim per stream and its pinned actions.

    Every eligible overlap is checked for conflicts. A claim is recorded even
    when its actions are empty. The result reflects synthetic coverage claims.
    """
    return _read_action_coverage(
        root,
        start=start,
        end=end,
        decision_at=decision_at,
        expected_pin=expected_pin,
        prefer_first=True,
        instruments=instruments,
        prospective=prospective,
    )


def _read_action_coverage(
    root: Path,
    *,
    start: str,
    end: str,
    decision_at: datetime,
    expected_pin: dict[str, Any],
    prefer_first: bool,
    instruments: tuple[str, ...] = INSTRUMENTS,
    prospective: bool = False,
) -> ActionCoverageV1:
    """Verify claims and resolve their actions through the same cutoff."""
    _validate_coverage_instruments(instruments)
    cutoff = _utc(decision_at)
    requested_start, requested_end = _parse_coverage_dates(start, end)
    records = verify_ledger(root, expected_pin=expected_pin)
    return _read_action_coverage_from_records(
        root,
        records,
        requested_start=requested_start,
        requested_end=requested_end,
        cutoff=cutoff,
        prefer_first=prefer_first,
        instruments=instruments,
        prospective=prospective,
    )


def _read_action_coverage_from_records(
    root: Path,
    records: list[dict[str, Any]],
    *,
    requested_start: date,
    requested_end: date,
    cutoff: datetime,
    prefer_first: bool,
    instruments: tuple[str, ...],
    prospective: bool,
) -> ActionCoverageV1:
    """Resolve claims and actions for a validated interval from pinned records."""
    eligible = [
        record
        for record in records
        if record["instrument"] in instruments
        and record["record_kind"] in ("action_coverage", *ACTION_STREAMS)
        and decision_available_at(record, prospective=prospective) <= cutoff
    ]
    action_records: dict[str, list[dict[str, Any]]] = {}
    for record in eligible:
        if record["record_kind"] in ACTION_STREAMS:
            action_records.setdefault(record["source_id"], []).append(record)

    coverage: dict[tuple[str, str], ActionStreamEvidence] = {}
    claims: dict[
        tuple[str, str],
        list[
            tuple[
                str,
                date,
                date,
                list[tuple[dict[str, str], date, Decimal, str | None]],
            ]
        ],
    ] = {}
    for record in eligible:
        if record["record_kind"] != "action_coverage":
            continue
        stream, evidence_start, evidence_end, events = _coverage_evidence(root, record)
        overlap_start = max(evidence_start, requested_start)
        overlap_end = min(evidence_end, requested_end)
        if overlap_start > overlap_end:
            continue

        resolved_events = _resolve_coverage_events(
            root,
            record,
            stream,
            (evidence_start, evidence_end, overlap_start, overlap_end),
            events,
            action_records,
            cutoff if prospective else None,
        )

        key = (record["instrument"], stream)
        for other_source, other_start, other_end, other_events in claims.get(key, []):
            shared_start = max(overlap_start, other_start)
            shared_end = min(overlap_end, other_end)
            if shared_start > shared_end:
                continue
            if _coverage_claims_conflict(
                record["source"],
                resolved_events,
                other_source,
                other_events,
                shared_start,
                shared_end,
            ):
                raise CaptureError(f"conflicting action coverage: {key}")
        claims.setdefault(key, []).append(
            (record["source"], overlap_start, overlap_end, resolved_events)
        )

        if overlap_start == requested_start and overlap_end == requested_end:
            if not prefer_first or key not in coverage:
                coverage[key] = ActionStreamEvidence(
                    stream,
                    _record_identity(record),
                    tuple(identity for identity, _, _, _ in resolved_events),
                )

    missing = _missing_action_coverage(coverage, instruments)
    if missing:
        raise CaptureError(f"missing dated action coverage: {', '.join(missing)}")
    streams = tuple(coverage.values())
    if prefer_first:
        streams = tuple(
            coverage[instrument, stream] for instrument in instruments for stream in ACTION_STREAMS
        )
    return ActionCoverageV1(requested_start.isoformat(), requested_end.isoformat(), cutoff, streams)


def decision_available_at(record: dict[str, Any], *, prospective: bool = False) -> datetime:
    """Use both clocks prospectively, or allow a digest-bound historical publication."""
    published = record.get("published_at_utc")
    if prospective:
        observed = _utc(datetime.fromisoformat(record["observed_at_utc"]))
        return max(observed, _utc(datetime.fromisoformat(published))) if published else observed
    revision_digest = record.get("published_revision_sha256")
    exact_revision = (
        published is not None
        and _is_sha256(revision_digest)
        and _is_sha256(record.get("raw_sha256"))
        and revision_digest == record.get("raw_sha256")
    )
    value = published if exact_revision else record["observed_at_utc"]
    return _utc(datetime.fromisoformat(value))


def require_as_of(
    record: dict[str, Any], decision_at: datetime, *, prospective: bool = False
) -> None:
    """Reject an input that was not demonstrably available by the decision cutoff."""
    if decision_available_at(record, prospective=prospective) > _utc(decision_at):
        raise CaptureError("record was not available by the decision timestamp")


def select_revision(
    root: Path,
    *,
    instrument: str,
    source: str,
    source_id: str,
    record_kind: str,
    decision_at: datetime,
    expected_pin: dict[str, Any],
    prospective: bool = False,
) -> dict[str, Any]:
    """Select the latest pinned revision available by the decision cutoff."""
    cutoff = _utc(decision_at)
    records = verify_ledger(root, expected_pin=expected_pin)
    return _select_revision_from_records(
        records,
        instrument=instrument,
        source=source,
        source_id=source_id,
        record_kind=record_kind,
        cutoff=cutoff,
        prospective=prospective,
    )


def _select_revision_from_records(
    records: list[dict[str, Any]],
    *,
    instrument: str,
    source: str,
    source_id: str,
    record_kind: str,
    cutoff: datetime,
    prospective: bool,
) -> dict[str, Any]:
    """Select the latest eligible revision of one identity from verified records."""
    matching = [
        record
        for record in records
        if record["instrument"] == instrument
        and record["source"] == source
        and record["source_id"] == source_id
        and record["record_kind"] == record_kind
    ]
    return _select_matching_revision(matching, cutoff, prospective=prospective)


def _select_matching_revision(
    matching: list[dict[str, Any]], cutoff: datetime, *, prospective: bool
) -> dict[str, Any]:
    """Select from already verified records sharing one source identity."""
    eligible = []
    for record in matching:
        available = decision_available_at(record, prospective=prospective)
        if available <= cutoff:
            eligible.append((available, record))
    if not eligible:
        raise CaptureError("no matching revision was available by the decision timestamp")
    earliest_by_digest: dict[str, tuple[datetime, dict[str, Any]]] = {}
    for available, record in eligible:
        digest = record["raw_sha256"]
        if digest not in earliest_by_digest or available < earliest_by_digest[digest][0]:
            earliest_by_digest[digest] = (available, record)
    distinct = earliest_by_digest.values()
    latest_available = max(available for available, _ in distinct)
    latest = [record for available, record in distinct if available == latest_available]
    if len({record["raw_sha256"] for record in latest}) > 1:
        raise CaptureError("unresolved revision conflict at the decision timestamp")
    return latest[0]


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
    target_dollars: float, reference: ExecutionReference, *, decision_at: datetime
) -> int:
    """Size whole shares from a decision-time raw reference price, before any fill exists."""
    if not isinstance(reference, ExecutionReference):
        raise CaptureError("an execution reference with price, basis and availability is required")
    if reference.price_basis != "raw":
        raise CaptureError("execution prices must be raw")
    if (
        not math.isfinite(target_dollars)
        or target_dollars < 0
        or not math.isfinite(reference.price)
        or reference.price <= 0
    ):
        raise CaptureError("target dollars must be non-negative and reference price positive")
    if _utc(reference.available_at) > _utc(decision_at):
        raise CaptureError("reference was not available by the decision timestamp")
    return math.floor(target_dollars / reference.price)
