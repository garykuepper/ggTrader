"""Exercise the C8 bridge with synthetic source bytes and a real durable journal."""

import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import (
    CaptureError,
    PublishedRevision,
    capture_raw,
    ledger_pin,
    read_action_coverage_v1,
    require_action_coverage,
)
from ggTrader.lab.etf_provider_adapter import (
    VerifiedSessionBundle,
    apply_c8_session_to_caller,
    resolve_c8_session_bundle,
)
from ggTrader.lab.research_accounting_caller import DurableCaller

INSTRUMENTS = ("SPY", "SSO")
SESSION = date(2026, 12, 9)
DAY = SESSION.isoformat()
AT = datetime(2026, 12, 10, 2, tzinfo=timezone.utc)
LATER = AT + timedelta(hours=1)
PIN = "c8-synthetic"
PRICE = {"session_date": DAY, "adjusted": False, "o": 50, "c": 52}
DIVIDEND = {
    "effective_date": DAY,
    "ex_dividend_date": DAY,
    "amount": 1.5,
    "cash_amount": 1.5,
    "tax_character": "unknown",
    "pay_date": "2026-12-15",
}
SPLIT = {
    "effective_date": DAY,
    "execution_date": DAY,
    "ratio": 2,
    "split_from": 1,
    "split_to": 2,
}
ENTITLEMENT = {
    "ident": "div-1",
    "economic_id": "div-1",
    "symbol": "SPY",
    "per_share": 1.5,
    "ex_date": DAY,
    "pay_date": "2026-12-15",
    "source_pin": PIN,
}


def _record(
    root: Path, symbol: str, kind: str, source_id: str, row: dict[str, Any], **timing: Any
) -> dict[str, Any]:
    raw = json.dumps(row).encode()
    published = timing.get("published")
    publication = (
        PublishedRevision(published, hashlib.sha256(raw).hexdigest()) if published else None
    )
    return capture_raw(
        root,
        instrument=symbol,
        record_kind=kind,
        source=timing.get("source", "massive"),
        source_id=source_id,
        observed_at=timing.get("observed", AT),
        publication=publication,
        raw=raw,
    )


def _capture(
    root: Path,
    *,
    price: dict[str, Any] = PRICE,
    dividend: dict[str, Any] | None = None,
    split: dict[str, Any] | None = None,
    day: date = SESSION,
    observed: datetime = AT,
) -> list[dict[str, Any]]:
    day_text = day.isoformat()
    records = []
    for symbol in INSTRUMENTS:
        row = price if symbol == "SPY" else {**price, "o": 25, "c": 26}
        records.append(_record(root, symbol, "price", day_text, row, observed=observed))
        for kind, action, event in (
            ("distribution", dividend if symbol == "SPY" else None, "div-1"),
            ("split", split if symbol == "SSO" else None, "split-1"),
        ):
            records.append(
                _record(
                    root,
                    symbol,
                    "action_coverage",
                    f"{kind}:{day_text}",
                    {
                        "stream": kind,
                        "start_date": day_text,
                        "end_date": day_text,
                        "complete": True,
                        "events": [event] if action is not None else [],
                    },
                    observed=observed,
                )
            )
            if action is not None:
                records.append(_record(root, symbol, kind, event, action, observed=observed))
    return records


def _resolve(
    root: Path, records: list[dict[str, Any]], *, day: date = SESSION, cutoff: datetime = AT
) -> VerifiedSessionBundle:
    return resolve_c8_session_bundle(
        root,
        expected_pin=ledger_pin(records),
        instruments=INSTRUMENTS,
        session_date=day,
        decision_at=cutoff,
    )


def _caller(root: Path, *, distribution: bool = False) -> DurableCaller:
    return DurableCaller.create(
        root / "caller.json",
        root / "journal.json",
        journal,
        {"cash": 1000, "source_pin": PIN},
        {
            "version": 24,
            "events": (
                [{"revision": "div-rev-1", "known_date": DAY, "inputs": ENTITLEMENT}]
                if distribution
                else []
            ),
        },
    )


def _fill(symbol: str = "SPY", **changes: Any) -> dict[str, Any]:
    return {
        "kind": "fill",
        "inputs": {
            "side": "buy",
            "symbol": symbol,
            "qty": 2,
            "price": 50,
            "day": DAY,
            "source_pin": PIN,
            "cost": 1,
            **changes,
        },
    }


def test_corrupted_future_blob_and_interrupted_append_preserve_head(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    initial = caller.read()
    root = tmp_path / "capture"
    records = _capture(root)
    future = _record(root, "SPY", "price", DAY, {**PRICE, "o": 70}, observed=LATER)
    records.append(future)
    blob = root / future["raw_blob"]
    raw = blob.read_bytes()
    blob.write_bytes(b"corrupt")
    with pytest.raises(CaptureError, match="raw blob checksum"):
        _resolve(root, records)
    blob.write_bytes(raw)
    with (root / "observations.jsonl").open("ab") as ledger:
        ledger.write(b'{"interrupted":')
    with pytest.raises(CaptureError, match="interrupted"):
        _resolve(root, records)
    assert caller.read() == initial


@pytest.mark.parametrize(
    "bad",
    [
        {"adjusted": True},
        {"adjusted": None},
        {"session_date": "2026-12-08"},
        {"o": 0},
        {"c": float("inf")},
        {"price_basis": "split_restated"},
    ],
)
def test_invalid_prices_preserve_head(tmp_path: Path, bad: dict[str, Any]) -> None:
    caller = _caller(tmp_path)
    initial = caller.read()
    root = tmp_path / "capture"
    records = _capture(root, price={**PRICE, **bad})
    with pytest.raises(CaptureError, match="price|session|adjusted"):
        _resolve(root, records)
    assert caller.read() == initial


def test_missing_adjustment_flag_is_rejected(tmp_path: Path) -> None:
    price = {key: value for key, value in PRICE.items() if key != "adjusted"}
    records = _capture(tmp_path, price=price)
    with pytest.raises(CaptureError, match="adjusted"):
        _resolve(tmp_path, records)


@pytest.mark.parametrize("pay_date", [None, "2026-12-08"])
def test_late_or_invalid_payable_evidence_preserves_head(
    tmp_path: Path, pay_date: str | None
) -> None:
    caller = _caller(tmp_path, distribution=True)
    initial = caller.read()
    root = tmp_path / "capture"
    records = _capture(root, dividend={**DIVIDEND, "pay_date": pay_date})
    records.append(
        _record(
            root,
            "SPY",
            "payable",
            "div-1",
            {"event_id": "div-1", "pay_date": "2026-12-15"},
            source="state_street",
            observed=LATER,
        )
    )
    with pytest.raises(CaptureError, match="payable"):
        _resolve(root, records)
    assert caller.read() == initial
    if pay_date is None:
        assert _resolve(root, records, cutoff=LATER).distributions[0]["pay_date"] == "2026-12-15"


def test_price_revisions_require_both_observation_and_publication(tmp_path: Path) -> None:
    records = _capture(tmp_path)
    records.extend(
        [
            _record(
                tmp_path,
                "SPY",
                "price",
                DAY,
                {**PRICE, "c": 60},
                observed=LATER,
                published=AT - timedelta(hours=1),
            ),
            _record(tmp_path, "SSO", "price", DAY, {**PRICE, "o": 25, "c": 30}, published=LATER),
        ]
    )
    assert _resolve(tmp_path, records).prices == {"SPY": (50, 52), "SSO": (25, 26)}
    assert _resolve(tmp_path, records, cutoff=LATER).prices == {"SPY": (50, 60), "SSO": (25, 30)}


def test_late_classification_excluded_from_decision_snapshot(tmp_path: Path) -> None:
    caller = _caller(tmp_path, distribution=True)
    initial = caller.read()
    root = tmp_path / "capture"
    records = _capture(root, dividend=DIVIDEND)
    records.append(
        _record(
            root,
            "SPY",
            "classification",
            "div-1",
            {"event_id": "div-1", "character": "unqualified", "tax_year": 2026},
            source="state_street",
            observed=LATER,
            published=AT - timedelta(hours=1),
        )
    )
    assert _resolve(root, records).classifications == ()
    assert caller.read() == initial
    assert _resolve(root, records, cutoff=LATER).classifications[0]["event_id"] == "div-1"


def test_c8_coverage_does_not_require_bil(tmp_path: Path) -> None:
    records = _capture(tmp_path)
    options = {"start": DAY, "end": DAY, "decision_at": AT, "expected_pin": ledger_pin(records)}
    assert len(read_action_coverage_v1(tmp_path, **options, instruments=INSTRUMENTS).streams) == 4
    assert require_action_coverage(tmp_path, **options, instruments=INSTRUMENTS) == {}
    with pytest.raises(CaptureError, match="BIL"):
        read_action_coverage_v1(tmp_path, **options)
    with pytest.raises(CaptureError, match="instrument"):
        require_action_coverage(tmp_path, **options, instruments=("UPRO",))


@pytest.mark.parametrize(
    "changes",
    [
        {"cost": 0},
        {"cost": None},
        {"cost": float("nan")},
        {"cost": -1},
        {"source_pin": "wrong"},
        {"price": 52},
        {"day": "2026-12-08"},
    ],
)
def test_invalid_second_fill_leaves_caller_and_journal_unchanged(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    caller = _caller(tmp_path)
    initial = caller.read()
    original_caller = caller.path.read_bytes()
    original_journal = (tmp_path / "journal.json").read_bytes()
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root))
    with pytest.raises(CaptureError):
        apply_c8_session_to_caller(caller, bundle, [_fill(), _fill(**changes)])
    assert caller.read() == initial
    assert caller.path.read_bytes() == original_caller
    assert (tmp_path / "journal.json").read_bytes() == original_journal


def test_missing_cost_or_overspend_in_second_fill_is_atomic(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    initial = caller.read()
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root))
    missing = _fill()
    del missing["inputs"]["cost"]
    retained = tmp_path / "retained-caller.json"
    os.link(caller.path, retained)
    for bad_fill in (missing, _fill(qty=1000)):
        with pytest.raises(CaptureError):
            apply_c8_session_to_caller(caller, bundle, [_fill(), bad_fill])
        assert caller.read() == initial
        assert caller.path.samefile(retained)


def test_split_fill_mark_and_retry_share_a_single_durable_head(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    caller.transact(
        "opening-fill",
        {
            "kind": "fill",
            "inputs": {
                "symbol": "SSO",
                "side": "buy",
                "qty": 2,
                "price": 48,
                "source_pin": PIN,
                "day": "2026-12-08",
                "cost": 1,
            },
        },
    )
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root, split=SPLIT))
    assert bundle.splits[0]["ratio"] == 2
    commands = [
        {"kind": "split", "inputs": {"symbol": "SSO", "ratio": 2, "day": DAY, "source_pin": PIN}},
        _fill(),
        {
            "kind": "mark",
            "inputs": {
                "prices": {"SPY": 52, "SSO": 26},
                "day": DAY,
                "source_pin": PIN,
                "price_basis": "raw",
            },
        },
    ]
    result = apply_c8_session_to_caller(caller, bundle, commands)
    assert result["cash"] == 802
    assert result["mark"]["value"] == 1010
    restarted = DurableCaller(caller.path, journal)
    assert apply_c8_session_to_caller(restarted, bundle, commands) == result == restarted.read()
    with pytest.raises(CaptureError):
        apply_c8_session_to_caller(restarted, bundle, [*commands[:1], _fill(qty=3), commands[-1]])
    assert restarted.read() == result


def test_duplicate_distribution_ids_and_manifest_mismatch_preserve_head(tmp_path: Path) -> None:
    caller = _caller(tmp_path, distribution=True)
    initial = caller.read()
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root, dividend=DIVIDEND))
    command = {"kind": "entitle", "inputs": {**ENTITLEMENT, "manifest_revision": "div-rev-1"}}
    for commands in (
        [command, command],
        [{"kind": "entitle", "inputs": {**command["inputs"], "manifest_revision": "wrong"}}],
        [_fill()],
    ):
        with pytest.raises(CaptureError):
            apply_c8_session_to_caller(caller, bundle, commands)
        assert caller.read() == initial
    result = apply_c8_session_to_caller(caller, bundle, [command, _fill()])
    assert result["cash"] == 899
    assert result == caller.read()


def test_split_ratio_must_agree_with_raw_provider_factor(tmp_path: Path) -> None:
    records = _capture(tmp_path, split={**SPLIT, "ratio": 0.5})
    with pytest.raises(CaptureError, match="split"):
        _resolve(tmp_path, records)


def test_action_correction_only_applies_at_later_cutoff(tmp_path: Path) -> None:
    records = _capture(tmp_path, dividend=DIVIDEND)
    records.append(
        _record(
            tmp_path,
            "SPY",
            "distribution",
            "div-1",
            {**DIVIDEND, "amount": 2, "cash_amount": 2},
            observed=LATER,
            published=AT - timedelta(minutes=20),
        )
    )
    assert _resolve(tmp_path, records).distributions[0]["per_share"] == 1.5
    assert _resolve(tmp_path, records, cutoff=LATER).distributions[0]["per_share"] == 2


def test_issuer_payable_requires_an_explicit_economic_event_link(tmp_path: Path) -> None:
    records = _capture(tmp_path, dividend={**DIVIDEND, "pay_date": None})
    records.append(
        _record(
            tmp_path,
            "SPY",
            "payable",
            "div-1",
            {"pay_date": "2026-12-15"},
            source="state_street",
        )
    )
    with pytest.raises(CaptureError, match="event ID"):
        _resolve(tmp_path, records)


def test_receipt_and_issuer_classification_are_separate_accounting_steps(tmp_path: Path) -> None:
    caller = _caller(tmp_path, distribution=True)
    caller.transact("opening-spy", _fill(day="2026-12-08", price=48))
    root = tmp_path / "capture"
    records = _capture(root, dividend=DIVIDEND)
    command = {"kind": "entitle", "inputs": {**ENTITLEMENT, "manifest_revision": "div-rev-1"}}
    entitlement = apply_c8_session_to_caller(caller, _resolve(root, records), [command])
    assert entitlement["cash"] == 903

    payable_day = date(2026, 12, 15)
    payable_text = payable_day.isoformat()
    receipt_at = AT + timedelta(days=payable_day.day - SESSION.day)
    records.extend(
        _capture(
            root,
            price={**PRICE, "session_date": payable_text},
            day=payable_day,
            observed=receipt_at,
        )
    )
    records.append(
        _record(
            root,
            "SPY",
            "receipt",
            "ss-pay-1",
            {"event_id": "div-1", "receipt_id": "pay-1", "actual_date": payable_text},
            source="state_street",
            observed=receipt_at,
        )
    )
    records.append(
        _record(
            root,
            "SPY",
            "classification",
            "ss-tax-1",
            {"event_id": "div-1", "character": "unqualified", "tax_year": 2026},
            source="state_street",
            observed=receipt_at + timedelta(minutes=45),
        )
    )
    receipt = {
        "kind": "receive",
        "inputs": {"ident": "div-1", "day": payable_text, "source_pin": PIN},
    }
    classification = {
        "kind": "classify",
        "inputs": {
            "ident": "div-1",
            "day": payable_text,
            "character": "unqualified",
            "source_pin": PIN,
        },
    }
    bundle = _resolve(root, records, day=payable_day, cutoff=receipt_at)
    with pytest.raises(CaptureError, match="dated evidence"):
        apply_c8_session_to_caller(caller, bundle, [receipt, classification])
    with pytest.raises(CaptureError, match="Duplicate C8 receipt"):
        apply_c8_session_to_caller(caller, bundle, [receipt, receipt])
    assert caller.read() == entitlement

    bundle = _resolve(root, records, day=payable_day, cutoff=receipt_at + timedelta(minutes=45))
    result = apply_c8_session_to_caller(caller, bundle, [receipt, classification])
    assert result["cash"] == 906
    assert DurableCaller(caller.path, journal).read() == result


def test_uncertain_session_retry_requires_the_same_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller = _caller(tmp_path)
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root))
    transact = journal.transact

    def lose_response(*args: Any, **kwargs: Any) -> dict[str, Any]:
        transact(*args, **kwargs)
        raise OSError("lost journal response")

    with monkeypatch.context() as patch:
        patch.setattr(journal, "transact", lose_response)
        with pytest.raises(OSError, match="lost journal response"):
            apply_c8_session_to_caller(caller, bundle, [_fill()])

    restarted = DurableCaller(caller.path, journal)
    pending = restarted.path.read_bytes()
    applied = (tmp_path / "journal.json").read_bytes()
    with pytest.raises(CaptureError, match="Another request requires recovery"):
        apply_c8_session_to_caller(restarted, bundle, [_fill(qty=3)])
    assert restarted.path.read_bytes() == pending
    assert (tmp_path / "journal.json").read_bytes() == applied
    result = apply_c8_session_to_caller(restarted, bundle, [_fill()])
    assert result["cash"] == 899
    assert restarted.read() == result
    assert (tmp_path / "journal.json").read_bytes() == applied
