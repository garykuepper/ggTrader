"""Exercise the C8 bridge with synthetic source bytes and a real durable journal."""

import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab import etf_capture, etf_provider_adapter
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
    splits: tuple[dict[str, Any], ...] = (),
    day: date = SESSION,
    observed: datetime = AT,
) -> list[dict[str, Any]]:
    day_text = day.isoformat()
    records = []
    for symbol in INSTRUMENTS:
        row = price if symbol == "SPY" else {**price, "o": 25, "c": 26}
        records.append(_record(root, symbol, "price", day_text, row, observed=observed))
        for kind, events in (
            ("distribution", {"div-1": dividend} if symbol == "SPY" and dividend else {}),
            (
                "split",
                {f"split-{i}": split for i, split in enumerate(splits, 1)}
                if symbol == "SSO"
                else {},
            ),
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
                        "events": list(events),
                    },
                    observed=observed,
                )
            )
            for event, action in events.items():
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


def _caller(
    root: Path,
    *,
    distribution: bool = False,
    version: int = 24,
    events: tuple[dict[str, Any], ...] = (),
) -> DurableCaller:
    return DurableCaller.create(
        root / "caller.json",
        root / "journal.json",
        journal,
        {"cash": 1000, "source_pin": PIN},
        {
            "version": version,
            "events": [
                {"revision": "div-rev-1", "known_date": item["ex_date"], "inputs": item}
                for item in ((ENTITLEMENT,) if distribution else events)
            ],
        },
    )


def _entitle(item: dict[str, Any] = ENTITLEMENT) -> dict[str, Any]:
    return {"kind": "entitle", "inputs": {**item, "manifest_revision": "div-rev-1"}}


def _session(
    root: Path, day: str, *supplements: tuple[str, dict[str, Any]]
) -> VerifiedSessionBundle:
    session = date.fromisoformat(day)
    cutoff = datetime.fromisoformat(f"{day}T22:00:00+00:00")
    records = _capture(root, price={**PRICE, "session_date": day}, day=session, observed=cutoff)
    for kind, row in supplements:
        records.append(
            _record(root, "SPY", kind, f"sp-{kind}", row, source="state_street", observed=cutoff)
        )
    return _resolve(root, records, day=session, cutoff=cutoff)


def _fund(day: str, *sales: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "close_and_fund",
        "inputs": {"year": 2026, "payment_date": day, "source_pin": PIN, "sales": list(sales)},
    }


def _journal_session(command: dict[str, Any], binding: Any) -> dict[str, Any]:
    return {
        "kind": "c8_session",
        "inputs": {
            "day": DAY,
            "decision_at": f"{DAY}T22:00:00+00:00",
            "ledger_pin": {"count": 1, "head": "a" * 64},
            "commands": [command],
            "settlements": [binding],
        },
    }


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


def test_session_resolvers_verify_ledger_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count verification across the adapter and capture helpers."""
    sessions = [(SESSION + timedelta(days=i), AT + timedelta(days=i)) for i in (2, 0, 1)]
    records = []
    for day, cutoff in sessions:
        records.extend(
            _capture(
                tmp_path, price={**PRICE, "session_date": day.isoformat()}, day=day, observed=cutoff
            )
        )
    expected_pin = ledger_pin(records)
    calls: list[dict[str, Any]] = []
    verify_ledger = etf_capture.verify_ledger

    def count_verify(root: Path, *, expected_pin: dict[str, Any]) -> list[dict[str, Any]]:
        """Count calls while running the real verifier."""
        calls.append(expected_pin)
        return verify_ledger(root, expected_pin=expected_pin)

    monkeypatch.setattr(etf_capture, "verify_ledger", count_verify)
    monkeypatch.setattr(etf_provider_adapter, "verify_ledger", count_verify)

    individual = tuple(
        _resolve(tmp_path, records, day=day, cutoff=cutoff) for day, cutoff in sessions
    )
    assert calls == [expected_pin] * len(sessions)

    calls.clear()
    bundles = etf_provider_adapter.resolve_c8_session_bundles(
        tmp_path, expected_pin=expected_pin, instruments=INSTRUMENTS, sessions=sessions
    )
    assert calls == [expected_pin]
    assert bundles == individual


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
    bundle = _resolve(root, _capture(root, splits=(SPLIT,)))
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


def test_duplicate_same_day_splits_for_one_instrument_preserve_head(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    caller.transact("opening-fill", _fill("SSO", day="2026-12-08"))
    initial = caller.read()
    retained_head = caller.path.read_bytes()
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root, splits=(SPLIT, SPLIT)))
    assert {item["event_id"] for item in bundle.splits} == {"split-1", "split-2"}
    command = {
        "kind": "split",
        "inputs": {"symbol": "SSO", "ratio": 2, "day": DAY, "source_pin": PIN},
    }

    with pytest.raises(CaptureError, match="duplicate split for instrument in session"):
        apply_c8_session_to_caller(caller, bundle, [command])

    assert caller.read() == initial
    assert caller.path.read_bytes() == retained_head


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
    records = _capture(tmp_path, splits=({**SPLIT, "ratio": 0.5},))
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
            {
                "event_id": "div-1",
                "character": "unqualified",
                "tax_year": 2026,
                "revision": "tax-rev-1",
            },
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


def test_non_ric_receipt_after_market_midnight_uses_decision_cutoff(tmp_path: Path) -> None:
    """Accept next-morning evidence for a receipt dated to the pay session."""
    item = {**ENTITLEMENT, "issuer": "non_ric_non_reit"}
    caller = _caller(tmp_path, events=(item,))
    caller.transact("opening-spy", _fill(day="2026-12-08", price=48))
    initial = caller.transact("entitle", _entitle(item))

    root = tmp_path / "capture"
    pay_day = date(2026, 12, 15)
    day = pay_day.isoformat()
    records = _capture(
        root,
        price={**PRICE, "session_date": day},
        day=pay_day,
        observed=datetime(2026, 12, 15, 22, tzinfo=timezone.utc),
    )
    observed = datetime(2026, 12, 16, 5, 15, tzinfo=timezone.utc)
    records.append(
        _record(
            root,
            "SPY",
            "receipt",
            "ss-pay-1",
            {"event_id": "div-1", "receipt_id": "pay-1", "actual_date": day},
            source="state_street",
            observed=observed,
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
            observed=observed,
        )
    )
    command = {"kind": "receive", "inputs": {"ident": "div-1", "day": day, "source_pin": PIN}}
    classify = {
        "kind": "classify",
        "inputs": {"ident": "div-1", "day": day, "character": "unqualified", "source_pin": PIN},
    }
    early = _resolve(root, records, day=pay_day, cutoff=observed - timedelta(minutes=1))
    with pytest.raises(CaptureError, match="dated evidence"):
        apply_c8_session_to_caller(caller, early, [command])
    assert caller.read() == initial

    cutoff = datetime(2026, 12, 16, 13, 30, tzinfo=timezone.utc)
    bundle = _resolve(root, records, day=pay_day, cutoff=cutoff)
    with pytest.raises(CaptureError, match="dated evidence"):
        apply_c8_session_to_caller(caller, bundle, [command, classify])
    assert caller.read() == initial
    result = apply_c8_session_to_caller(caller, bundle, [command])
    assert result["cash"] == initial["cash"] + 3

    ric = _january_ric()
    (tmp_path / "ric").mkdir()
    ric_caller = _caller(tmp_path / "ric", events=(ric,))
    _open_ric(ric_caller, ric)
    ric_caller.transact("fund", _fund("2027-01-04"))
    ric_root = tmp_path / "ric-capture"
    jan_day = date(2027, 1, 11)
    ric_records = _capture(
        ric_root,
        price={**PRICE, "session_date": jan_day.isoformat()},
        day=jan_day,
        observed=datetime(2027, 1, 11, 22, tzinfo=timezone.utc),
    )
    ric_obs = datetime(2027, 1, 12, 5, 15, tzinfo=timezone.utc)
    ric_records.append(
        _record(
            ric_root,
            "SPY",
            "receipt",
            "ss-ric-1",
            {
                "event_id": "div-1",
                "actual_date": "2027-01-11",
                "observed_amount": 3,
                "receipt_id": "jan-receipt",
                "revision": "receipt-rev-1",
            },
            source="state_street",
            observed=ric_obs,
        )
    )
    observe_cmd = {
        "kind": "observe_ric",
        "inputs": {
            "ident": "div-1",
            "actual_date": "2027-01-11",
            "observed_date": "2027-01-11",
            "source_pin": PIN,
            "observed_amount": 3,
            "receipt_id": "jan-receipt",
            "revision": "receipt-rev-1",
        },
    }
    ric_bundle = _resolve(
        ric_root,
        ric_records,
        day=jan_day,
        cutoff=datetime(2027, 1, 12, 13, 30, tzinfo=timezone.utc),
    )
    with pytest.raises(CaptureError, match="dated evidence"):
        apply_c8_session_to_caller(ric_caller, ric_bundle, [observe_cmd])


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


def _january_ric() -> dict[str, Any]:
    return {
        **ENTITLEMENT,
        "issuer": "ric",
        "pay_date": "2027-01-11",
        "ric_facts": {
            "declaration": "2026-12-08",
            "record": "2026-12-10",
            "known_date": DAY,
            "earliest_cash_date": "2027-01-11",
        },
    }


def _observe_ric() -> dict[str, Any]:
    return {
        "kind": "observe_ric",
        "inputs": {
            "ident": "div-1",
            "actual_date": "2027-01-11",
            "observed_date": "2027-01-11",
            "source_pin": PIN,
            "observed_amount": 3,
            "receipt_id": "jan-receipt",
            "revision": "receipt-rev-1",
        },
    }


def _open_ric(caller: DurableCaller, item: dict[str, Any]) -> None:
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2026-10-01", "source_pin": PIN}},
    )
    caller.transact("opening-spy", _fill(day="2026-10-01", price=48))
    caller.transact("entitle", _entitle(item))


def test_january_paid_ric_uses_ex_date_tax_year(tmp_path: Path) -> None:
    item = _january_ric()
    caller = _caller(tmp_path, events=(item,))
    _open_ric(caller, item)
    funding_day = "2027-01-04"
    apply_c8_session_to_caller(
        caller, _session(tmp_path / "funding", funding_day), [_fund(funding_day)]
    )

    observe = _observe_ric()
    receipt_day = observe["inputs"]["observed_date"]
    receipt = {
        "event_id": "div-1",
        "actual_date": receipt_day,
        "observed_amount": 3,
        "receipt_id": "jan-receipt",
        "revision": "receipt-rev-1",
    }
    receipt_bundle = _session(tmp_path / "receipt", receipt_day, ("receipt", receipt))
    with pytest.raises(CaptureError, match="receipt terms"):
        apply_c8_session_to_caller(
            caller,
            receipt_bundle,
            [{**observe, "inputs": {**observe["inputs"], "observed_amount": 4}}],
        )
    observed = apply_c8_session_to_caller(caller, receipt_bundle, [observe])
    assert observed["cash"] == 906

    day = "2027-02-12"
    issuer = {
        "event_id": "div-1",
        "character": "unqualified",
        "tax_year": 2026,
        "revision": "tax-1",
    }
    command = {
        "kind": "classify_ric",
        "inputs": {
            "ident": "div-1",
            "available_date": day,
            "payment_date": day,
            "source_pin": PIN,
            "character": "unqualified",
            "classification_source": "state_street",
            "revision": "tax-1",
        },
    }
    wrong_year = _session(
        tmp_path / "wrong-year", day, ("classification", {**issuer, "tax_year": 2027})
    )
    with pytest.raises(CaptureError, match="tax year"):
        apply_c8_session_to_caller(caller, wrong_year, [command])
    assert caller.read() == observed
    bundle = _session(tmp_path / "classification", day, ("classification", issuer))
    result = apply_c8_session_to_caller(caller, bundle, [command])
    assert result["cash"] == pytest.approx(905.28)
    assert DurableCaller(caller.path, journal).read() == result


def test_in_year_ric_matches_nested_issuer_revision(tmp_path: Path) -> None:
    item = {**ENTITLEMENT, "issuer": "ric_in_year"}
    caller = _caller(tmp_path, events=(item,))
    caller.transact("opening-spy", _fill(day="2026-10-01", price=48))
    caller.transact("entitle", _entitle(item))
    caller.transact(
        "receive",
        {
            "kind": "receive",
            "inputs": {"ident": "div-1", "day": item["pay_date"], "source_pin": PIN},
        },
    )
    initial = caller.transact("fund", _fund("2027-01-04"))
    day = "2027-02-12"
    facts = {
        "eligible_fraction": 0.5,
        "available": day,
        "source": "state_street",
        "revision": "tax-1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    issuer = {"event_id": "div-1", "tax_year": 2026, "classification": facts, "revision": "tax-1"}
    command = {
        "kind": "classify_in_year_ric",
        "inputs": {
            "ident": "div-1",
            "classification": facts,
            "payment_date": day,
            "source_pin": PIN,
            "sales": [],
        },
    }
    wrong_revision = _session(
        tmp_path / "wrong-revision", day, ("classification", {**issuer, "revision": "tax-2"})
    )
    with pytest.raises(CaptureError, match="classification"):
        apply_c8_session_to_caller(caller, wrong_revision, [command])
    assert caller.read() == initial
    bundle = _session(tmp_path / "classification", day, ("classification", issuer))
    result = apply_c8_session_to_caller(caller, bundle, [command])
    assert result["cash"] == pytest.approx(905.415)
    assert DurableCaller(caller.path, journal).read() == result


@pytest.mark.parametrize("version", [1, 23])
def test_c8_session_requires_manifest_24(tmp_path: Path, version: int) -> None:
    caller = _caller(tmp_path, version=version)
    initial = caller.read()
    bundle = _session(tmp_path / "capture", DAY)
    audit = {"kind": "audit", "inputs": {"day": DAY, "source_pin": PIN}}
    with pytest.raises(CaptureError, match="manifest version 24"):
        apply_c8_session_to_caller(caller, bundle, [audit])
    assert caller.read() == initial


@pytest.mark.parametrize(
    ("kind", "binding"),
    [
        ("receive", None),
        ("observe_ric", None),
        ("classify", None),
        ("classify_ric", None),
        ("classify_in_year_ric", None),
        ("receive", []),
        ("receive", {}),
        ("receive", {"event_id": "div-1", "instrument": "SPY"}),
        ("receive", {"event_id": "div-1", "instrument": "SPY", "receipt_id": []}),
        ("receive", {"event_id": [], "instrument": "SPY", "receipt_id": "receipt-1"}),
        ("receive", {"event_id": "div-1", "instrument": "SPY", "tax_year": 2026}),
        ("fill", {"event_id": "div-1", "instrument": "SPY", "receipt_id": "receipt-1"}),
    ],
)
def test_journal_requires_kind_specific_settlement_binding(
    tmp_path: Path, kind: str, binding: Any
) -> None:
    caller = _caller(tmp_path, distribution=True)
    caller.transact("entitle", _entitle())
    initial = caller.read()
    path = tmp_path / "journal.json"
    saved = path.read_bytes()
    command = {
        "kind": kind,
        "inputs": {"ident": "div-1", "day": ENTITLEMENT["pay_date"], "source_pin": PIN},
    }
    with pytest.raises(ValueError, match="settlement binding"):
        journal.transact(path, "session", _journal_session(command, binding), initial["head"])
    assert path.read_bytes() == saved
    assert caller.read() == initial


def test_journal_rejects_malformed_settlement_inputs(tmp_path: Path) -> None:
    caller = _caller(tmp_path, distribution=True)
    caller.transact("entitle", _entitle())
    initial = caller.read()
    binding = {"event_id": "div-1", "instrument": "SPY", "receipt_id": "receipt-1"}
    command = _journal_session({"kind": "receive", "inputs": []}, binding)
    with pytest.raises(ValueError, match="malformed commands"):
        journal.transact(tmp_path / "journal.json", "session", command, initial["head"])
    assert caller.read() == initial


@pytest.mark.parametrize("c8_first", [False, True])
def test_receipt_id_cannot_be_shared_by_direct_and_c8_commands(
    tmp_path: Path, c8_first: bool
) -> None:
    ric = _january_ric()
    ordinary = {
        **ENTITLEMENT,
        "ident": "div-2",
        "economic_id": "div-2",
        "issuer": "non_ric_non_reit",
        "pay_date": "2027-01-11",
    }
    caller = _caller(tmp_path, events=(ric, ordinary))
    _open_ric(caller, ric)
    caller.transact("ordinary", _entitle(ordinary))
    caller.transact("fund", _fund("2027-01-04"))

    day = ordinary["pay_date"]
    receipt = {"event_id": "div-2", "actual_date": day, "receipt_id": "jan-receipt"}
    bundle = _session(tmp_path / "capture", day, ("receipt", receipt))
    command = {"kind": "receive", "inputs": {"ident": "div-2", "day": day, "source_pin": PIN}}
    if c8_first:
        initial = apply_c8_session_to_caller(caller, bundle, [command])
        with pytest.raises(journal.JournalBlocked) as stopped:
            caller.transact("observe", _observe_ric())
        assert stopped.value.result["cash"] == initial["cash"]
        assert caller.read()["blocked"] is True
    else:
        initial = caller.transact("observe", _observe_ric())
        with pytest.raises(CaptureError, match="Duplicate C8 receipt identity"):
            apply_c8_session_to_caller(caller, bundle, [command])
        assert caller.read() == initial


def test_funding_sale_requires_positive_finite_cost(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    initial = caller.transact("opening-spy", _fill(day=DAY, price=48))
    day = "2027-01-04"
    bundle = _session(tmp_path / "capture", day)
    sale = {"symbol": "SPY", "qty": 1, "price": 50, "date": day}
    for invalid in (sale, {**sale, "cost": 0}, {**sale, "cost": float("inf")}):
        with pytest.raises(CaptureError, match="funding sale cost"):
            apply_c8_session_to_caller(caller, bundle, [_fund(day, invalid)])
        assert caller.read() == initial
    result = apply_c8_session_to_caller(caller, bundle, [_fund(day, {**sale, "cost": 1})])
    assert result["cash"] == 952


@pytest.mark.parametrize("kind", ["begin_terminal", "terminal_liquidate"])
def test_terminal_sale_requires_cost_for_each_symbol(tmp_path: Path, kind: str) -> None:
    pending = kind == "begin_terminal"
    caller = _caller(tmp_path, distribution=pending)
    initial = caller.transact("opening-spy", _fill(day="2026-12-08", price=48))
    root = tmp_path / "capture"
    bundle = _resolve(root, _capture(root, dividend=DIVIDEND if pending else None))
    commands = [_entitle()] if pending else []
    inputs = {"prices": {"SPY": 52}, "day": DAY, "source_pin": PIN}
    for costs in ({}, {"SSO": 1}, {"SPY": 0}, {"SPY": float("nan")}):
        command = {"kind": kind, "inputs": {**inputs, "costs": costs}}
        with pytest.raises(CaptureError, match="terminal cost"):
            apply_c8_session_to_caller(caller, bundle, [*commands, command])
        assert caller.read() == initial
    command = {"kind": kind, "inputs": {**inputs, "costs": {"SPY": 1}}}
    result = apply_c8_session_to_caller(caller, bundle, [*commands, command])
    assert result["terminal_pending"] is pending
    assert result["cash"] == pytest.approx(1006 if pending else 1004.56)
