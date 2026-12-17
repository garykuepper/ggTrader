"""Exercise modeled C8 payout receipt intake against a synthetic capture ledger."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin, verify_ledger
from ggTrader.lab.etf_provider_adapter import resolve_c8_session_bundle
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import c8_settlement_supplements as intake  # noqa: E402

pytestmark = pytest.mark.study
ET = ZoneInfo("America/New_York")
DAY = date(2027, 1, 4)
AT = datetime(2027, 1, 4, 20, 35, tzinfo=ET)
MODELED_LABEL = "modeled receipt, not a bank deposit"


def _record(
    root: Path,
    symbol: str,
    kind: str,
    ident: str,
    row: Any,
    at: datetime,
    *,
    source: str = "massive",
) -> dict[str, Any]:
    """Append a synthetic source observation."""
    return capture_raw(
        root,
        instrument=symbol,
        record_kind=kind,
        source=source,
        source_id=ident,
        observed_at=at,
        raw=json.dumps(row).encode(),
    )


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Create C8 SPY/SSO source evidence, a sidecar pin, and an isolated runtime lock."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(intake, "_now", lambda: AT)
    root, pin_file = tmp_path / "ledger", tmp_path / "pin.json"
    before = datetime(2027, 1, 4, 20, 30, tzinfo=ET)
    ex_captured = datetime(2026, 12, 18, 20, 30, tzinfo=ET)
    records = []
    records.append(
        _record(
            root,
            "SPY",
            "distribution",
            "div-1",
            {
                "event_id": "div-1",
                "effective_date": "2026-12-18",
                "ex_dividend_date": "2026-12-18",
                "amount": 1.25,
                "cash_amount": 1.25,
                "pay_date": str(DAY),
            },
            ex_captured,
        )
    )
    records.append(
        _record(
            root,
            "SPY",
            "payable",
            "div-1",
            {"event_id": "div-1", "pay_date": str(DAY)},
            ex_captured,
            source="state_street",
        )
    )
    for symbol in ("SPY", "SSO"):
        records.append(
            _record(
                root,
                symbol,
                "price",
                str(DAY),
                {"session_date": str(DAY), "adjusted": False, "o": 100.0, "c": 100.5},
                before,
            )
        )
        for stream in ("distribution", "split"):
            records.append(
                _record(
                    root,
                    symbol,
                    "action_coverage",
                    f"{stream}:{DAY}",
                    {
                        "stream": stream,
                        "start_date": str(DAY),
                        "end_date": str(DAY),
                        "complete": True,
                        "events": [],
                    },
                    before,
                )
            )
    pin_file.write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    return root, pin_file


def _append(ledger: tuple[Path, Path], **changes: Any) -> dict[str, Any]:
    """Append one C8 receipt with overridable facts."""
    kwargs: dict[str, Any] = {
        "instrument": "SPY",
        "event_id": "div-1",
        "actual_date": DAY,
        "observed_at": AT,
        "observed_per_share": 1.25,
        "receipt_id": "receipt-1",
        "revision": "v1",
    }
    kwargs.update(changes)
    return intake.append_c8_receipt(*ledger, **kwargs)


def test_receipt_appends_and_updates_sidecar(ledger: tuple[Path, Path]) -> None:
    """Appending a valid SPY receipt updates the sidecar pin and writes the modeled label."""
    pin = _append(ledger)
    assert json.loads(ledger[1].read_text())["ledger_pin"] == pin
    row = verify_ledger(ledger[0], expected_pin=pin)[-1]
    assert row["record_kind"] == "receipt"
    assert row["source"] == "state_street"
    payload = json.loads((ledger[0] / row["raw_blob"]).read_bytes())
    assert payload["basis"] == "modeled_receipt"
    assert payload["label"] == MODELED_LABEL
    assert payload["event_id"] == "div-1"
    assert payload["receipt_id"] == "receipt-1"


def test_sso_receipt_uses_proshares_source_and_label(ledger: tuple[Path, Path]) -> None:
    """SSO receipts record ProShares as the approved issuer and carry the modeled label."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    before = datetime(2027, 1, 4, 20, 31, tzinfo=ET)
    records.append(
        _record(
            ledger[0],
            "SSO",
            "distribution",
            "sso-div-1",
            {
                "event_id": "sso-div-1",
                "effective_date": "2026-12-23",
                "ex_dividend_date": "2026-12-23",
                "amount": 0.42,
                "cash_amount": 0.42,
                "pay_date": str(DAY),
            },
            before,
        )
    )
    records.append(
        _record(
            ledger[0],
            "SSO",
            "payable",
            "sso-div-1",
            {"event_id": "sso-div-1", "pay_date": str(DAY)},
            before,
            source="proshares",
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    pin = _append(
        ledger,
        instrument="SSO",
        event_id="sso-div-1",
        observed_per_share=0.42,
        receipt_id="sso-receipt-1",
    )
    row = verify_ledger(ledger[0], expected_pin=pin)[-1]
    assert row["source"] == "proshares"
    payload = json.loads((ledger[0] / row["raw_blob"]).read_bytes())
    assert payload["basis"] == "modeled_receipt"
    assert payload["label"] == MODELED_LABEL


def test_receipt_before_payable_date_rejected(ledger: tuple[Path, Path]) -> None:
    """A receipt dated before the published payable date is rejected."""
    with pytest.raises(CaptureError, match="payable"):
        _append(ledger, actual_date=date(2027, 1, 3))


def test_receipt_observed_before_its_actual_date_rejected(ledger: tuple[Path, Path]) -> None:
    """A receipt dated after the observation day is rejected before any payable lookup."""
    with pytest.raises(CaptureError, match="before its actual date"):
        _append(ledger, actual_date=date(2027, 1, 5))


def test_payable_from_the_wrong_issuer_is_ignored(ledger: tuple[Path, Path]) -> None:
    """An SSO payable tagged with the SPY issuer (state_street) is not approved evidence."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    at = datetime(2026, 12, 18, 20, 31, tzinfo=ET)
    for kind, row, source in (
        ("payable", {"event_id": "sso-1", "pay_date": str(DAY)}, "state_street"),
        (
            "distribution",
            {"event_id": "sso-1", "cash_amount": 0.5, "pay_date": str(DAY)},
            "massive",
        ),
    ):
        records.append(_record(ledger[0], "SSO", kind, "sso-1", row, at, source=source))
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    with pytest.raises(CaptureError, match="payable"):
        _append(ledger, instrument="SSO", event_id="sso-1", observed_per_share=0.5)


def test_receipt_for_unknown_event_rejected(ledger: tuple[Path, Path]) -> None:
    """A receipt for an event without captured payable evidence is rejected."""
    with pytest.raises(CaptureError, match="payable"):
        _append(ledger, event_id="unknown")


def test_duplicate_receipt_id_rejected(ledger: tuple[Path, Path]) -> None:
    """Reusing a receipt ID or recording a second receipt for the same event fails closed."""
    _append(ledger)
    with pytest.raises(CaptureError, match="receipt"):
        _append(ledger)
    with pytest.raises(CaptureError, match="receipt"):
        _append(ledger, receipt_id="receipt-2")


def test_append_holds_capture_lock(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """append_c8_receipt acquires the C8 runtime capture lock and leaves the ledger intact."""
    real_lock = intake.capture_lock
    monkeypatch.setattr(intake, "capture_lock", lambda root: real_lock(root, timeout=0.05))
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    with (ledger[0].parent / "ggtrader-c8-capture.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(TimeoutError, match="lock"):
                _append(ledger)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_directory_lock_is_obeyed(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holding the ledger directory lock blocks append_c8_receipt."""
    real_lock = intake.capture_lock
    monkeypatch.setattr(intake, "capture_lock", lambda root: real_lock(root, timeout=0.05))
    descriptor = os.open(ledger[0], os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="lock"):
            _append(ledger)
    finally:
        os.close(descriptor)


def test_replayed_bundle_contains_receipt(ledger: tuple[Path, Path]) -> None:
    """resolve_c8_session_bundle surfaces the appended receipt at and after its cutoff."""
    pin = _append(ledger)
    earlier = resolve_c8_session_bundle(
        ledger[0],
        expected_pin=pin,
        instruments=("SPY", "SSO"),
        session_date=DAY,
        decision_at=datetime(2027, 1, 4, 20, 30, tzinfo=ET),
    )
    assert not [row for row in earlier.distributions if row.get("record_kind") == "receipt"]

    bundle = resolve_c8_session_bundle(
        ledger[0],
        expected_pin=pin,
        instruments=("SPY", "SSO"),
        session_date=DAY,
        decision_at=datetime(2027, 1, 4, 20, 40, tzinfo=ET),
    )
    receipts = [row for row in bundle.distributions if row.get("record_kind") == "receipt"]
    assert [row["receipt_id"] for row in receipts] == ["receipt-1"]
    assert receipts[0]["basis"] == "modeled_receipt"
    assert receipts[0]["label"] == MODELED_LABEL


def test_auto_default_is_dry_run_and_writes_nothing(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Running --auto-from-payable without --commit prints proposals and writes nothing."""
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    exit_code = intake.main(
        [
            "--mode",
            "receipt",
            "--auto-from-payable",
            "--ledger-root",
            str(ledger[0]),
            "--ledger-pin",
            str(ledger[1]),
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "div-1" in out
    assert MODELED_LABEL in out
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_auto_proposes_nothing_before_payable_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is proposed when every captured payout's payable date is still in the future."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    now = datetime(2026, 12, 18, 20, 35, tzinfo=ET)
    monkeypatch.setattr(intake, "_now", lambda: now)
    root, pin_file = tmp_path / "future_ledger", tmp_path / "future_pin.json"
    captured_at = datetime(2026, 12, 18, 20, 30, tzinfo=ET)
    records = [
        _record(
            root,
            "SPY",
            "distribution",
            "spy-q4",
            {
                "event_id": "spy-q4",
                "effective_date": "2026-12-18",
                "ex_dividend_date": "2026-12-18",
                "amount": 1.85,
                "cash_amount": 1.85,
                "pay_date": "2027-01-29",
            },
            captured_at,
        ),
        _record(
            root,
            "SPY",
            "payable",
            "spy-q4",
            {"event_id": "spy-q4", "pay_date": "2027-01-29"},
            captured_at,
            source="state_street",
        ),
    ]
    pin_file.write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    before = (root / "observations.jsonl").read_bytes(), pin_file.read_bytes()

    for extra in ([], ["--commit"]):
        assert (
            intake.main(
                [
                    "--mode",
                    "receipt",
                    "--auto-from-payable",
                    "--ledger-root",
                    str(root),
                    "--ledger-pin",
                    str(pin_file),
                    *extra,
                ]
            )
            == 0
        )
        assert "No due receipts." in capsys.readouterr().out
    assert before == ((root / "observations.jsonl").read_bytes(), pin_file.read_bytes())


def test_auto_commit_appends_due_receipt_once(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Explicit --commit appends due receipts once and becomes a no-op on rerun."""
    args = [
        "--mode",
        "receipt",
        "--auto-from-payable",
        "--commit",
        "--ledger-root",
        str(ledger[0]),
        "--ledger-pin",
        str(ledger[1]),
    ]
    assert intake.main(args) == 0
    first_out = capsys.readouterr().out
    assert "div-1" in first_out
    assert MODELED_LABEL in first_out
    assert intake.main(args) == 0
    assert "No due receipts." in capsys.readouterr().out


def test_auto_commit_handles_multiple_due_instruments(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """--auto-from-payable --commit appends both SPY and SSO when both are due."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    before = datetime(2027, 1, 4, 20, 31, tzinfo=ET)
    records.append(
        _record(
            ledger[0],
            "SSO",
            "distribution",
            "sso-div-1",
            {
                "event_id": "sso-div-1",
                "effective_date": "2026-12-23",
                "ex_dividend_date": "2026-12-23",
                "amount": 0.42,
                "cash_amount": 0.42,
                "pay_date": str(DAY),
            },
            before,
        )
    )
    records.append(
        _record(
            ledger[0],
            "SSO",
            "payable",
            "sso-div-1",
            {"event_id": "sso-div-1", "pay_date": str(DAY)},
            before,
            source="proshares",
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    assert (
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--commit",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "div-1" in out
    assert "sso-div-1" in out
    updated = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    receipt_sources = {
        (r["instrument"], r["source"]) for r in updated if r["record_kind"] == "receipt"
    }
    assert receipt_sources == {("SPY", "state_street"), ("SSO", "proshares")}


def test_manual_mode_default_dry_run_and_commit(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Manual receipt mode is also a dry run by default and writes only with --commit."""
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    base_args = [
        "--mode",
        "receipt",
        "--ledger-root",
        str(ledger[0]),
        "--ledger-pin",
        str(ledger[1]),
        "--instrument",
        "SPY",
        "--event-id",
        "div-1",
        "--actual-date",
        str(DAY),
        "--observed-per-share",
        "1.25",
        "--receipt-id",
        "manual-1",
        "--revision",
        "v1",
    ]
    assert intake.main(base_args) == 0
    assert "manual-1" in capsys.readouterr().out
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())

    assert intake.main([*base_args, "--commit"]) == 0
    assert "manual-1" in capsys.readouterr().out
    assert before != ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_modeled_receipt_rejects_wrong_amount(ledger: tuple[Path, Path]) -> None:
    """A receipt amount disagreeing with the captured distribution fails closed."""
    with pytest.raises(CaptureError, match="amount"):
        _append(ledger, observed_per_share=2.0)


def test_modeled_receipt_rejects_later_actual_date(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A modeled receipt must be dated on the payable date, not later."""
    monkeypatch.setattr(intake, "_now", lambda: datetime(2027, 1, 5, 12, tzinfo=ET))
    with pytest.raises(CaptureError, match="payable"):
        _append(
            ledger,
            actual_date=date(2027, 1, 5),
            observed_at=datetime(2027, 1, 5, 12, tzinfo=ET),
        )


def test_rejects_non_c8_instrument(ledger: tuple[Path, Path]) -> None:
    """Non-C8 instruments such as BIL are rejected."""
    with pytest.raises(CaptureError, match="identity"):
        _append(ledger, instrument="BIL")


def test_auto_rejects_manual_flags(ledger: tuple[Path, Path]) -> None:
    """--auto-from-payable cannot be combined with manual receipt flags."""
    with pytest.raises(SystemExit):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--instrument",
                "SPY",
            ]
        )


def test_commit_rejects_as_of(ledger: tuple[Path, Path]) -> None:
    """--as-of is rejected when --commit is set."""
    with pytest.raises(SystemExit):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--commit",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--as-of",
                "2027-01-04T20:35:00-05:00",
            ]
        )


def test_commit_and_dry_run_mutually_exclusive(ledger: tuple[Path, Path]) -> None:
    """--commit and --dry-run cannot be passed together."""
    with pytest.raises(SystemExit):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--commit",
                "--dry-run",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
            ]
        )


def test_backdated_observation_is_rejected(ledger: tuple[Path, Path]) -> None:
    """Observation timestamps earlier than the latest ledger record are rejected."""
    with pytest.raises(CaptureError, match="latest|backdat"):
        _append(ledger, observed_at=datetime(2027, 1, 4, 12, tzinfo=ET))


def test_future_observation_is_rejected(ledger: tuple[Path, Path]) -> None:
    """Observation timestamps later than the current clock are rejected."""
    with pytest.raises(CaptureError, match="future|current"):
        _append(ledger, observed_at=datetime(2099, 1, 4, 12, tzinfo=ET))


def test_receipt_rejects_old_observation(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observation timestamps older than 5 minutes are rejected."""
    monkeypatch.setattr(intake, "_now", lambda: datetime(2027, 1, 4, 20, 45, tzinfo=ET))
    with pytest.raises(CaptureError, match="5 minutes"):
        _append(ledger)


def test_dry_run_rejects_backdated_observation(ledger: tuple[Path, Path]) -> None:
    """Dry-run validation still rejects backdated --as-of timestamps."""
    with pytest.raises(CaptureError, match="latest|backdat|5 minutes"):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--as-of",
                "2027-01-04T15:00:00-05:00",
            ]
        )


def test_corrected_payable_revision_allows_intake(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer payable and distribution revision supersedes the earlier pay_date."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    revised_at = datetime(2027, 1, 4, 20, 32, tzinfo=ET)
    records.append(
        _record(
            ledger[0],
            "SPY",
            "payable",
            "div-1",
            {"event_id": "div-1", "pay_date": "2027-01-05"},
            revised_at,
            source="state_street",
        )
    )
    records.append(
        _record(
            ledger[0],
            "SPY",
            "distribution",
            "div-1",
            {"event_id": "div-1", "cash_amount": 1.25, "pay_date": "2027-01-05"},
            revised_at,
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    assert intake._candidates(ledger[0], records, AT) == []
    with pytest.raises(CaptureError, match="payable"):
        _append(ledger, actual_date=DAY)
    next_day = datetime(2027, 1, 5, 12, tzinfo=ET)
    candidates = intake._candidates(ledger[0], records, next_day)
    assert candidates[0]["actual_date"] == date(2027, 1, 5)
    monkeypatch.setattr(intake, "_now", lambda: next_day)
    pin = _append(ledger, actual_date=date(2027, 1, 5), observed_at=next_day)
    assert verify_ledger(ledger[0], expected_pin=pin)[-1]["record_kind"] == "receipt"


def test_malformed_pay_date_fails_closed(ledger: tuple[Path, Path]) -> None:
    """Malformed payable dates fail closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        _record(
            ledger[0],
            "SPY",
            "payable",
            "div-1",
            {"event_id": "div-1", "pay_date": "bad"},
            datetime(2027, 1, 4, 20, 32, tzinfo=ET),
            source="state_street",
        )
    )
    with pytest.raises(CaptureError, match="payable date"):
        intake._candidates(ledger[0], records, datetime(2027, 1, 5, 12, tzinfo=ET))


def test_mismatched_distribution_pay_date_fails_closed(ledger: tuple[Path, Path]) -> None:
    """Disagreement between distribution and payable pay dates fails closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        _record(
            ledger[0],
            "SPY",
            "distribution",
            "div-1",
            {"event_id": "div-1", "cash_amount": 1.25, "pay_date": "2027-01-05"},
            datetime(2027, 1, 4, 20, 32, tzinfo=ET),
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    with pytest.raises(CaptureError, match="dates disagree"):
        _append(ledger)
    with pytest.raises(CaptureError, match="dates disagree"):
        intake._candidates(ledger[0], records, AT)


def test_non_object_payable_fails_closed(ledger: tuple[Path, Path]) -> None:
    """Non-object payable JSON blobs fail closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(_record(ledger[0], "SPY", "payable", "div-1", [], AT, source="state_street"))
    with pytest.raises(CaptureError, match="payable"):
        intake._candidates(ledger[0], records, AT)


@pytest.mark.parametrize("amount", [True, "1.25", float("nan"), 0.0, -1.25])
def test_receipt_rejects_invalid_amount(ledger: tuple[Path, Path], amount: Any) -> None:
    """Boolean, string, nonfinite, zero, and negative amounts fail closed."""
    with pytest.raises(CaptureError, match="amount"):
        _append(ledger, observed_per_share=amount)


def test_decimal_receipt_amount_is_serialized(ledger: tuple[Path, Path]) -> None:
    """Decimal per-share amounts serialize cleanly as finite JSON floats."""
    pin = _append(ledger, observed_per_share=Decimal("1.25"))
    assert verify_ledger(ledger[0], expected_pin=pin)[-1]["record_kind"] == "receipt"


def test_sidecar_timestamp_is_utc(ledger: tuple[Path, Path]) -> None:
    """The updated sidecar records a UTC updated_at timestamp."""
    _append(ledger)
    assert json.loads(ledger[1].read_text())["updated_at"].endswith("+00:00")


def test_pin_write_failure_reports_recovery_guidance(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pin-file write error after append raises a clear recovery error."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk error")

    monkeypatch.setattr(intake, "write_json", fail)
    with pytest.raises(CaptureError, match="pin update or verification failed"):
        _append(ledger)


def test_post_append_verification_failure_reports_recovery_guidance(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A post-append verification error raises a clear recovery error."""
    real_verify = intake.verify_ledger
    calls = 0

    def verify(root: Path, *, expected_pin: dict[str, Any]) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CaptureError("verification failed")
        return real_verify(root, expected_pin=expected_pin)

    monkeypatch.setattr(intake, "verify_ledger", verify)
    with pytest.raises(CaptureError, match="pin update or verification failed"):
        _append(ledger)


def test_duplicate_cross_source_payable_rejected(ledger: tuple[Path, Path]) -> None:
    """Two payable records for the same event from different sources fail closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        _record(
            ledger[0],
            "SPY",
            "payable",
            "div-1",
            {"event_id": "div-1", "pay_date": str(DAY)},
            AT,
            source="massive",
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    with pytest.raises(CaptureError, match="duplicate"):
        _append(ledger)


@pytest.mark.parametrize("event", [None, [], "", " bad "])
def test_invalid_payable_event_id_fails_closed(ledger: tuple[Path, Path], event: Any) -> None:
    """Invalid economic event IDs in payable rows fail closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        _record(
            ledger[0],
            "SPY",
            "payable",
            "bad",
            {"event_id": event, "pay_date": str(DAY)},
            AT,
            source="state_street",
        )
    )
    with pytest.raises(CaptureError, match="event"):
        intake._candidates(ledger[0], records, AT)


def test_issuer_payable_requires_explicit_event_id(ledger: tuple[Path, Path]) -> None:
    """Issuer payable rows without an explicit event_id fail closed."""
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        _record(
            ledger[0],
            "SPY",
            "payable",
            "issuer-1",
            {"pay_date": str(DAY)},
            AT,
            source="state_street",
        )
    )
    with pytest.raises(CaptureError, match="event"):
        intake._candidates(ledger[0], records, AT)


def test_cli_samples_clock_after_lock_acquired(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() samples the current clock only after acquiring the capture lock."""
    acquired = False
    real_lock = intake.capture_lock

    @contextmanager
    def lock(root: Path):
        nonlocal acquired
        with real_lock(root):
            acquired = True
            yield

    def clock() -> datetime:
        assert acquired
        return AT

    monkeypatch.setattr(intake, "capture_lock", lock)
    monkeypatch.setattr(intake, "_now", clock)
    assert (
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
            ]
        )
        == 0
    )


def test_cli_help_exits_zero() -> None:
    """Running main(['--help']) exits cleanly with status 0."""
    with pytest.raises(SystemExit) as exc:
        intake.main(["--help"])
    assert exc.value.code == 0


def test_appended_receipt_clears_overdue_check(ledger: tuple[Path, Path]) -> None:
    """A receipt appended by append_c8_receipt clears c8_ledger_check's overdue flag."""
    import c8_ledger_check as check_module

    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    blobs = {
        rec["record_sha256"]: (ledger[0] / rec["raw_blob"]).read_bytes()
        for rec in records
        if rec["record_kind"] in ("distribution", "payable", "receipt")
    }
    assert any(
        "receipt intake overdue: SPY div-1" in issue
        for issue in check_module._check_overdue_receipts(records, blobs, date(2027, 1, 5))
    )

    pin = _append(ledger)
    updated = verify_ledger(ledger[0], expected_pin=pin)
    updated_blobs = {
        rec["record_sha256"]: (ledger[0] / rec["raw_blob"]).read_bytes()
        for rec in updated
        if rec["record_kind"] in ("distribution", "payable", "receipt")
    }
    assert check_module._check_overdue_receipts(updated, updated_blobs, date(2027, 1, 5)) == []
