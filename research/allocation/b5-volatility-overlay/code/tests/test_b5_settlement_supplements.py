"""Exercise modeled receipt intake against a synthetic capture ledger."""

import fcntl
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin, verify_ledger
from ggTrader.lab.etf_provider_adapter import resolve_b5_session_bundle
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import b5_settlement_supplements as intake  # noqa: E402

pytestmark = pytest.mark.study
ET = ZoneInfo("America/New_York")
DAY = date(2027, 1, 4)
AT = datetime(2027, 1, 4, 20, 20, tzinfo=ET)


def record(root: Path, symbol: str, kind: str, ident: str, row: dict, at: datetime) -> dict:
    """Append a synthetic source observation."""
    return capture_raw(
        root,
        instrument=symbol,
        record_kind=kind,
        source="massive",
        source_id=ident,
        observed_at=at,
        raw=json.dumps(row).encode(),
    )


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Create source evidence, a sidecar, and an isolated lock."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(intake, "_now", lambda: AT)
    root, pin_file = tmp_path / "ledger", tmp_path / "pin.json"
    before = datetime(2027, 1, 4, 8, tzinfo=ET)
    records = []
    for symbol in ("SPY", "BIL"):
        records.append(
            record(
                root,
                symbol,
                "price",
                str(DAY),
                {"session_date": str(DAY), "adjusted": False, "o": 100, "c": 100},
                datetime(2027, 1, 4, 20, 15, tzinfo=ET),
            )
        )
        for stream in ("distribution", "split"):
            records.append(
                record(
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
    records.append(
        record(
            root,
            "SPY",
            "distribution",
            "div-1",
            {
                "effective_date": "2026-12-24",
                "ex_dividend_date": "2026-12-24",
                "amount": 1.25,
                "cash_amount": 1.25,
                "pay_date": str(DAY),
            },
            before,
        )
    )
    records.append(
        record(root, "SPY", "payable", "div-1", {"event_id": "div-1", "pay_date": str(DAY)}, before)
    )
    pin_file.write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    return root, pin_file


def append(ledger: tuple[Path, Path], **changes: object) -> dict:
    """Append one receipt with overridable facts."""
    kwargs = {
        "instrument": "SPY",
        "event_id": "div-1",
        "actual_date": DAY,
        "observed_at": AT,
        "observed_per_share": 1.25,
        "receipt_id": "receipt-1",
        "revision": "v1",
    }
    kwargs.update(changes)
    return intake.append_b5_receipt(*ledger, **kwargs)


def test_receipt_appends_and_updates_sidecar(ledger: tuple[Path, Path]) -> None:
    pin = append(ledger)
    assert json.loads(ledger[1].read_text())["ledger_pin"] == pin
    row = verify_ledger(ledger[0], expected_pin=pin)[-1]
    assert json.loads((ledger[0] / row["raw_blob"]).read_bytes())["basis"] == "modeled_receipt"


def test_receipt_before_payable_date_rejected(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="payable"):
        append(ledger, actual_date=date(2027, 1, 3))


def test_receipt_for_unknown_event_rejected(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="payable"):
        append(ledger, event_id="unknown")


def test_duplicate_receipt_id_rejected(ledger: tuple[Path, Path]) -> None:
    append(ledger)
    with pytest.raises(CaptureError, match="receipt"):
        append(ledger)


def test_append_holds_capture_lock(ledger: tuple[Path, Path]) -> None:
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    with (ledger[0].parent / "ggtrader-b5-capture.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="lock"):
            with intake.capture_lock(ledger[0], timeout=0.05):
                pass
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_replayed_bundle_contains_receipt(ledger: tuple[Path, Path]) -> None:
    pin = append(ledger)
    bundle = resolve_b5_session_bundle(
        ledger[0],
        expected_pin=pin,
        instruments=("SPY", "BIL"),
        session_date=DAY,
        open_decision_at=datetime(2027, 1, 4, 9, tzinfo=ET),
        close_decision_at=datetime(2027, 1, 4, 20, 30, tzinfo=ET),
    )
    assert [row["receipt_id"] for row in bundle.evening_actions.receipts] == ["receipt-1"]
    assert not bundle.morning_actions.receipts


def test_auto_dry_run_does_not_write(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture
) -> None:
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    assert (
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--dry-run",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--as-of",
                "2027-01-04T20:20:00-05:00",
            ]
        )
        == 0
    )
    assert "div-1" in capsys.readouterr().out
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_modeled_receipt_rejects_wrong_amount(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="amount"):
        append(ledger, observed_per_share=2.0)


def test_auto_appends_due_receipt_once(
    ledger: tuple[Path, Path], capsys: pytest.CaptureFixture
) -> None:
    args = [
        "--mode",
        "receipt",
        "--auto-from-payable",
        "--ledger-root",
        str(ledger[0]),
        "--ledger-pin",
        str(ledger[1]),
    ]
    assert intake.main(args) == 0
    assert "div-1" in capsys.readouterr().out
    assert intake.main(args) == 0
    assert "No due receipts" in capsys.readouterr().out


def test_modeled_receipt_rejects_later_actual_date(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(intake, "_now", lambda: datetime(2027, 1, 5, 12, tzinfo=ET))
    with pytest.raises(CaptureError, match="payable"):
        append(
            ledger,
            actual_date=date(2027, 1, 5),
            observed_at=datetime(2027, 1, 5, 12, tzinfo=ET),
        )


def test_auto_rejects_manual_flags(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(SystemExit):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--dry-run",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--instrument",
                "SPY",
            ]
        )


def test_live_write_rejects_as_of(ledger: tuple[Path, Path]) -> None:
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
                "--as-of",
                "2027-01-04T15:00:00-05:00",
            ]
        )


def test_backdated_observation_is_rejected(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="latest|backdat"):
        append(ledger, observed_at=datetime(2027, 1, 4, 12, tzinfo=ET))


def test_future_observation_is_rejected(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="future|current"):
        append(ledger, observed_at=datetime(2099, 1, 4, 12, tzinfo=ET))


def test_corrected_payable_revision_allows_intake(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        record(
            ledger[0],
            "SPY",
            "payable",
            "div-1",
            {
                "event_id": "div-1",
                "pay_date": "2027-01-05",
            },
            datetime(2027, 1, 4, 10, tzinfo=ET),
        )
    )
    records.append(
        record(
            ledger[0],
            "SPY",
            "distribution",
            "div-1",
            {
                "cash_amount": 1.25,
                "pay_date": "2027-01-05",
            },
            datetime(2027, 1, 4, 10, tzinfo=ET),
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    candidates = intake._candidates(ledger[0], records, datetime(2027, 1, 5, 12, tzinfo=ET))
    assert candidates[0]["actual_date"] == date(2027, 1, 5)
    monkeypatch.setattr(intake, "_now", lambda: datetime(2027, 1, 5, 12, tzinfo=ET))
    pin = append(
        ledger, actual_date=date(2027, 1, 5), observed_at=datetime(2027, 1, 5, 12, tzinfo=ET)
    )
    assert verify_ledger(ledger[0], expected_pin=pin)[-1]["record_kind"] == "receipt"


def test_malformed_pay_date_fails_closed(ledger: tuple[Path, Path]) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        record(
            ledger[0],
            "SPY",
            "payable",
            "div-1",
            {
                "event_id": "div-1",
                "pay_date": "bad",
            },
            datetime(2027, 1, 4, 10, tzinfo=ET),
        )
    )
    with pytest.raises(CaptureError, match="payable date"):
        intake._candidates(ledger[0], records, datetime(2027, 1, 5, 12, tzinfo=ET))


def test_directory_lock_is_obeyed(ledger: tuple[Path, Path]) -> None:
    import os

    descriptor = os.open(ledger[0], os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="lock"):
            with intake.capture_lock(ledger[0], timeout=0.05):
                pass
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("amount", [True, "1.25", float("nan")])
def test_receipt_rejects_invalid_amount(ledger: tuple[Path, Path], amount: object) -> None:
    with pytest.raises(CaptureError, match="amount"):
        append(ledger, observed_per_share=amount)


def test_sidecar_timestamp_is_utc(ledger: tuple[Path, Path]) -> None:
    append(ledger)
    assert json.loads(ledger[1].read_text())["updated_at"].endswith("+00:00")


def test_mismatched_distribution_pay_date_fails_closed(ledger: tuple[Path, Path]) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        record(
            ledger[0],
            "SPY",
            "distribution",
            "div-1",
            {
                "cash_amount": 1.25,
                "pay_date": "2027-01-05",
            },
            datetime(2027, 1, 4, 10, tzinfo=ET),
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    with pytest.raises(CaptureError, match="dates disagree"):
        append(ledger)
    with pytest.raises(CaptureError, match="dates disagree"):
        intake._candidates(ledger[0], records, AT)


def test_non_object_payable_fails_closed(ledger: tuple[Path, Path]) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(record(ledger[0], "SPY", "payable", "div-1", [], AT))
    with pytest.raises(CaptureError, match="payable"):
        intake._candidates(ledger[0], records, AT)


def test_decimal_receipt_amount_is_serialized(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    monkeypatch.setattr(intake, "_now", lambda: AT)
    pin = append(ledger, observed_per_share=Decimal("1.25"))
    assert verify_ledger(ledger[0], expected_pin=pin)[-1]["record_kind"] == "receipt"


def test_receipt_rejects_old_observation(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(intake, "_now", lambda: datetime(2027, 1, 4, 20, 30, tzinfo=ET))
    with pytest.raises(CaptureError, match="5 minutes"):
        append(ledger)


def test_append_itself_fails_when_lock_is_held(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_lock = intake.capture_lock
    monkeypatch.setattr(intake, "capture_lock", lambda root: real_lock(root, timeout=0.05))
    before = (ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes()
    with (ledger[0].parent / "ggtrader-b5-capture.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="lock"):
            append(ledger)
    assert before == ((ledger[0] / "observations.jsonl").read_bytes(), ledger[1].read_bytes())


def test_dry_run_rejects_backdated_observation(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="latest|backdat|5 minutes"):
        intake.main(
            [
                "--mode",
                "receipt",
                "--auto-from-payable",
                "--dry-run",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
                "--as-of",
                "2027-01-04T15:00:00-05:00",
            ]
        )


def test_pin_write_failure_has_recovery_hint(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(intake, "_now", lambda: AT)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk error")

    monkeypatch.setattr(intake, "write_json", fail)
    with pytest.raises(CaptureError, match="recover-interrupted-pin"):
        append(ledger)


def test_duplicate_cross_source_payable_rejected(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(intake, "_now", lambda: AT)
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        capture_raw(
            ledger[0],
            instrument="SPY",
            record_kind="payable",
            source=intake._B5_ISSUERS["SPY"],
            source_id="issuer-1",
            observed_at=AT,
            raw=json.dumps({"event_id": "div-1", "pay_date": str(DAY)}).encode(),
        )
    )
    ledger[1].write_text(json.dumps({"ledger_pin": ledger_pin(records)}))
    with pytest.raises(CaptureError, match="duplicate"):
        append(ledger)


@pytest.mark.parametrize("event", [None, [], "", " bad "])
def test_invalid_payable_event_id_fails_closed(ledger: tuple[Path, Path], event: object) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        record(ledger[0], "SPY", "payable", "bad", {"event_id": event, "pay_date": str(DAY)}, AT)
    )
    with pytest.raises(CaptureError, match="event"):
        intake._candidates(ledger[0], records, AT)


def test_issuer_payable_requires_explicit_event_id(ledger: tuple[Path, Path]) -> None:
    records = verify_ledger(ledger[0], expected_pin=json.loads(ledger[1].read_text())["ledger_pin"])
    records.append(
        capture_raw(
            ledger[0],
            instrument="SPY",
            record_kind="payable",
            source=intake._B5_ISSUERS["SPY"],
            source_id="issuer-1",
            observed_at=AT,
            raw=json.dumps({"pay_date": str(DAY)}).encode(),
        )
    )
    with pytest.raises(CaptureError, match="event"):
        intake._candidates(ledger[0], records, AT)


def test_cli_samples_clock_after_lock_acquired(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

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
                "--dry-run",
                "--ledger-root",
                str(ledger[0]),
                "--ledger-pin",
                str(ledger[1]),
            ]
        )
        == 0
    )


def test_post_append_verification_failure_has_recovery_hint(
    ledger: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_verify = intake.verify_ledger
    calls = 0

    def verify(root: Path, *, expected_pin: dict) -> list[dict]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CaptureError("verification failed")
        return real_verify(root, expected_pin=expected_pin)

    monkeypatch.setattr(intake, "verify_ledger", verify)
    with pytest.raises(CaptureError, match="recover-interrupted-pin"):
        append(ledger)
