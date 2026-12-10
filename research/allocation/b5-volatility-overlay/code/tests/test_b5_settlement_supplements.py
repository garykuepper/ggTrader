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
AT = datetime(2027, 1, 4, 12, tzinfo=ET)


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
    monkeypatch.setattr(intake, "LOCK_PATH", tmp_path / "capture.lock")
    monkeypatch.setattr(intake, "LOCK_TIMEOUT", 0.05)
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
    with intake.LOCK_PATH.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="lock"):
            append(ledger)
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
                "2027-01-04T15:00:00-05:00",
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
        "--as-of",
        "2027-01-04T15:00:00-05:00",
    ]
    assert intake.main(args) == 0
    assert "div-1" in capsys.readouterr().out
    assert intake.main(args) == 0
    assert "No due receipts" in capsys.readouterr().out


def test_modeled_receipt_rejects_later_actual_date(ledger: tuple[Path, Path]) -> None:
    with pytest.raises(CaptureError, match="payable"):
        append(
            ledger, actual_date=date(2027, 1, 5), observed_at=datetime(2027, 1, 5, 12, tzinfo=ET)
        )
