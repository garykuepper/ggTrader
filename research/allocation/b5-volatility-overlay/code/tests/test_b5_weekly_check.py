"""Exercise the weekly check against synthetic captured records."""

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import b5_weekly_check
import pytest

from ggTrader.lab.etf_capture import capture_raw, ledger_pin

pytestmark = pytest.mark.study


@pytest.fixture
def ledger(tmp_path: Path) -> dict:
    """Create two complete synthetic sessions and a pinned file."""
    root = tmp_path / "ledger"
    records = []
    for day in ("2026-12-09", "2026-12-10"):
        for symbol in ("SPY", "BIL"):
            records.append(
                capture_raw(
                    root,
                    instrument=symbol,
                    record_kind="price",
                    source="massive",
                    source_id=day,
                    observed_at=datetime.fromisoformat(f"{day}T20:20:00-05:00"),
                    raw=b"synthetic price",
                )
            )
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(ledger_pin(records)))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pinned.py").write_text("original")
    registration = tmp_path / "registration.json"
    registration.write_text(
        json.dumps(
            {"provenance": {"code_sha256": {"pinned.py": hashlib.sha256(b"original").hexdigest()}}}
        )
    )
    return {
        "ledger_root": root,
        "pin_file": pin,
        "registration": registration,
        "repo_root": repo,
        "today": date(2026, 12, 11),
        "records": records,
    }


def check(ledger: dict) -> list[str]:
    """Run the check with the fixture's paths."""
    return b5_weekly_check.check_ledger(**{k: v for k, v in ledger.items() if k != "records"})


def test_clean_ledger_reports_no_problems(ledger: dict) -> None:
    assert check(ledger) == []


def test_missing_nyse_session_is_reported(ledger: dict) -> None:
    records = ledger["records"][:2]
    root = ledger["ledger_root"]
    (root / "observations.jsonl").write_bytes(
        b"".join((root / "observations.jsonl").read_bytes().splitlines(keepends=True)[:2])
    )
    ledger["pin_file"].write_text(json.dumps(ledger_pin(records)))
    assert any("2026-12-10" in issue for issue in check(ledger))


def test_pin_mismatch_is_reported(ledger: dict) -> None:
    ledger["pin_file"].write_text(json.dumps(ledger_pin([])))
    assert any("pin" in issue.lower() for issue in check(ledger))


def test_late_stamped_record_is_reported(ledger: dict) -> None:
    record = capture_raw(
        ledger["ledger_root"],
        instrument="SPY",
        record_kind="price",
        source="massive",
        source_id="2026-12-11",
        observed_at=datetime(2026, 12, 14, 15, tzinfo=timezone.utc),
        raw=b"late",
    )
    ledger["pin_file"].write_text(json.dumps(ledger_pin(ledger["records"] + [record])))
    ledger["today"] = date(2026, 12, 15)
    assert any("2026-12-11" in issue and "late" in issue.lower() for issue in check(ledger))


def test_changed_pinned_file_hash_is_reported(ledger: dict) -> None:
    (ledger["repo_root"] / "pinned.py").write_text("changed")
    assert any("pinned.py" in issue for issue in check(ledger))


def test_failure_exits_one_and_prints_problems(ledger: dict, capsys: pytest.CaptureFixture) -> None:
    ledger["pin_file"].write_text(json.dumps(ledger_pin([])))
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
        "--registration",
        str(ledger["registration"]),
        "--repo-root",
        str(ledger["repo_root"]),
        "--today",
        "2026-12-11",
    ]
    assert b5_weekly_check.main(args) == 1
    assert "pin" in capsys.readouterr().out.lower()
