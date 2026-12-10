"""Exercise the B5 ledger check against synthetic captured records."""

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ggTrader.lab.etf_capture import capture_raw, ledger_pin
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import b5_ledger_check as check_module  # noqa: E402

pytestmark = pytest.mark.study
ET = ZoneInfo("America/New_York")


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Create a registration and isolated synthetic ledger."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    root = tmp_path / "ledger"
    root.mkdir()
    pin = tmp_path / "pin.json"
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pinned.py").write_text("original")
    registration = tmp_path / "registration.json"
    registration.write_text(
        json.dumps(
            {
                "signal_baseline_session": "2026-12-10",
                "terminal_accounting_cutoff": "2028-06-30T23:59:59-04:00",
                "provenance": {
                    "code_sha256": {"pinned.py": hashlib.sha256(b"original").hexdigest()}
                },
            }
        )
    )
    result = {
        "ledger_root": root,
        "pin_file": pin,
        "registration": registration,
        "repo_root": repo,
        "today": date(2026, 12, 11),
        "records": [],
    }
    for symbol in ("SPY", "BIL"):
        for stream in ("split", "distribution"):
            add(
                result,
                symbol,
                "action_coverage",
                f"{stream}:2026-12-10",
                {
                    "stream": stream,
                    "start_date": "2026-12-10",
                    "end_date": "2026-12-10",
                    "complete": True,
                    "events": [],
                },
                "2026-12-10T08:40:00-05:00",
            )
        add(
            result,
            symbol,
            "price",
            "2026-12-10",
            {"session_date": "2026-12-10", "adjusted": False, "o": 100, "c": 100},
            "2026-12-10T20:20:00-05:00",
        )
    return result


def add(
    ledger: dict, symbol: str, kind: str, ident: str, row: dict, at: str, source: str = "massive"
) -> None:
    """Append an observation and refresh its synthetic pin."""
    record = capture_raw(
        ledger["ledger_root"],
        instrument=symbol,
        record_kind=kind,
        source=source,
        source_id=ident,
        observed_at=datetime.fromisoformat(at),
        raw=json.dumps(row).encode(),
    )
    ledger["records"].append(record)
    ledger["pin_file"].write_text(json.dumps(ledger_pin(ledger["records"])))


def check(ledger: dict) -> list[str]:
    """Run the check with the fixture's paths."""
    return check_module.check_ledger(**{k: v for k, v in ledger.items() if k != "records"})


def test_clean_ledger_reports_no_problems(ledger: dict) -> None:
    assert check(ledger) == []


def test_baseline_excludes_initialization_and_today(ledger: dict) -> None:
    add(ledger, "SPY", "price", "2026-12-09", {}, "2026-12-10T12:00:00-05:00")
    ledger["today"] = date(2026, 12, 10)
    assert check(ledger) == []


def test_changed_pinned_file_hash_is_reported(ledger: dict) -> None:
    (ledger["repo_root"] / "pinned.py").write_text("changed")
    assert any("pinned.py" in issue for issue in check(ledger))


def test_pin_mismatch_is_reported(ledger: dict) -> None:
    ledger["pin_file"].write_text(json.dumps(ledger_pin([])))
    assert any("pin" in issue.lower() for issue in check(ledger))


def test_missed_morning_coverage_is_reported(ledger: dict) -> None:
    # Use a later session with only evening coverage.
    ledger["today"] = date(2026, 12, 12)
    for symbol in ("SPY", "BIL"):
        for stream in ("split", "distribution"):
            add(
                ledger,
                symbol,
                "action_coverage",
                f"{stream}:2026-12-11",
                {},
                "2026-12-11T20:20:00-05:00",
            )
    assert any("morning" in issue.lower() and "2026-12-11" in issue for issue in check(ledger))


def test_overdue_receipt_is_reported(ledger: dict) -> None:
    add(
        ledger,
        "SPY",
        "payable",
        "div-1",
        {"event_id": "div-1", "pay_date": "2026-12-10"},
        "2026-12-10T08:40:00-05:00",
    )
    assert any("receipt intake overdue: SPY div-1" in issue for issue in check(ledger))


def test_terminal_cutoff_caps_sessions(ledger: dict) -> None:
    registration = json.loads(ledger["registration"].read_text())
    registration["terminal_accounting_cutoff"] = "2026-12-10T23:59:59-05:00"
    ledger["registration"].write_text(json.dumps(registration))
    ledger["today"] = date(2027, 1, 4)
    assert check(ledger) == []


def reset(ledger: dict, day: str, today: str, stamp: str, *, source: str = "massive") -> None:
    """Replace the fixture ledger with one session's observations."""
    (ledger["ledger_root"] / "observations.jsonl").unlink()
    ledger["records"] = []
    registration = json.loads(ledger["registration"].read_text())
    registration["signal_baseline_session"] = day
    ledger["registration"].write_text(json.dumps(registration))
    ledger["today"] = date.fromisoformat(today)
    for symbol in ("SPY", "BIL"):
        for stream in ("split", "distribution"):
            add(
                ledger,
                symbol,
                "action_coverage",
                f"{stream}:{day}",
                {
                    "stream": stream,
                    "start_date": day,
                    "end_date": day,
                    "complete": True,
                    "events": [],
                },
                f"{day}T08:40:00-05:00",
            )
        add(
            ledger,
            symbol,
            "price",
            day,
            {"session_date": day, "adjusted": False, "o": 100, "c": 100},
            stamp,
            source=source,
        )


@pytest.mark.parametrize(
    ("day", "today", "stamp"),
    [
        ("2026-12-24", "2026-12-28", "2026-12-24T13:01:00-05:00"),
        ("2026-12-31", "2027-01-04", "2026-12-31T20:20:00-05:00"),
    ],
)
def test_holiday_year_and_early_close_boundaries(
    ledger: dict, day: str, today: str, stamp: str
) -> None:
    reset(ledger, day, today, stamp)
    assert check(ledger) == []


def test_pre_close_price_is_reported(ledger: dict) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-10T15:59:00-05:00")
    assert any("close" in issue.lower() for issue in check(ledger))


def test_non_massive_price_is_reported(ledger: dict) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-10T20:20:00-05:00", source="other")
    assert any("price" in issue.lower() for issue in check(ledger))


def test_fallback_price_is_informational(ledger: dict, capsys: pytest.CaptureFixture) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-11T08:40:00-05:00")
    assert check(ledger) == []
    assert "fallback used: SPY 2026-12-10" in capsys.readouterr().out


def test_price_after_fallback_is_reported(ledger: dict) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-11T09:01:00-05:00")
    assert any("late" in issue.lower() for issue in check(ledger))


def test_same_time_price_conflict_is_reported(ledger: dict) -> None:
    add(
        ledger,
        "SPY",
        "price",
        "2026-12-10",
        {"session_date": "2026-12-10", "adjusted": False, "o": 101, "c": 100},
        "2026-12-10T20:20:00-05:00",
    )
    assert any("conflict" in issue for issue in check(ledger))


def test_invalid_price_blob_is_reported(ledger: dict) -> None:
    add(ledger, "SPY", "price", "2026-12-10", {}, "2026-12-10T20:21:00-05:00")
    assert any("Invalid SPY price" in issue for issue in check(ledger))


def test_bad_evening_revision_is_not_hidden_by_morning_revision(ledger: dict) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-10T15:59:00-05:00")
    add(
        ledger,
        "SPY",
        "price",
        "2026-12-10",
        {"session_date": "2026-12-10", "adjusted": False, "o": 101, "c": 101},
        "2026-12-11T08:40:00-05:00",
    )
    assert any("Invalid SPY price" in issue for issue in check(ledger))


def test_bad_evening_row_is_not_hidden_by_good_morning_revision(ledger: dict) -> None:
    add(ledger, "SPY", "price", "2026-12-10", {}, "2026-12-10T20:21:00-05:00")
    add(
        ledger,
        "SPY",
        "price",
        "2026-12-10",
        {"session_date": "2026-12-10", "adjusted": False, "o": 100, "c": 100},
        "2026-12-11T08:40:00-05:00",
    )
    assert any("Invalid SPY price" in issue for issue in check(ledger))


def test_pair_falls_back_together_when_the_other_symbol_is_late(ledger: dict) -> None:
    reset(ledger, "2026-12-10", "2026-12-11", "2026-12-11T08:40:00-05:00")
    add(
        ledger,
        "SPY",
        "price",
        "2026-12-10",
        {"session_date": "2026-12-10", "adjusted": False, "o": 100, "c": 100},
        "2026-12-10T20:20:00-05:00",
    )
    add(ledger, "SPY", "price", "2026-12-10", {}, "2026-12-11T08:45:00-05:00")
    assert any("Invalid SPY price" in issue for issue in check(ledger))


def test_acknowledgement_suppresses_only_named_problems(
    ledger: dict, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    (ledger["repo_root"] / "pinned.py").write_text("changed")
    ack = tmp_path / "ack.json"
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
        "--repo-root",
        str(ledger["repo_root"]),
        "--registration",
        str(ledger["registration"]),
        "--today",
        "2026-12-11",
        "--acknowledged",
        str(ack),
    ]
    assert check_module.main(args) == 1
    ack.write_text(json.dumps(["Pinned file hash changed: pinned.py"]))
    assert check_module.main(args) == 0
    assert "acknowledged: Pinned file hash changed: pinned.py" in capsys.readouterr().out
    (ledger["repo_root"] / "pinned.py").unlink()
    assert check_module.main(args) == 1
    (ledger["repo_root"] / "pinned.py").write_text("original")
    ack.write_text("{}")
    capsys.readouterr()
    assert check_module.main(args) == 1
    assert "Invalid acknowledgement file" in capsys.readouterr().out


def test_busy_lock_skips_check(
    ledger: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from contextlib import contextmanager

    @contextmanager
    def busy(root: Path):
        raise TimeoutError("busy")
        yield

    monkeypatch.setattr(check_module, "capture_lock", busy)
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
        "--repo-root",
        str(ledger["repo_root"]),
        "--registration",
        str(ledger["registration"]),
    ]
    assert check_module.main(args) == 0
    assert "skipped: capture in progress" in capsys.readouterr().out


def test_unapproved_source_receipt_does_not_hide_overdue_payable(ledger: dict) -> None:
    add(
        ledger,
        "SPY",
        "payable",
        "div-1",
        {"event_id": "div-1", "pay_date": "2026-12-10"},
        "2026-12-10T08:40:00-05:00",
    )
    add(
        ledger,
        "SPY",
        "receipt",
        "div-1",
        {"event_id": "div-1"},
        "2026-12-10T20:21:00-05:00",
        source="unapproved",
    )
    assert any("receipt intake overdue: SPY div-1" in issue for issue in check(ledger))


def test_busy_lock_still_reports_problems_found_before_waiting(
    ledger: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from contextlib import contextmanager

    @contextmanager
    def busy(root: Path):
        raise TimeoutError("busy")
        yield

    (ledger["repo_root"] / "pinned.py").write_text("changed")
    monkeypatch.setattr(check_module, "capture_lock", busy)
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
        "--repo-root",
        str(ledger["repo_root"]),
        "--registration",
        str(ledger["registration"]),
    ]
    assert check_module.main(args) == 1
    out = capsys.readouterr().out
    assert "skipped: capture in progress" in out
    assert "Pinned file hash changed: pinned.py" in out
