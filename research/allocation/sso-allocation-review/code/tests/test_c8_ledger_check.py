"""Exercise the C8 ledger check against synthetic captured records."""

from __future__ import annotations

import fcntl
import hashlib
import json
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab.etf_capture import capture_raw, ledger_pin
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import c8_capture_lock as lock_module  # noqa: E402
import c8_ledger_check as check_module  # noqa: E402

pytestmark = pytest.mark.study

SAMPLE_UNITS = {
    "ggtrader-c8-capture.service": "[Unit]\nDescription=C8 capture\n",
    "ggtrader-c8-capture.timer": "[Timer]\nOnCalendar=Mon..Fri *-*-* 20:30:00 America/New_York\n",
    "ggtrader-c8-ledger-check.service": "[Unit]\nDescription=C8 check\n",
    "ggtrader-c8-ledger-check.timer": (
        "[Timer]\nOnCalendar=Mon..Fri *-*-* 08:00:00 America/New_York\n"
    ),
    "ggtrader-c8-ledger-check-alert.service": "[Unit]\nDescription=C8 alert\n",
}


def _add(
    ledger: dict[str, Any],
    symbol: str,
    kind: str,
    ident: str,
    row: dict[str, Any],
    at: str,
    source: str = "massive",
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


def _add_session(
    ledger: dict[str, Any],
    day: str,
    stamp: str,
    *,
    source: str = "massive",
    include_coverage: bool = True,
) -> None:
    """Append a complete SPY/SSO session capture at stamp."""
    for symbol in ("SPY", "SSO"):
        _add(
            ledger,
            symbol,
            "price",
            day,
            {"session_date": day, "adjusted": False, "o": 100.0, "c": 100.5},
            stamp,
            source=source,
        )
        if include_coverage:
            for stream in ("split", "distribution"):
                _add(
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
                    stamp,
                    source=source,
                )


def _reset(
    ledger: dict[str, Any],
    day: str,
    today: str,
    stamp: str,
    *,
    source: str = "massive",
    include_coverage: bool = True,
) -> None:
    """Replace the fixture ledger with one session's observations."""
    obs = ledger["ledger_root"] / "observations.jsonl"
    if obs.exists():
        obs.unlink()
    ledger["records"] = []
    ledger["registration"]["signal_baseline_session"] = day
    ledger["registration_file"].write_text(json.dumps(ledger["registration"]))
    ledger["today"] = date.fromisoformat(today)
    _add_session(ledger, day, stamp, source=source, include_coverage=include_coverage)


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Create a synthetic registration, deploy/live unit copies, and isolated ledger."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    config_home = tmp_path / "config"
    systemd_dir = config_home / "systemd" / "user"
    systemd_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

    root = tmp_path / "ledger"
    root.mkdir()
    pin = tmp_path / "pin.json"
    repo = tmp_path / "repo"
    deploy_dir = repo / "deploy" / "c8_capture"
    deploy_dir.mkdir(parents=True)
    for name, body in SAMPLE_UNITS.items():
        (deploy_dir / name).write_text(body)
        (systemd_dir / name).write_text(body)

    (repo / "pinned.py").write_text("original")
    registration = {
        "signal_baseline_session": "2026-12-09",
        "terminal_accounting_cutoff": "2028-06-30T23:59:59-04:00",
        "provenance": {
            "code_sha256": {"pinned.py": hashlib.sha256(b"original").hexdigest()},
        },
    }
    registration_file = tmp_path / "registration.json"
    registration_file.write_text(json.dumps(registration))

    result: dict[str, Any] = {
        "ledger_root": root,
        "pin_file": pin,
        "registration": registration,
        "registration_file": registration_file,
        "repo_root": repo,
        "systemd_dir": systemd_dir,
        "today": date(2026, 12, 11),
        "records": [],
    }
    _add_session(result, "2026-12-09", "2026-12-09T21:28:25-05:00")
    _add_session(result, "2026-12-10", "2026-12-10T20:32:00-05:00")
    return result


def _check(ledger: dict[str, Any], **kwargs: Any) -> list[str]:
    """Run check_ledger with the fixture's dict registration and paths."""
    return check_module.check_ledger(
        ledger["ledger_root"],
        ledger["pin_file"],
        ledger["registration"],
        ledger["repo_root"],
        ledger["today"],
        **kwargs,
    )


def test_healthy_ledger_returns_empty(ledger: dict[str, Any]) -> None:
    """A complete, pin-verified ledger with matching units and hashes returns no problems."""
    assert _check(ledger) == []


def test_missing_session_is_named(ledger: dict[str, Any]) -> None:
    """A missing NYSE session between baseline and yesterday is reported by date."""
    ledger["today"] = date(2026, 12, 12)
    issues = _check(ledger)
    assert any("2026-12-11" in issue and "SPY" in issue for issue in issues)
    assert any("2026-12-11" in issue and "SSO" in issue for issue in issues)


def test_price_before_close_is_rejected(ledger: dict[str, Any]) -> None:
    """A price stamped before the scheduled NYSE close is rejected."""
    _reset(ledger, "2026-12-10", "2026-12-11", "2026-12-10T15:59:00-05:00")
    issues = _check(ledger)
    assert any("close" in issue.lower() for issue in issues)


@pytest.mark.parametrize(
    ("day", "today", "stamp"),
    [
        ("2026-12-24", "2026-12-28", "2026-12-24T13:01:00-05:00"),
        ("2026-12-31", "2027-01-04", "2026-12-31T20:32:00-05:00"),
    ],
)
def test_holiday_and_early_close_are_not_gaps(
    ledger: dict[str, Any], day: str, today: str, stamp: str
) -> None:
    """Christmas, New Year's Day, weekends, and early closes do not create false gaps."""
    _reset(ledger, day, today, stamp)
    assert _check(ledger) == []


def test_split_without_action_coverage_fails(ledger: dict[str, Any]) -> None:
    """A captured split record whose event_id is absent from action coverage fails the check."""
    _add(
        ledger,
        "SSO",
        "split",
        "sso-split-1",
        {
            "event_id": "sso-split-1",
            "effective_date": "2026-12-10",
            "execution_date": "2026-12-10",
            "ratio": 2.0,
            "split_from": 1,
            "split_to": 2,
        },
        "2026-12-10T20:32:00-05:00",
    )
    issues = _check(ledger)
    assert any("split" in issue.lower() and "sso-split-1" in issue for issue in issues)


def test_unit_drift_is_reported(ledger: dict[str, Any]) -> None:
    """A byte difference or missing live unit compared to deploy/c8_capture is reported."""
    live_unit = ledger["systemd_dir"] / "ggtrader-c8-capture.service"
    live_unit.write_text("[Unit]\nDescription=drifted\n")
    issues = _check(ledger)
    assert any("ggtrader-c8-capture.service" in issue for issue in issues)

    live_unit.unlink()
    missing_issues = _check(ledger)
    assert any("ggtrader-c8-capture.service" in issue for issue in missing_issues)


def test_acknowledged_problem_is_reported_not_failed(
    ledger: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Acknowledged problems are printed and excluded from failure; others still fail."""
    (ledger["repo_root"] / "pinned.py").write_text("changed")
    problem = "Pinned file hash changed: pinned.py"

    assert _check(ledger, acknowledged=[problem]) == []
    assert f"acknowledged: {problem}" in capsys.readouterr().out

    ack = tmp_path / "ack.json"
    args = [
        "--ledger-root",
        str(ledger["ledger_root"]),
        "--ledger-pin",
        str(ledger["pin_file"]),
        "--repo-root",
        str(ledger["repo_root"]),
        "--registration",
        str(ledger["registration_file"]),
        "--today",
        "2026-12-11",
        "--acknowledged",
        str(ack),
    ]
    assert check_module.main(args) == 1
    ack.write_text(json.dumps([problem]))
    capsys.readouterr()
    assert check_module.main(args) == 0
    assert f"acknowledged: {problem}" in capsys.readouterr().out

    (ledger["repo_root"] / "pinned.py").unlink()
    assert check_module.main(args) == 1

    (ledger["repo_root"] / "pinned.py").write_text("original")
    ack.write_text("{}")
    capsys.readouterr()
    assert check_module.main(args) == 1
    assert "Invalid acknowledgement file" in capsys.readouterr().out


def test_busy_lock_skips_with_exit_zero(
    ledger: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A capture lock held by a running capture prints skipped and exits 0."""

    @contextmanager
    def busy(_root: Path):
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
        str(ledger["registration_file"]),
        "--today",
        "2026-12-11",
    ]
    assert check_module.main(args) == 0
    assert "skipped: capture in progress" in capsys.readouterr().out


def test_pinned_file_hash_change_is_reported(ledger: dict[str, Any]) -> None:
    """Any change to a pinned file listed in provenance.code_sha256 is reported."""
    (ledger["repo_root"] / "pinned.py").write_text("changed")
    issues = _check(ledger)
    assert any("pinned.py" in issue for issue in issues)


def _write_amendment(ledger: dict[str, Any], registered: str, amended: str) -> None:
    """Write an amendments file beside the registration for the fixture's pinned file."""
    entry = {"registered": registered, "amended": amended}
    amendments = {"amendments": [{"id": "test", "files": {"pinned.py": entry}}]}
    (ledger["registration_file"].with_name(check_module.AMENDMENTS_FILENAME)).write_text(
        json.dumps(amendments)
    )


def test_amended_pinned_hash_is_accepted_but_later_change_is_not(ledger: dict[str, Any]) -> None:
    """An approved amendment accepts exactly its new hash; any further edit is reported."""
    registered = ledger["registration"]["provenance"]["code_sha256"]["pinned.py"]
    pinned = ledger["repo_root"] / "pinned.py"
    pinned.write_text("amended")
    amended = hashlib.sha256(b"amended").hexdigest()
    registration = ledger["registration_file"]
    args = (ledger["ledger_root"], ledger["pin_file"], registration, ledger["repo_root"])
    assert any("pinned.py" in i for i in check_module.check_ledger(*args, ledger["today"]))
    _write_amendment(ledger, registered, amended)
    assert check_module.check_ledger(*args, ledger["today"]) == []
    pinned.write_text("amended again")
    assert any("pinned.py" in i for i in check_module.check_ledger(*args, ledger["today"]))


def test_amendment_for_another_registered_hash_is_ignored(ledger: dict[str, Any]) -> None:
    """An amendment naming a different registered hash does not excuse the file."""
    (ledger["repo_root"] / "pinned.py").write_text("amended")
    _write_amendment(ledger, "0" * 64, hashlib.sha256(b"amended").hexdigest())
    args = (ledger["ledger_root"], ledger["pin_file"], ledger["registration_file"])
    issues = check_module.check_ledger(*args, ledger["repo_root"], ledger["today"])
    assert any("pinned.py" in issue for issue in issues)


def test_pin_mismatch_is_reported(ledger: dict[str, Any]) -> None:
    """A mismatched sidecar ledger pin fails the check."""
    ledger["pin_file"].write_text(json.dumps(ledger_pin([])))
    issues = _check(ledger)
    assert any("pin" in issue.lower() for issue in issues)


def test_late_price_after_cutoff_is_reported(ledger: dict[str, Any]) -> None:
    """A price captured after the 23:59:59 ET session cutoff is reported as late."""
    _reset(ledger, "2026-12-10", "2026-12-11", "2026-12-11T00:05:00-05:00", include_coverage=False)
    issues = _check(ledger)
    assert any("Late SPY price for 2026-12-10" in issue for issue in issues)


def test_overdue_receipt_is_reported(ledger: dict[str, Any]) -> None:
    """A captured payout past its pay date with no approved receipt fails the check."""
    _add(
        ledger,
        "SPY",
        "payable",
        "div-1",
        {"event_id": "div-1", "pay_date": "2026-12-10"},
        "2026-12-10T20:32:00-05:00",
        source="state_street",
    )
    assert any("receipt intake overdue: SPY div-1" in issue for issue in _check(ledger))

    _add(
        ledger,
        "SPY",
        "receipt",
        "div-1",
        {"event_id": "div-1"},
        "2026-12-10T20:35:00-05:00",
        source="unapproved",
    )
    assert any("receipt intake overdue: SPY div-1" in issue for issue in _check(ledger))

    _add(
        ledger,
        "SPY",
        "receipt",
        "div-1",
        {"event_id": "div-1"},
        "2026-12-10T20:36:00-05:00",
        source="state_street",
    )
    assert _check(ledger) == []


def test_busy_lock_still_reports_problems_found_before_waiting(
    ledger: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Problems found before acquiring the lock still fail even when the lock is busy."""

    @contextmanager
    def busy(_root: Path):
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
        str(ledger["registration_file"]),
        "--today",
        "2026-12-11",
    ]
    assert check_module.main(args) == 1
    out = capsys.readouterr().out
    assert "skipped: capture in progress" in out
    assert "Pinned file hash changed: pinned.py" in out


def test_terminal_cutoff_caps_sessions(ledger: dict[str, Any]) -> None:
    """Sessions after terminal_accounting_cutoff are not required."""
    ledger["registration"]["terminal_accounting_cutoff"] = "2026-12-10T23:59:59-05:00"
    ledger["today"] = date(2027, 1, 4)
    assert _check(ledger) == []


def test_capture_lock_times_out_when_runtime_lock_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holding the runtime capture lock causes capture_lock to time out cleanly."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    runtime_lock = tmp_path / "ggtrader-c8-capture.lock"
    with runtime_lock.open("a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(TimeoutError, match="ggtrader-c8-capture.lock"):
                with lock_module.capture_lock(ledger_dir, timeout=0.05):
                    pass
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)


def test_covered_split_passes(ledger: dict[str, Any]) -> None:
    """A split listed in the session's evening action coverage passes cleanly."""
    _add(
        ledger,
        "SSO",
        "split",
        "sso-split-1",
        {
            "event_id": "sso-split-1",
            "effective_date": "2026-12-10",
            "execution_date": "2026-12-10",
            "ratio": 2.0,
            "split_from": 1,
            "split_to": 2,
        },
        "2026-12-10T20:32:00-05:00",
    )
    _add(
        ledger,
        "SSO",
        "action_coverage",
        "split:2026-12-10",
        {
            "stream": "split",
            "start_date": "2026-12-10",
            "end_date": "2026-12-10",
            "complete": True,
            "events": ["sso-split-1"],
        },
        "2026-12-10T20:33:00-05:00",
    )
    assert _check(ledger) == []


def test_cli_help_exits_zero() -> None:
    """Running main(['--help']) exits cleanly with status 0."""
    with pytest.raises(SystemExit) as exc:
        check_module.main(["--help"])
    assert exc.value.code == 0
