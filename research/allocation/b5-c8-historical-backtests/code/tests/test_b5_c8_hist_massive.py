"""Tests for the Massive 2-year historical B5 and C8 replay builder and runner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas_market_calendars as mcal
import pytest

from ggTrader.lab.etf_capture import ledger_pin, verify_ledger
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_c8_hist_ledger as hist  # noqa: E402
import b5_c8_hist_massive as massive  # noqa: E402

pytestmark = pytest.mark.study


def _nyse_days(start: str, end: str) -> list[date]:
    """Return ordered NYSE trading session dates between start and end inclusive."""
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return [ts.date() for ts in schedule.index]


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    """Capture relative file paths, sizes, and SHA-256 digests under root."""
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            snapshot[path.relative_to(root).as_posix()] = (
                path.stat().st_mtime_ns,
                hashlib.sha256(data).hexdigest(),
            )
    return snapshot


def _build_synthetic_pilot_ledgers(
    tmp_path: Path,
) -> tuple[Path, Path, list[date]]:
    """Create tiny verified B5 and C8 pilot ledgers (>= 275 NYSE sessions) in tmp_path."""
    sessions = _nyse_days("2024-01-02", "2025-03-07")
    assert len(sessions) >= 285

    spy_bars = [
        hist.HistoricalBar(day, 470.0 + idx * 0.2, 470.5 + idx * 0.2, "massive_raw")
        for idx, day in enumerate(sessions)
    ]
    bil_bars = [
        hist.HistoricalBar(day, 91.40 + (idx % 20) * 0.01, 91.42 + (idx % 20) * 0.01, "massive_raw")
        for idx, day in enumerate(sessions)
    ]
    sso_bars = [
        hist.HistoricalBar(day, 70.0 + idx * 0.15, 70.3 + idx * 0.15, "massive_raw")
        for idx, day in enumerate(sessions)
    ]

    # Pick NYSE session dates for ex-dates and pay-dates so conservative C8 dry-run accepts them.
    spy_div_ex = sessions[20]
    spy_div_pay = sessions[35]
    spy_late_ex = sessions[275]
    spy_late_pay = sessions[280]
    # Make sure spy_late_ex + 60 days falls inside sessions or check truncation behavior.
    # For this ledger, put spy_late_ex well before sessions[-1] - 60d, or test unsettled below.
    spy_cross_ex = date(2024, 12, 20)
    assert spy_cross_ex in sessions
    spy_cross_pay = sessions[sessions.index(spy_cross_ex) + 15]
    assert spy_cross_pay.year == 2025

    bil_div_ex = sessions[276]
    bil_div_pay = sessions[279]
    sso_split_day = sessions[180]
    sso_div_ex = sessions[40]
    sso_div_pay = sessions[44]

    spy_divs = [
        hist.HistoricalDividend(
            ex_date=spy_div_ex,
            pay_date=spy_div_pay,
            cash_amount=1.65,
            issuer="state_street",
            eligible_fraction=0.0,
            ordinary=1.65,
            tax_basis="unknown",
            record_date=spy_div_ex,
        ),
        hist.HistoricalDividend(
            ex_date=spy_cross_ex,
            pay_date=spy_cross_pay,
            cash_amount=1.95,
            issuer="state_street",
            eligible_fraction=0.0,
            ordinary=1.95,
            tax_basis="unknown",
            record_date=spy_cross_ex,
        ),
    ]
    # Ensure spy_late_ex + 60 days <= sessions[-1] only if we want eval_end == sessions[-1];
    # here sessions[275] + 60 calendar days > sessions[-1], so placing it at sessions[220] keeps it
    # settled, and adding one at sessions[275] tests that eval_end stops before unsettled ex_date!
    assert sessions[275] + timedelta(days=60) > sessions[-1]
    spy_divs.append(
        hist.HistoricalDividend(
            ex_date=spy_late_ex,
            pay_date=spy_late_pay,
            cash_amount=1.70,
            issuer="state_street",
            eligible_fraction=0.0,
            ordinary=1.70,
            tax_basis="unknown",
            record_date=spy_late_ex,
        )
    )

    bil_divs = [
        hist.HistoricalDividend(
            ex_date=bil_div_ex,
            pay_date=bil_div_pay,
            cash_amount=0.33,
            issuer="state_street",
            eligible_fraction=0.0,
            ordinary=0.33,
            tax_basis="unknown",
            record_date=bil_div_ex,
        )
    ]
    sso_divs = [
        hist.HistoricalDividend(
            ex_date=sso_div_ex,
            pay_date=sso_div_pay,
            cash_amount=0.18,
            issuer="proshares",
            eligible_fraction=0.0,
            ordinary=0.18,
            tax_basis="unknown",
            record_date=sso_div_ex,
        )
    ]
    sso_splits = [
        hist.HistoricalSplit(
            effective_date=sso_split_day,
            split_from=1.0,
            split_to=2.0,
            issuer="proshares",
        )
    ]

    b5_source = tmp_path / "source_b5"
    c8_source = tmp_path / "source_c8"
    hist.build_historical_ledger(
        b5_source,
        tmp_path / "source_b5_pin.json",
        prices={"SPY": spy_bars, "BIL": bil_bars},
        dividends={"SPY": spy_divs, "BIL": bil_divs},
        splits={"SPY": [], "BIL": []},
        source_name="pilot_b5_test",
        instruments=("SPY", "BIL"),
        include_settlements=False,
    )
    hist.build_historical_ledger(
        c8_source,
        tmp_path / "source_c8_pin.json",
        prices={"SPY": spy_bars, "SSO": sso_bars},
        dividends={"SPY": spy_divs, "SSO": sso_divs},
        splits={"SPY": [], "SSO": sso_splits},
        source_name="pilot_c8_test",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )
    return b5_source, c8_source, sessions


def test_massive_replay_spec_builds_prefix_and_never_writes_to_pilot_dir(tmp_path: Path) -> None:
    """Prepare scratch ledgers, flat B5 pin, and strict < eval_start prefix without mutating src."""
    b5_source, c8_source, sessions = _build_synthetic_pilot_ledgers(tmp_path)
    b5_before = _snapshot_tree(b5_source)
    c8_before = _snapshot_tree(c8_source)

    # Guard must refuse b5_option_a / c8_option_a targets.
    for forbidden in (
        tmp_path / "data" / "b5_option_a" / "work",
        tmp_path / "data" / "c8_option_a" / "work",
    ):
        with pytest.raises(ValueError, match="prospective"):
            hist.validate_safe_historical_path(forbidden)
        with pytest.raises(ValueError, match="prospective"):
            massive.prepare_massive_historical_inputs(b5_source, c8_source, forbidden)

    work_dir = tmp_path / "scratch_work"
    spec = massive.prepare_massive_historical_inputs(b5_source, c8_source, work_dir)

    assert isinstance(spec, massive.MassiveReplaySpec)
    assert spec.work_dir == work_dir
    assert spec.b5_ledger_root.is_dir()
    assert spec.c8_ledger_root.is_dir()

    # Source pilot directories must remain bit-for-bit untouched (including mtimes).
    assert _snapshot_tree(b5_source) == b5_before
    assert _snapshot_tree(c8_source) == c8_before

    # Flat B5 pin JSON (no {"ledger_pin": ...} wrapper) verifies scratch B5 ledger with settlements.
    b5_pin_payload = json.loads(spec.b5_pin_file.read_text(encoding="utf-8"))
    assert set(b5_pin_payload) == {"record_count", "final_record_sha256"}
    b5_records = verify_ledger(spec.b5_ledger_root, expected_pin=b5_pin_payload)
    assert any(r["record_kind"] == "receipt" for r in b5_records)
    assert any(r["record_kind"] == "classification" for r in b5_records)

    # Scratch C8 ledger has include_settlements=False and verifies via its sidecar pin.
    c8_pin_payload = json.loads(spec.c8_pin_file.read_text(encoding="utf-8"))["ledger_pin"]
    c8_records = verify_ledger(spec.c8_ledger_root, expected_pin=c8_pin_payload)
    assert not any(r["record_kind"] in ("receipt", "classification") for r in c8_records)
    assert ledger_pin(c8_records) == c8_pin_payload

    # Prefix strictly ends before b5_eval_start and contains 273 SPY sessions.
    prefix = json.loads(spec.b5_prefix_file.read_text(encoding="utf-8"))
    assert len(prefix["sessions"]) == 273
    assert len(prefix["returns"]) == 272
    assert spec.b5_eval_start == sessions[273].isoformat()
    assert date.fromisoformat(prefix["sessions"][-1]) < date.fromisoformat(spec.b5_eval_start)
    # sessions[275] SPY div is qualified and cannot finish its 60-day holding wait by sessions[-1],
    # so b5_eval_end stops strictly before sessions[275] (i.e. sessions[274]).
    assert spec.b5_eval_end == sessions[274].isoformat()
    assert spec.b5_settlement_cutoff == sessions[-1].isoformat()

    # C8 starts at sessions[1] (sessions[0] is signal session) and runs to sessions[-1] (all paid).
    assert spec.c8_eval_start == sessions[1].isoformat()
    assert spec.c8_eval_end == sessions[-1].isoformat()


def test_cli_help() -> None:
    """CLI --help exits 0 with zero side effects or .env access."""
    script = study_dir(__file__) / "code" / "b5_c8_hist_massive.py"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "src"),
    }
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--source-b5-ledger", "--source-c8-ledger", "--work-dir", "--out"):
        assert flag in proc.stdout


def test_replay_summarizes_c8_and_b5_subprocess_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_massive_replay executes B5 + C8 subprocesses and summarizes all arm metrics."""
    spec = massive.MassiveReplaySpec(
        work_dir=tmp_path,
        b5_ledger_root=tmp_path / "b5_ledger",
        b5_pin_file=tmp_path / "b5_pin.json",
        b5_prefix_file=tmp_path / "spy_calibration_prefix.json",
        b5_eval_start="2026-01-14",
        b5_eval_end="2026-12-09",
        b5_settlement_cutoff="2026-12-09",
        c8_ledger_root=tmp_path / "c8_ledger",
        c8_pin_file=tmp_path / "c8_pin.json",
        c8_eval_start="2024-12-10",
        c8_eval_end="2026-12-08",
        b5_raw_out=tmp_path / "b5_raw_results.json",
        c8_raw_out=tmp_path / "c8_raw_results.json",
    )

    c8_mock = {
        "study": "sso-allocation-review",
        "kind": "pre_registration_option_a_pilot",
        "conservative_split_dividend_dry_run": {
            "eval_start": "2024-12-10",
            "eval_end": "2026-12-08",
            "signal_session": "2024-12-09",
            "event_counts": {"sessions": 500, "splits": 1, "distributions": 16, "year_turns": 1},
            "checks": {
                "reopened_journals": True,
                "wealth_bridge": True,
                "conservative_settlements": True,
            },
            "comparisons": {
                "base": {
                    arm: {
                        "terminal_cash": 10_000.0 * (1.0 + 0.10 + idx * 0.02),
                        "net_return": 0.10 + idx * 0.02,
                        "max_drawdown": -0.15 - idx * 0.02,
                        "sharpe_252": 0.9 + idx * 0.05,
                        "excess_vs_spy": idx * 0.02,
                        "switches": idx,
                        "conservative_settlements": True,
                        "decomposition": {
                            "trading_costs": 2.5 + idx,
                            "taxes_paid": 120.0 + idx * 10.0,
                        },
                    }
                    for idx, arm in enumerate(
                        ("spy", "70_30", "85_15", "static_125", "static_150", "sso")
                    )
                }
            },
        },
    }
    b5_mock = {
        "study": "b5-volatility-overlay",
        "eval_start": "2026-01-14",
        "eval_end": "2026-12-09",
        "settlement_cutoff": "2026-12-09T23:59:59-05:00",
        "result": {
            "eval_start": "2026-01-14",
            "eval_end": "2026-12-09",
            "settlement_cutoff": "2026-12-09T23:59:59-05:00",
            "opening_wealth": 1000.0,
            "exposure_mismatch_pp": -12.5,
            "descriptive_only": True,
            "arms": {
                "overlay": {
                    "settled_terminal_cash": 1110.0,
                    "metrics": {
                        "sessions": 228,
                        "annualized_return": 0.122,
                        "total_return": 0.110,
                        "sharpe_252": 1.05,
                        "max_drawdown": -0.07,
                        "costs": 1.25,
                        "taxes": 18.4,
                        "mean_spy_exposure": 0.60,
                        "exposure_mismatch_pp": -12.5,
                        "descriptive_only": True,
                    },
                },
                "monthly_75_25": {
                    "settled_terminal_cash": 1130.0,
                    "metrics": {
                        "sessions": 228,
                        "annualized_return": 0.145,
                        "total_return": 0.130,
                        "sharpe_252": 1.12,
                        "max_drawdown": -0.08,
                        "costs": 0.95,
                        "taxes": 15.0,
                        "mean_spy_exposure": 0.725,
                        "exposure_mismatch_pp": None,
                        "descriptive_only": False,
                    },
                },
                "spy_buy_hold": {
                    "settled_terminal_cash": 1160.0,
                    "metrics": {
                        "sessions": 228,
                        "annualized_return": 0.178,
                        "total_return": 0.160,
                        "sharpe_252": 1.18,
                        "max_drawdown": -0.10,
                        "costs": 0.50,
                        "taxes": 12.0,
                        "mean_spy_exposure": 0.99,
                        "exposure_mismatch_pp": None,
                        "descriptive_only": False,
                    },
                },
            },
        },
    }

    calls: list[dict[str, Any]] = []
    real_run = subprocess.run

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if cmd and cmd[0] == "git":
            return real_run(cmd, **kwargs)
        calls.append({"cmd": cmd, "kwargs": kwargs})
        out_idx = cmd.index("--out") + 1
        out_path = Path(cmd[out_idx])
        if "b5-volatility-overlay" in cmd[1]:
            out_path.write_text(json.dumps(b5_mock), encoding="utf-8")
        elif "sso-allocation-review" in cmd[1]:
            out_path.write_text(json.dumps(c8_mock), encoding="utf-8")
        else:
            raise AssertionError(f"unexpected driver command: {cmd}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(massive.subprocess, "run", fake_run)

    summary = massive.run_massive_replay(spec, python_exe=Path(sys.executable), repo_root=ROOT)

    assert len(calls) == 2
    assert all(call["kwargs"]["check"] is True for call in calls)
    assert all(str(ROOT / "src") in call["kwargs"]["env"]["PYTHONPATH"] for call in calls)

    c8_arms = summary["c8"]["arms"]
    assert set(c8_arms) == {"spy", "70_30", "85_15", "static_125", "static_150", "sso"}
    assert c8_arms["spy"]["net_return"] == pytest.approx(0.10)
    assert c8_arms["spy"]["cagr"] == pytest.approx(1.10 ** (252.0 / 500.0) - 1.0)
    assert c8_arms["sso"]["terminal_cash"] == pytest.approx(12_000.0)
    assert c8_arms["sso"]["taxes_paid"] == pytest.approx(170.0)
    assert c8_arms["sso"]["costs"] == pytest.approx(7.5)
    assert c8_arms["sso"]["excess_vs_spy"] == pytest.approx(0.10)

    b5_summary = summary["b5"]
    assert b5_summary["descriptive_only"] is True
    assert b5_summary["exposure_mismatch_pp"] == pytest.approx(-12.5)
    assert set(b5_summary["arms"]) == {"overlay", "monthly_75_25", "spy_buy_hold"}
    assert b5_summary["arms"]["overlay"]["excess_vs_spy"] == pytest.approx(-0.05)
    assert b5_summary["arms"]["overlay"]["sharpe"] == pytest.approx(1.05)
    assert b5_summary["arms"]["spy_buy_hold"]["excess_vs_spy"] == pytest.approx(0.0)
    assert summary["provenance"]["python"]
