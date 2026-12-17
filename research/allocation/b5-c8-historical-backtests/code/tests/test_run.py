"""Tests for the unified b5-c8-historical-backtests orchestrator driver."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

pytestmark = pytest.mark.study

RUN_PATH = study_dir(__file__) / "code" / "run.py"


def _load_run_module() -> ModuleType:
    """Load the study's run.py by file path to avoid cross-study `run` collisions."""
    spec = importlib.util.spec_from_file_location("b5_c8_hist_run_driver", RUN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _arm_row(
    net_return: float, cagr: float, cash: float, dd: float, sharpe: float
) -> dict[str, Any]:
    return {
        "net_return": net_return,
        "cagr": cagr,
        "terminal_cash": cash,
        "max_drawdown": dd,
        "sharpe": sharpe,
        "taxes_paid": 100.0,
        "costs": 5.0,
        "excess_vs_spy": 0.0,
    }


def _write_dataset_fixtures(base: Path) -> tuple[Path, Path, Path]:
    massive_path = base / "_massive_2y_results.json"
    alpaca_path = base / "_alpaca_10y_results.json"
    a23_path = base / "_a23_20y_results.json"

    c8_arms = {
        "spy": {**_arm_row(0.18, 0.09, 11800.0, -0.18, 0.57), "switches": 0},
        "85_15": {**_arm_row(0.19, 0.092, 11900.0, -0.21, 0.54), "switches": 1},
        "70_30": {**_arm_row(0.20, 0.094, 12000.0, -0.24, 0.51), "switches": 2},
    }
    b5_arms = {
        "overlay": {
            **_arm_row(-0.02, -0.02, 980.0, -0.06, -0.25),
            "turnover": 5.0,
            "mean_spy_exposure": 0.53,
        },
        "monthly_75_25": {
            **_arm_row(0.04, 0.045, 1040.0, -0.08, 0.46),
            "turnover": 2.0,
            "mean_spy_exposure": 0.70,
        },
        "spy_buy_hold": {
            **_arm_row(0.037, 0.041, 1037.0, -0.082, 0.42),
            "turnover": 1.0,
            "mean_spy_exposure": 0.70,
        },
    }

    massive_path.write_text(
        json.dumps(
            {
                "study": "b5-c8-historical-backtests",
                "dataset": "massive_2y",
                "seen_dates_only": True,
                "tax_assumptions": {"SPY": "qdi=1.0"},
                "c8": {
                    "eval_start": "2024-12-10",
                    "eval_end": "2026-12-08",
                    "signal_session": "2024-12-09",
                    "sessions": 500,
                    "opening_cash": 10000.0,
                    "arms": c8_arms,
                },
                "b5": {
                    "eval_start": "2026-01-14",
                    "eval_end": "2026-12-09",
                    "sessions": 228,
                    "opening_wealth": 1000.0,
                    "descriptive_only": True,
                    "exposure_mismatch_pp": -16.4,
                    "arms": b5_arms,
                },
                "provenance": {"git_sha": "abc123"},
            }
        ),
        encoding="utf-8",
    )

    alpaca_path.write_text(
        json.dumps(
            {
                "study": "b5-c8-historical-backtests",
                "dataset": "alpaca_sip_raw_2016_2026",
                "seen_dates_disclosure": "Seen dates",
                "fill_convention": "raw_open_close_with_issuer_actions",
                "capture": {
                    "first_captured_session": "2016-01-04",
                    "last_captured_session": "2026-12-15",
                    "bar_counts": {"SPY": 2754},
                },
                "overlap_vs_massive": {"massive_c8_pilot": {"max_abs_close_diff": 0.0}},
                "replay": {
                    "engine": "fast_in_memory_v26",
                    "c8": {
                        "status": "ok",
                        "eval_start": "2016-01-05",
                        "eval_end": "2026-12-15",
                        "payload": {
                            "eval_start": "2016-01-05",
                            "eval_end": "2026-12-15",
                            "signal_session": "2016-01-04",
                            "sessions": 2753,
                            "opening_cash": 10000.0,
                            "arms": c8_arms,
                        },
                    },
                    "b5_full_2016": {
                        "status": "blocked_qdi_holding_history",
                        "block_reason": "Unsupported qualification lot history",
                    },
                    "b5_qdi1_block_reason": (
                        "Post-entitlement wash adjustment requires holding-period review"
                    ),
                    "b5_post_split": {
                        "status": "ok",
                        "eval_start": "2019-01-04",
                        "eval_end": "2026-12-15",
                        "spy_eligible_fraction": 0.0,
                        "payload": {
                            "eval_start": "2019-01-04",
                            "eval_end": "2026-12-15",
                            "sessions": 1998,
                            "opening_wealth": 1000.0,
                            "descriptive_only": False,
                            "exposure_mismatch_pp": -3.09,
                            "arms": b5_arms,
                        },
                    },
                    "b5_post_split_10k_sensitivity": {
                        "eval_start": "2019-01-04",
                        "eval_end": "2026-12-15",
                        "sessions": 1998,
                        "opening_wealth": 10000.0,
                        "descriptive_only": False,
                        "exposure_mismatch_pp": 1.5,
                        "arms": b5_arms,
                    },
                },
                "provenance": {"git_sha": "abc123"},
            }
        ),
        encoding="utf-8",
    )

    a23_path.write_text(
        json.dumps(
            {
                "study": "b5-c8-historical-backtests",
                "dataset": "a23_2007_2026",
                "engine": "fast",
                "spy_eligible_fraction": 0.0,
                "fill_convention": "close_to_close_split_normalized",
                "seen_dates_diagnostic": True,
                "a23_metadata": {"splits_emitted": 0},
                "c8": {
                    "eval_start": "2006-06-22",
                    "eval_end": "2026-10-23",
                    "signal_session": "2006-06-21",
                    "sessions": 5117,
                    "opening_cash": 10000.0,
                    "arms": c8_arms,
                },
                "b5": {
                    "eval_start": "2007-05-31",
                    "eval_end": "2026-10-23",
                    "sessions": 4882,
                    "opening_wealth": 1000.0,
                    "descriptive_only": False,
                    "exposure_mismatch_pp": 0.98,
                    "arms": b5_arms,
                },
                "b5_10k_sensitivity": {
                    "eval_start": "2007-05-31",
                    "eval_end": "2026-10-23",
                    "sessions": 4882,
                    "opening_wealth": 10000.0,
                    "descriptive_only": False,
                    "exposure_mismatch_pp": 2.96,
                    "arms": b5_arms,
                },
                "provenance": {"git_sha": "abc123"},
            }
        ),
        encoding="utf-8",
    )
    return massive_path, alpaca_path, a23_path


def test_cli_help_exits_zero_without_side_effects() -> None:
    """Running run.py --help exits cleanly and prints usage text."""
    proc = subprocess.run(
        [sys.executable, str(RUN_PATH), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout.lower()


def test_summarize_existing_builds_combined_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--summarize-existing consolidates all three datasets into _summary.json."""
    mod = _load_run_module()
    massive_path, alpaca_path, a23_path = _write_dataset_fixtures(tmp_path)
    out_path = tmp_path / "_summary.json"

    rc = mod.main(
        [
            "--summarize-existing",
            "--massive-out",
            str(massive_path),
            "--alpaca-out",
            str(alpaca_path),
            "--a23-out",
            str(a23_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["study"] == "b5-c8-historical-backtests"
    assert set(payload["datasets"]) == {"massive_2y", "alpaca_10y", "a23_20y"}
    assert "c8_comparison" in payload
    assert "b5_comparison" in payload
    assert "b5_10k_sensitivity_comparison" in payload
    assert payload["datasets"]["alpaca_10y"]["b5_full_2016"]["status"] == (
        "blocked_qdi_holding_history"
    )
    assert payload["provenance"]["git_sha"]

    stdout = capsys.readouterr().out
    assert "massive_2y" in stdout
    assert "alpaca_10y" in stdout
    assert "a23_20y" in stdout


def test_summarize_existing_raises_when_dataset_missing(tmp_path: Path) -> None:
    """Missing prerequisite dataset JSON fails explicitly."""
    mod = _load_run_module()
    with pytest.raises(FileNotFoundError):
        mod.main(
            [
                "--summarize-existing",
                "--massive-out",
                str(tmp_path / "missing_m.json"),
                "--alpaca-out",
                str(tmp_path / "missing_al.json"),
                "--a23-out",
                str(tmp_path / "missing_a23.json"),
                "--out",
                str(tmp_path / "_summary.json"),
            ]
        )


def test_main_rejects_prospective_paths(tmp_path: Path) -> None:
    """Output paths pointing at live Option A directories fail closed."""
    mod = _load_run_module()
    with pytest.raises(ValueError, match="Refusing"):
        mod.main(
            [
                "--summarize-existing",
                "--out",
                str(ROOT / "data" / "b5_option_a" / "forbidden.json"),
            ]
        )


def test_dataset_dispatch_routes_to_selected_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running --dataset all calls Massive, Alpaca, and A23 adapters in order then summarizes."""
    mod = _load_run_module()
    massive_path, alpaca_path, a23_path = _write_dataset_fixtures(tmp_path)
    out_path = tmp_path / "_summary.json"
    calls: list[tuple[str, list[str]]] = []

    def _fake_runner(name: str) -> Any:
        def _run(argv: list[str] | None = None) -> int:
            calls.append((name, list(argv or [])))
            return 0

        return _run

    monkeypatch.setattr(
        mod,
        "_DATASET_RUNNERS",
        {
            "massive": _fake_runner("massive"),
            "alpaca": _fake_runner("alpaca"),
            "a23": _fake_runner("a23"),
        },
    )

    rc = mod.main(
        [
            "--dataset",
            "all",
            "--engine",
            "fast",
            "--massive-out",
            str(massive_path),
            "--alpaca-out",
            str(alpaca_path),
            "--a23-out",
            str(a23_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert [name for name, _ in calls] == ["massive", "alpaca", "a23"]
    assert out_path.is_file()
