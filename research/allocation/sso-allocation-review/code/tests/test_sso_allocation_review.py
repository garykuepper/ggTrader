"""Exercise the offline C8 fixture through the verified journal and reporting surfaces."""

import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import CaptureError
from ggTrader.utils.study import load_driver, study_dir

pytestmark = pytest.mark.study
DRIVER = study_dir(__file__) / "code/run.py"
ARMS = {"spy", "70_30", "85_15", "static_125", "static_150", "sso", "control", "transition"}


@pytest.fixture(scope="module")
def driver() -> Any:
    """Load this study by path so another run.py cannot shadow it."""
    return load_driver(DRIVER)


@pytest.fixture(scope="module")
def result(driver: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the full, fixed offline fixture once."""
    return driver.run_study(
        tmp_path_factory.mktemp("c8-review"), driver.EVAL_START, driver.EVAL_END
    )


def test_full_benchmark_ladder_reopens_v25_journals(result: dict[str, Any]) -> None:
    base = result["comparisons"]["base"]
    assert set(base) == ARMS
    assert [base[arm]["target_exposure"] for arm in sorted(ARMS)] == pytest.approx(
        [1.30, 1.15, 1.30, 1.0, 2.0, 1.25, 1.50, 1.15]
    )
    for row in base.values():
        assert row["manifest_version"] == 25
        assert row["reopened_head"] == row["journal_head"]
        assert row["terminal_cash"] == row["settled_close_mark"]["value"]
        assert row["scoring_mark"]["day"] == "2026-01-08"
        assert not row["scoring_mark"]["provisional"]
        assert row["decomposition"]["trading_costs"] > 0
    assert base["spy"]["excess_vs_spy"] == 0


def test_transition_funds_prior_year_tax_without_external_cash(result: dict[str, Any]) -> None:
    base = result["comparisons"]["base"]
    transition, control = base["transition"], base["control"]
    assert transition["opening_lots"] == control["opening_lots"]
    assert not control["transition_tax_reserved"]
    # 15 SSO shares at $100 with $70 basis and $0.03/share cost, taxed at 15%.
    assert transition["transition_tax_reserved"] == pytest.approx(67.4325)
    assert transition["tax_payments"]["2026-01-02"] == pytest.approx(67.4325)
    assert control["tax_payments"]["2026-01-02"] == 0
    assert transition["terminal_cash"] != control["terminal_cash"]


def test_wealth_bridge_reconciles_to_independent_terminal_cash(result: dict[str, Any]) -> None:
    for variant in result["comparisons"].values():
        for row in variant.values():
            d = row["decomposition"]
            net = d["gross_pnl"] - sum(
                d[key] for key in ("fund_expenses", "financing", "trading_costs", "taxes_paid")
            )
            assert net == pytest.approx(row["terminal_cash"] - 10_000, abs=1e-8)
            assert row["excess_vs_spy"] == pytest.approx(
                row["net_return"] - variant["spy"]["net_return"]
            )


def test_stress_panel_pins_dates_and_compares_to_static(result: dict[str, Any]) -> None:
    stress = result["stress"]
    assert set(stress) == {"synthetic_2000_02", "2008", "2011", "2015_16", "2020", "2022"}
    for case in stress.values():
        assert case["historical_status"] == "blocked"
        assert len(case["arms"]) == 6
        for row in case["arms"].values():
            assert row["max_drawdown"] < 0
            assert row["switches"] >= 0
            assert "realized_short_term_gains" in row
            assert "recovery_days" in row
        assert case["arms"]["static_125"]["gap_vs_static_125"] == 0
    assert stress["2008"]["arms"]["70_30"]["switches"] == 1


def test_tax_wash_and_execution_cost_variants_use_the_journal(result: dict[str, Any]) -> None:
    comparisons = result["comparisons"]
    assert set(comparisons) == {"base", "top_tax", "paired_wash", "double_cost"}
    base = comparisons["base"]["transition"]
    assert comparisons["top_tax"]["transition"]["tax_payments"]["2026-01-02"] == pytest.approx(
        449.55 * 0.238
    )
    assert comparisons["top_tax"]["transition"]["terminal_cash"] < base["terminal_cash"]
    assert (
        comparisons["paired_wash"]["70_30"]["wash_disallowed"]
        > comparisons["base"]["70_30"]["wash_disallowed"]
    )
    assert (
        comparisons["double_cost"]["spy"]["terminal_cash"]
        < comparisons["base"]["spy"]["terminal_cash"]
    )


@pytest.mark.parametrize(
    "opening_fields",
    [
        {"tax_rates": {"st_rate": True, "lt_rate": 0.15}},
        {"tax_rates": {"st_rate": 0.408}},
        {"tax_rates": {"st_rate": float("nan"), "lt_rate": 0.15}},
        {"tax_rates": {"st_rate": 0.24, "lt_rate": -0.01}},
        {"tax_rates": {"st_rate": 1.01, "lt_rate": 0.15}},
        {"tax_params": {"st_rate": 0.24, "lt_rate": 0.15}},
    ],
    ids=["boolean", "missing-key", "nan", "negative", "above-one", "raw-tax-params"],
)
def test_v25_rejects_malformed_tax_rates(opening_fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="tax rates"):
        journal.initial_head(
            {"cash": 100, "source_pin": "fixture", **opening_fields},
            {"version": 25, "cost_required": True, "wash_scope": "same_symbol", "events": []},
        )


def test_legacy_opening_cannot_change_tax_rates() -> None:
    with pytest.raises(ValueError, match="tax rates"):
        journal.initial_head(
            {
                "cash": 100,
                "source_pin": "fixture",
                "tax_rates": {"st_rate": 0.408, "lt_rate": 0.238},
            },
            {"version": 24, "events": []},
        )


def test_covariance_gap_on_matched_nonzero_index_days(driver: Any) -> None:
    gap = driver.metrics.covariance_gap([-0.02, 0, 0.02], [-0.04, 0, 0.04], [-0.02, 0.01, 0.06])
    assert gap == pytest.approx(
        {
            "synthetic": 0.0,
            "observed": 0.02,
            "observed_minus_synthetic": 0.02,
            "matched": 2,
            "zero_index_days_excluded": 1,
        }
    )


def test_stress_recovery_uses_peak_value_and_calendar_days(driver: Any) -> None:
    days = [date(2026, 1, day) for day in (2, 5, 6, 7, 9)]
    result = driver.metrics.path_metrics(dict(zip(days, [100, 110, 55, 95, 110], strict=True)))
    assert result["max_drawdown"] == pytest.approx(-0.5)
    assert result["recovery_days"] == 3


@pytest.mark.parametrize(
    ("marks", "drawdown", "recovery_days"),
    [([100, 90, 80], -0.20, None), ([100, 90, 100], -0.10, 1)],
)
def test_drawdown_counts_opening_wealth_as_peak(
    driver: Any, marks: list[float], drawdown: float, recovery_days: int | None
) -> None:
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    result = driver.metrics.path_metrics(dict(zip(days, marks, strict=True)))
    assert result["max_drawdown"] == pytest.approx(drawdown)
    assert result["recovery_days"] == recovery_days


def test_missing_session_blocks_before_publishing(
    driver: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    output.write_text("original", encoding="utf-8")
    original = driver.fixture_quotes

    def missing(*args: Any) -> Any:
        quotes = original(*args)
        del quotes[date(2025, 12, 31)]
        return quotes

    monkeypatch.setattr(driver, "fixture_quotes", missing)
    with pytest.raises(CaptureError, match="missing fixture session.*2025-12-31"):
        driver.main(["--out", str(output)])
    assert output.read_text(encoding="utf-8") == "original"


def test_same_close_and_late_signal_refused(driver: Any, tmp_path: Path) -> None:
    sessions = driver.fixture_sessions(driver.EVAL_START, driver.EVAL_END)
    quotes = driver.fixture_quotes(sessions, "main")
    root = tmp_path / "capture"
    bundles = driver.verified_sessions(root, sessions, quotes)
    with pytest.raises(CaptureError, match="prior fixture session"):
        driver.require_prior_close(bundles[1], sessions[0], sessions[1])
    late = replace(bundles[0], decision_at=sessions[1].market_open)
    with pytest.raises(CaptureError, match="prior fixture session"):
        driver.require_prior_close(late, sessions[0], sessions[1])
    assert driver.require_prior_close(bundles[0], sessions[0], sessions[1]) == {
        "SPY": 100.0,
        "SSO": 100.0,
    }


def test_cli_help() -> None:
    process = subprocess.run(
        [sys.executable, str(DRIVER), "--help"], check=False, capture_output=True, text=True
    )
    assert process.returncode == 0, process.stderr
    assert "--eval-start" in process.stdout
    assert "--eval-end" in process.stdout
    assert "fixture" in process.stdout
