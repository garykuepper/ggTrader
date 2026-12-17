"""Tests and Massive 2y parity verification for the O(N) in-memory B5/C8 fast replay."""

from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path

import pandas_market_calendars as mcal
import pytest

from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_c8_hist_fast_replay as fast  # noqa: E402
import b5_c8_hist_ledger as hist  # noqa: E402

pytestmark = pytest.mark.study


def _nyse_days(start: str, end: str) -> list[date]:
    """Return ordered NYSE trading session dates between start and end inclusive."""
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return [ts.date() for ts in schedule.index]


def test_fast_c8_and_b5_synthetic_roundtrip(tmp_path: Path) -> None:
    """Verify multi-year splits, cross-year RICs, bear-market funding, and wash handling."""
    # Spans 2022 (non-session Dec 31 Sat), 2023 (non-session Dec 31 Sun), 2024 (session Dec 31 Tue),
    # and early 2025 so both non-session and session year-ends plus cross-year RICs are exercised.
    sessions = _nyse_days("2022-01-03", "2025-04-30")
    assert len(sessions) > 800

    # Construct a realistic price path with a 2022 bear market (forcing underwater lots at the
    # 2022->2023 year-turn), a 2023-2024 recovery + SSO 2-for-1 split, and volatility regimes.
    spy_bars: list[hist.HistoricalBar] = []
    sso_bars: list[hist.HistoricalBar] = []
    bil_bars: list[hist.HistoricalBar] = []

    sso_split_day = date(2024, 6, 10)
    assert sso_split_day in sessions
    split_idx = sessions.index(sso_split_day)

    spy_price = 450.0
    sso_price = 120.0
    bil_price = 91.50
    for idx, day in enumerate(sessions):
        if day.year == 2022:
            # Steady bear drawdown with oscillation to trigger C8 band reset + loss funding.
            step_spy = -0.0009 + 0.006 * math.sin(idx * 0.35)
            step_sso = 2.0 * step_spy - 0.0003
        elif day.year == 2023:
            step_spy = 0.0008 + 0.004 * math.sin(idx * 0.25)
            step_sso = 2.0 * step_spy - 0.0002
        else:
            step_spy = 0.0005 + 0.005 * math.cos(idx * 0.30)
            step_sso = 2.0 * step_spy - 0.0002

        if idx == split_idx:
            # 2-for-1 split halves raw SSO price on the effective date.
            sso_price /= 2.0

        spy_open = round(spy_price * (1.0 + 0.2 * step_spy), 4)
        spy_close = round(spy_price * (1.0 + step_spy), 4)
        sso_open = round(sso_price * (1.0 + 0.2 * step_sso), 4)
        sso_close = round(sso_price * (1.0 + step_sso), 4)
        bil_open = round(bil_price + (idx % 18) * 0.005, 4)
        bil_close = round(bil_open + 0.002, 4)

        spy_bars.append(hist.HistoricalBar(day, spy_open, spy_close, "synth"))
        sso_bars.append(hist.HistoricalBar(day, sso_open, sso_close, "synth"))
        bil_bars.append(hist.HistoricalBar(day, bil_open, bil_close, "synth"))
        spy_price, sso_price = spy_close, sso_close

    # Distributions: quarterly in-year + Dec cross-year RIC (ex Dec -> pay Jan next year).
    # Use eligible_fraction=0.0 for B5 SPY here so synthetic wash-sale periods stay supported
    # under v26 ordinary shortcut while still exercising cross-year RIC + 2024->2025 settlement.
    spy_divs = [
        hist.HistoricalDividend(
            date(2022, 6, 17),
            date(2022, 7, 29),
            1.58,
            "state_street",
            0.0,
            1.58,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2022, 12, 16),
            date(2023, 1, 31),
            1.78,
            "state_street",
            0.0,
            1.78,
            "synth_ordinary",
            record_date=date(2022, 12, 16),
            declaration_date=date(2022, 12, 15),
        ),
        hist.HistoricalDividend(
            date(2023, 6, 16),
            date(2023, 7, 31),
            1.64,
            "state_street",
            0.0,
            1.64,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2023, 12, 15),
            date(2024, 1, 31),
            1.90,
            "state_street",
            0.0,
            1.90,
            "synth_ordinary",
            record_date=date(2023, 12, 15),
            declaration_date=date(2023, 12, 14),
        ),
        hist.HistoricalDividend(
            date(2024, 9, 20),
            date(2024, 10, 31),
            1.74,
            "state_street",
            0.0,
            1.74,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2024, 12, 20),
            date(2025, 1, 31),
            1.96,
            "state_street",
            0.0,
            1.96,
            "synth_ordinary",
            record_date=date(2024, 12, 20),
            declaration_date=date(2024, 12, 19),
        ),
    ]
    sso_divs = [
        hist.HistoricalDividend(
            date(2022, 9, 21),
            date(2022, 9, 28),
            0.25,
            "proshares",
            0.0,
            0.25,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2023, 9, 20),
            date(2023, 9, 27),
            0.30,
            "proshares",
            0.0,
            0.30,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2024, 9, 25),
            date(2024, 10, 2),
            0.18,
            "proshares",
            0.0,
            0.18,
            "synth_ordinary",
        ),
    ]
    bil_divs = [
        hist.HistoricalDividend(
            date(2023, 7, 3),
            date(2023, 7, 7),
            0.38,
            "state_street",
            0.0,
            0.38,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2024, 1, 2),
            date(2024, 1, 8),
            0.40,
            "state_street",
            0.0,
            0.40,
            "synth_ordinary",
        ),
        hist.HistoricalDividend(
            date(2024, 12, 2),
            date(2024, 12, 6),
            0.39,
            "state_street",
            0.0,
            0.39,
            "synth_ordinary",
        ),
    ]
    sso_splits = [hist.HistoricalSplit(sso_split_day, 1.0, 2.0, "proshares")]

    # Build verified C8 and B5 historical ledgers.
    c8_ledger = tmp_path / "c8_ledger"
    c8_pin_path = tmp_path / "c8_pin.json"
    c8_pin = hist.build_historical_ledger(
        c8_ledger,
        c8_pin_path,
        prices={"SPY": spy_bars, "SSO": sso_bars},
        dividends={"SPY": spy_divs, "SSO": sso_divs},
        splits={"SPY": [], "SSO": sso_splits},
        source_name="synth_c8",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )

    b5_ledger = tmp_path / "b5_ledger"
    b5_pin_path = tmp_path / "b5_pin.json"
    b5_pin = hist.build_historical_ledger(
        b5_ledger,
        b5_pin_path,
        prices={"SPY": spy_bars, "BIL": bil_bars},
        dividends={"SPY": spy_divs, "BIL": bil_divs},
        splits={"SPY": [], "BIL": []},
        source_name="synth_b5",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )

    b5_eval_start = sessions[273]
    prefix_path = hist.build_spy_calibration_prefix(
        spy_bars,
        spy_divs,
        [],
        eval_start=b5_eval_start,
        out_path=tmp_path / "spy_prefix.json",
        count=273,
    )

    t0 = time.perf_counter()
    c8_res = fast.run_fast_c8_replay(
        c8_ledger,
        eval_start=sessions[1],
        eval_end=date(2025, 4, 30),
        pin=c8_pin,
    )
    c8_series_res = fast.run_fast_c8_from_series(
        prices={"SPY": spy_bars, "SSO": sso_bars},
        dividends={"SPY": spy_divs, "SSO": sso_divs},
        splits={"SPY": [], "SSO": sso_splits},
        eval_start=sessions[1],
        eval_end=date(2025, 4, 30),
    )

    # B5 case 1: settlement_cutoff == eval_end after all cross-year RICs have settled.
    b5_res = fast.run_fast_b5_replay(
        b5_ledger,
        prefix_file=prefix_path,
        eval_start=b5_eval_start,
        eval_end=date(2025, 4, 30),
        settlement_cutoff=date(2025, 4, 30),
        pin=b5_pin,
    )
    b5_series_res = fast.run_fast_b5_from_series(
        prices={"SPY": spy_bars, "BIL": bil_bars},
        dividends={"SPY": spy_divs, "BIL": bil_divs},
        splits={"SPY": [], "BIL": []},
        prefix_file=prefix_path,
        eval_start=b5_eval_start,
        eval_end=date(2025, 4, 30),
        settlement_cutoff=date(2025, 4, 30),
    )

    # B5 case 2: trailing cross-year RIC (eval_end=2024-12-31, settlement_cutoff=2025-02-28).
    b5_trailing = fast.run_fast_b5_replay(
        b5_ledger,
        prefix_file=prefix_path,
        eval_start=b5_eval_start,
        eval_end=date(2024, 12, 31),
        settlement_cutoff=date(2025, 2, 28),
        pin=b5_pin,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Fast synthetic replays took too long: {elapsed:.2f}s"

    # C8 assertions: all 6 arms settled, split counted, ledger vs series identical.
    assert c8_res["mode"] == "in_memory_research_accounting_v26"
    assert c8_res["checks"]["wealth_bridge"] is True
    assert c8_res["event_counts"]["splits"] == 1
    assert c8_res["event_counts"]["year_turns"] == 3
    assert set(c8_res["arms"]) == {"spy", "70_30", "85_15", "static_125", "static_150", "sso"}
    for arm_name, row in c8_res["arms"].items():
        assert math.isfinite(row["terminal_cash"]) and row["terminal_cash"] > 0.0
        assert math.isfinite(row["net_return"])
        assert math.isfinite(row["max_drawdown"]) and row["max_drawdown"] < 0.0
        assert row["costs"] > 0.0
        assert row["taxes_paid"] >= 0.0
        assert math.isclose(
            row["terminal_cash"],
            c8_series_res["arms"][arm_name]["terminal_cash"],
            abs_tol=1e-9,
        )
    assert c8_res["arms"]["spy"]["excess_vs_spy"] == 0.0

    # B5 assertions: all 3 arms settled cleanly, ledger vs series identical, trailing RIC settled.
    assert b5_res["mode"] == "in_memory_research_accounting_v26"
    assert set(b5_res["arms"]) == {"overlay", "monthly_75_25", "spy_buy_hold"}
    for arm_name, row in b5_res["arms"].items():
        assert math.isfinite(row["terminal_cash"]) and row["terminal_cash"] > 0.0
        assert math.isfinite(row["net_return"])
        assert math.isfinite(row["max_drawdown"]) and row["max_drawdown"] <= 0.0
        assert 0.0 <= row["mean_spy_exposure"] <= 1.0
        assert math.isclose(
            row["terminal_cash"],
            b5_series_res["arms"][arm_name]["terminal_cash"],
            abs_tol=1e-9,
        )
    assert b5_res["arms"]["spy_buy_hold"]["excess_vs_spy"] == 0.0
    assert b5_trailing["arms"]["spy_buy_hold"]["settlement_day"] == "2025-01-31"


def test_fast_c8_bear_market_loss_funding_fallback() -> None:
    """Verify C8 settles year-end tax via allow_loss=True fallback when all lots are underwater."""
    # Year 1 (2022): receive dividend in Nov, trigger Dec 1 band rebalance (spending dividend cash),
    # then drop prices 25% into Jan 2023 so every open lot is underwater when 2022 tax comes due.
    sessions = _nyse_days("2022-10-03", "2023-02-15")
    spy_bars: list[hist.HistoricalBar] = []
    sso_bars: list[hist.HistoricalBar] = []
    for day in sessions:
        if day < date(2022, 11, 20):
            spy_p, sso_p = 100.0, 100.0
        elif day < date(2022, 12, 10):
            # Surge SSO so 70_30 breaches its 0.38 upper band on Dec 1 and reinvests dividend cash.
            spy_p, sso_p = 105.0, 175.0
        else:
            # Bear drop leaves every SPY and SSO lot underwater at the 2022->2023 year turn.
            spy_p, sso_p = 75.0, 60.0
        spy_bars.append(hist.HistoricalBar(day, spy_p, spy_p, "bear"))
        sso_bars.append(hist.HistoricalBar(day, sso_p, sso_p, "bear"))

    spy_divs = [
        hist.HistoricalDividend(
            date(2022, 11, 1),
            date(2022, 11, 15),
            2.0,
            "state_street",
            0.0,
            2.0,
            "bear_ordinary",
        )
    ]
    res = fast.run_fast_c8_from_series(
        prices={"SPY": spy_bars, "SSO": sso_bars},
        dividends={"SPY": spy_divs, "SSO": []},
        splits={"SPY": [], "SSO": []},
        eval_start=sessions[1],
        eval_end=sessions[-1],
        arms=("spy", "70_30", "static_125"),
    )
    assert res["checks"]["wealth_bridge"] is True
    assert res["arms"]["70_30"]["switches"] >= 1
    assert res["arms"]["70_30"]["loss_funding_sales"] >= 1
    assert res["arms"]["70_30"]["taxes_paid"] > 0.0
    assert math.isfinite(res["arms"]["70_30"]["terminal_cash"])


def test_fast_replay_matches_massive_2y_pinned_results() -> None:
    """Prove parity of fast in-memory C8 and B5 replay against checked-in Massive 2y results."""
    massive_dir = ROOT / "data/b5_c8_historical/massive-2024-2026"
    if not massive_dir.is_dir():
        pytest.skip(f"Local Massive 2y scratch directory absent: {massive_dir}")

    expected_path = study_dir(__file__) / "_massive_2y_results.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    c8_pin = json.loads((massive_dir / "c8_pin.json").read_text(encoding="utf-8"))
    b5_pin = json.loads((massive_dir / "b5_pin.json").read_text(encoding="utf-8"))

    c8_win = expected["windows"]["c8"]
    b5_win = expected["windows"]["b5"]

    c8_fast = fast.run_fast_c8_replay(
        massive_dir / "c8_ledger",
        eval_start=date.fromisoformat(c8_win["eval_start"]),
        eval_end=date.fromisoformat(c8_win["eval_end"]),
        pin=c8_pin,
    )
    b5_fast = fast.run_fast_b5_replay(
        massive_dir / "b5_ledger",
        prefix_file=massive_dir / "spy_calibration_prefix.json",
        eval_start=date.fromisoformat(b5_win["eval_start"]),
        eval_end=date.fromisoformat(b5_win["eval_end"]),
        settlement_cutoff=date.fromisoformat(b5_win["settlement_cutoff"]),
        pin=b5_pin,
    )

    assert c8_fast["mode"] == "in_memory_research_accounting_v26"
    assert c8_fast["sessions"] == expected["c8"]["sessions"]
    for arm_name, ref in expected["c8"]["arms"].items():
        got = c8_fast["arms"][arm_name]
        assert abs(got["terminal_cash"] - ref["terminal_cash"]) <= 0.05, arm_name
        assert abs(got["taxes_paid"] - ref["taxes_paid"]) <= 0.05, arm_name
        assert abs(got["costs"] - ref["costs"]) <= 0.05, arm_name
        assert abs(got["net_return"] - ref["net_return"]) <= 1e-5, arm_name
        assert abs(got["cagr"] - ref["cagr"]) <= 1e-5, arm_name
        assert abs(got["max_drawdown"] - ref["max_drawdown"]) <= 1e-5, arm_name
        assert abs(got["sharpe"] - ref["sharpe"]) <= 1e-4, arm_name
        assert abs(got["excess_vs_spy"] - ref["excess_vs_spy"]) <= 1e-5, arm_name
        assert got["switches"] == ref["switches"], arm_name

    assert b5_fast["mode"] == "in_memory_research_accounting_v26"
    assert b5_fast["sessions"] == expected["b5"]["sessions"]
    assert b5_fast["descriptive_only"] is expected["b5"]["descriptive_only"]
    assert abs(b5_fast["exposure_mismatch_pp"] - expected["b5"]["exposure_mismatch_pp"]) <= 1e-4
    for arm_name, ref in expected["b5"]["arms"].items():
        got = b5_fast["arms"][arm_name]
        assert abs(got["terminal_cash"] - ref["terminal_cash"]) <= 0.05, arm_name
        assert abs(got["taxes_paid"] - ref["taxes_paid"]) <= 0.05, arm_name
        assert abs(got["costs"] - ref["costs"]) <= 0.05, arm_name
        assert abs(got["net_return"] - ref["net_return"]) <= 1e-5, arm_name
        assert abs(got["cagr"] - ref["cagr"]) <= 1e-5, arm_name
        assert abs(got["max_drawdown"] - ref["max_drawdown"]) <= 1e-5, arm_name
        assert abs(got["sharpe"] - ref["sharpe"]) <= 1e-4, arm_name
        assert abs(got["excess_vs_spy"] - ref["excess_vs_spy"]) <= 1e-5, arm_name
        assert abs(got["mean_spy_exposure"] - ref["mean_spy_exposure"]) <= 1e-6, arm_name
        if ref["exposure_mismatch_pp"] is None:
            assert got["exposure_mismatch_pp"] is None, arm_name
        else:
            assert abs(got["exposure_mismatch_pp"] - ref["exposure_mismatch_pp"]) <= 1e-4, arm_name
        assert got["descriptive_only"] is ref["descriptive_only"], arm_name
