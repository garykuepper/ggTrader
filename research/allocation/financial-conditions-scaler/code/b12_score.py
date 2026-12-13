"""Score the one registered B12 rule against SPY using the pinned raw Yahoo capture."""

from __future__ import annotations

import argparse
import io
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from ggTrader.data.bars import load_bars
from ggTrader.lab.etf_provider_contract import parse_ssga_distributions_xlsx
from ggTrader.utils.binding import binding
from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from b12_replay import (  # noqa: E402
    FEE,
    LONG_TERM,
    OPENING_CASH,
    SHORT_TERM,
    SLIPPAGE,
    Distribution,
    ReplayHalted,
    replay,
)
from check_price_reconstruction import CLOSE_TOLERANCE, REFERENCE_SESSIONS  # noqa: E402
from check_score_inputs import EVAL_END, EVAL_START, SYMBOL, weekly_decisions  # noqa: E402
from vintages import COLUMNS  # noqa: E402

START_CAPTURE = "2011-06-01"
END_CAPTURE_EXCLUSIVE = "2026-12-05"
EXPECTED_DISTRIBUTIONS = 62
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
YAHOO_RATIO_TOLERANCE = 1e-6
MANIFEST_SHA256 = "76d431d817f77e5d6d20821ed314a8fa18dd867822b835f053b31dbfb777bc80"


class InputCheckFailed(ValueError):
    """Stop before scoring if a required input or check fails."""


def _digest(data: bytes) -> str:
    """Return the SHA-256 hash of exact input bytes."""
    return sha256(data).hexdigest()


def _read_prices(path: Path, row: dict[str, Any]) -> pd.DataFrame:
    """Read dates and prices from an exact file in the capture manifest."""
    data = path.read_bytes()
    if _digest(data) != row["sha256"]:
        raise InputCheckFailed(f"capture hash mismatch for {path.name}")
    prices = pd.read_csv(io.BytesIO(data), parse_dates=["date"], index_col="date")
    if len(prices) != row["rows"] or not prices.index.is_monotonic_increasing:
        raise InputCheckFailed(f"bad row count or date order in {path.name}")
    if not prices.index.is_unique:
        raise InputCheckFailed(f"duplicate dates in {path.name}")
    return prices


def _load_capture(
    path: Path, expected_sessions: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Check the raw Yahoo bars and separately captured dividend and split series."""
    manifest_bytes = (path / "MANIFEST.json").read_bytes()
    manifest_hash = _digest(manifest_bytes)
    if manifest_hash != MANIFEST_SHA256:
        raise InputCheckFailed("Yahoo capture manifest differs from the registered file")
    manifest = json.loads(manifest_bytes)
    if (
        manifest["start_inclusive"] != START_CAPTURE
        or manifest["end_exclusive"] != END_CAPTURE_EXCLUSIVE
        or manifest["symbol"] != SYMBOL
        or manifest["auto_adjust"] is not False
        or manifest["provider"] != "Yahoo Finance via yfinance"
    ):
        raise InputCheckFailed("unexpected Yahoo capture parameters")
    files = manifest["files"]
    bars = _read_prices(path / "SPY.csv", files["SPY.csv"])
    dividends = _read_prices(path / "SPY.dividends.csv", files["SPY.dividends.csv"])["Dividends"]
    splits = _read_prices(path / "SPY.splits.csv", files["SPY.splits.csv"])
    if not bars.index.equals(expected_sessions):
        missing = expected_sessions.difference(bars.index).strftime("%Y-%m-%d").tolist()
        extra = bars.index.difference(expected_sessions).strftime("%Y-%m-%d").tolist()
        raise InputCheckFailed(
            f"Yahoo regular-session coverage mismatch, missing={missing}, extra={extra}"
        )
    prices = bars[PRICE_COLUMNS]
    if not (np.isfinite(prices) & prices.gt(0)).all().all():
        raise InputCheckFailed("nonpositive or invalid prices in Yahoo capture")
    if not splits.empty or bars["Stock Splits"].ne(0).any() or bars["Capital Gains"].ne(0).any():
        raise InputCheckFailed("unexpected Yahoo split or capital gain distribution")
    if not dividends.equals(bars["Dividends"].loc[bars["Dividends"].ne(0)]):
        raise InputCheckFailed("Yahoo history actions and dividend series disagree")
    return bars, dividends, {"manifest_sha256": manifest_hash, "details": manifest}


def _comparison(
    bars: pd.DataFrame, dividends: pd.Series, raw_reference: pd.Series, database: pd.Series
) -> dict[str, Any]:
    """Reconcile Yahoo's raw reference closes and report adjustment ratio discrepancies."""
    checks = []
    for day in REFERENCE_SESSIONS:
        raw_close = float(bars.at[pd.Timestamp(day), "Close"])
        expected = float(raw_reference.at[day])
        gap = raw_close - expected
        checks.append(
            {
                "session": day,
                "raw_close": raw_close,
                "reference_close": expected,
                "delta_dollars": gap,
                "passed": abs(gap) <= CLOSE_TOLERANCE,
            }
        )

    factors = 1 - dividends / bars["Close"].shift().reindex(dividends.index)
    implied_ratio = factors.reindex(bars.index, fill_value=1)
    implied_ratio = implied_ratio.iloc[::-1].cumprod().iloc[::-1].shift(-1, fill_value=1)
    yahoo_ratio = bars["Adj Close"] / bars["Close"]
    yahoo_gap = implied_ratio.sub(yahoo_ratio).abs()
    db_ratio = database / bars["Close"].reindex(database.index)
    db_implied_gap = implied_ratio.reindex(db_ratio.index).sub(db_ratio).abs()
    db_yahoo_gap = yahoo_ratio.reindex(db_ratio.index).sub(db_ratio).abs()
    return {
        "reference_closes": checks,
        "reference_close_tolerance_dollars": CLOSE_TOLERANCE,
        "yahoo_dividend_implied_ratio_max_gap": float(yahoo_gap.max()),
        "yahoo_dividend_implied_ratio_tolerance": YAHOO_RATIO_TOLERANCE,
        "database_adjusted_ratio_max_gap_vs_yahoo_implied": float(db_implied_gap.max()),
        "database_adjusted_ratio_max_gap_vs_yahoo_reported": float(db_yahoo_gap.max()),
        "database_adjusted_ratio_max_gap_date_vs_yahoo_reported": (
            db_yahoo_gap.idxmax().date().isoformat()
        ),
        "database_adjusted_close_max_dollar_gap_vs_yahoo": float(
            bars["Adj Close"].reindex(database.index).sub(database).abs().max()
        ),
        "database_overlap_sessions": len(db_ratio),
        "additional_sessions_in_yahoo": bars.loc[str(EVAL_START) :]
        .index.difference(database.index)
        .strftime("%Y-%m-%d")
        .tolist(),
    }


def _distribution_events(
    dividends: pd.Series, workbook_bytes: bytes, sessions: pd.DatetimeIndex
) -> tuple[list[Distribution], dict[str, Any]]:
    """Join only payable dates onto Yahoo cash amounts and entitlement dates."""
    rows = parse_ssga_distributions_xlsx(workbook_bytes, start=EVAL_START, end=EVAL_END)
    by_ex_date = {pd.Timestamp(row["ex_date"]): row for row in rows}
    dividends = dividends.loc[str(EVAL_START) : str(EVAL_END)]
    if (
        len(dividends) != EXPECTED_DISTRIBUTIONS
        or len(rows) != len(by_ex_date)
        or set(by_ex_date) != set(dividends.index)
        or not (np.isfinite(dividends) & dividends.gt(0)).all()
    ):
        raise InputCheckFailed("Yahoo distributions do not match the issuer payable-date keys")
    distributions = [
        Distribution(day, pd.Timestamp(by_ex_date[day]["pay_date"]), float(amount))
        for day, amount in dividends.items()
    ]
    if any(
        event.ex_date > event.pay_date
        or event.pay_date not in sessions[:-1]
        or event.ex_date not in sessions
        for event in distributions
    ):
        raise InputCheckFailed("invalid distribution payment or missing reinvestment session")
    amount_gap = (
        dividends - pd.Series({day: row["dividend"] for day, row in by_ex_date.items()})
    ).abs()
    return distributions, {
        "events": len(distributions),
        "split_events": 0,
        "matched_issuer_pay_dates": len(distributions),
        "yahoo_vs_ssga_amount_max_dollars_per_share": float(amount_gap.max()),
        "yahoo_vs_ssga_amount_differ_over_one_millionth": int(amount_gap.gt(1e-6).sum()),
        "payable_in_next_year": sum(
            event.ex_date.year != event.pay_date.year for event in distributions
        ),
        "amounts_and_ex_dates": "Yahoo Finance",
        "pay_dates": "State Street",
    }


def build_parser() -> argparse.ArgumentParser:
    """Require the dates and pinned local evidence for this single score."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", type=date.fromisoformat, required=True)
    parser.add_argument("--eval-end", type=date.fromisoformat, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--reference-prices", type=Path, required=True)
    parser.add_argument("--issuer-distributions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def _write_result(path: Path, result: dict[str, Any]) -> None:
    """Preserve the run once without overwriting evidence."""
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data)


def main(argv: list[str] | None = None) -> int:
    """Verify input hashes, compare both portfolios once, and write raw JSON."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.eval_start, args.eval_end) != (EVAL_START, EVAL_END):
        parser.error(f"B12 requires --eval-start {EVAL_START} --eval-end {EVAL_END}")
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    result: dict[str, Any] = {
        "eval_start": EVAL_START.isoformat(),
        "eval_end": EVAL_END.isoformat(),
        "provenance": binding(),
    }
    try:
        bars, targets, dividends = _verified_inputs(args, result)
    except InputCheckFailed as error:
        result.update(status="blocked_unscored", scoring_runs=0, failed_checks=[str(error)])
        _write_result(args.out, result)
        return 2

    result.update(status="completed", scoring_runs=1, failed_checks=[], portfolios={})
    for cost_case, taxable in (("before_costs_and_taxes", False), ("after_costs_and_taxes", True)):
        arms: dict[str, Any] = {}
        result["portfolios"][cost_case] = arms
        for name, schedule in (("b12", targets), ("spy_buy_and_hold", {bars.index[0]: 1.0})):
            try:
                arms[name] = replay(bars, schedule, dividends, taxable=taxable)
            except ReplayHalted as error:
                result["status"] = "halted"
                result["failed_checks"].append(f"{cost_case}/{name}: {error}")
        if len(arms) == 2:
            arms["b12_minus_spy_cagr"] = arms["b12"]["cagr"] - arms["spy_buy_and_hold"]["cagr"]
    _write_result(args.out, result)
    return 0 if result["status"] == "completed" else 2


def _verified_inputs(
    args: argparse.Namespace, result: dict[str, Any]
) -> tuple[pd.DataFrame, dict[pd.Timestamp, float], list[Distribution]]:
    """Check all registered source gates before the portfolio code runs."""
    directory = study_dir(__file__)
    prior = json.loads((directory / "_b12_score_input_check.json").read_text(encoding="utf-8"))
    workbook_bytes = args.issuer_distributions.read_bytes()
    reference_bytes = args.reference_prices.read_bytes()
    reference_hash, workbook_hash = _digest(reference_bytes), _digest(workbook_bytes)
    if (
        reference_hash != prior["first_close_check"]["reference_sha256"]
        or workbook_hash != prior["spy_distributions"]["sha256"]
    ):
        raise InputCheckFailed("saved reference closes or payable-date workbook changed")
    reference = pd.read_csv(io.BytesIO(reference_bytes), index_col="date")["Close"]
    calendar = mcal.get_calendar("NYSE")
    expected_sessions = calendar.valid_days(START_CAPTURE, EVAL_END).tz_localize(None)
    bars, dividends, source = _load_capture(args.capture, expected_sessions)
    tape = load_bars([SYMBOL], start=EVAL_START, end=EVAL_END, source="db")
    database = tape.close[SYMBOL].tz_localize(None)
    if database.empty or not (np.isfinite(database) & database.gt(0)).all():
        raise InputCheckFailed("invalid database overlap for comparison")
    checks = _comparison(bars, dividends, reference, database)
    result.update(capture=source, price_checks=checks)
    if not all(item["passed"] for item in checks["reference_closes"]):
        raise InputCheckFailed("as-traded Yahoo prices failed the saved-reference tolerance")
    if not checks["yahoo_dividend_implied_ratio_max_gap"] <= YAHOO_RATIO_TOLERANCE:
        raise InputCheckFailed("Yahoo dividends could not reproduce Yahoo's reported adjustments")

    replay_bars = bars.loc[str(EVAL_START) : str(EVAL_END), ["Open", "Close"]].rename(
        columns=str.lower
    )
    events, action_checks = _distribution_events(dividends, workbook_bytes, replay_bars.index)
    vintage_bytes = (directory / "_nfci_vintage_table.csv").read_bytes()
    vintage_hash = _digest(vintage_bytes)
    if vintage_hash != prior["nfci"]["table_sha256"]:
        raise InputCheckFailed("NFCI vintage table hash mismatch")
    vintages = pd.read_csv(io.BytesIO(vintage_bytes), parse_dates=COLUMNS[:2])
    decisions = weekly_decisions(vintages, replay_bars.index)
    result.update(
        sources={
            "reference_closes_sha256": reference_hash,
            "pay_date_workbook_sha256": workbook_hash,
            "database_diagnostic_bars_sha256": tape.provenance["bars_sha256"],
            "nfci_vintage_sha256": vintage_hash,
        },
        action_checks=action_checks,
        sessions=len(replay_bars),
        decisions={
            "weeks": len(decisions),
            "fresh_releases": sum(not item.carried for item in decisions),
            "carry_dates": [item.cutoff.date().isoformat() for item in decisions if item.carried],
            "b12_weeks_at_75_percent": sum(item.target == 0.75 for item in decisions),
            "b12_share_of_weeks_at_75_percent": (
                sum(item.target == 0.75 for item in decisions) / len(decisions)
            ),
            "spy_weeks_at_75_percent": 0,
        },
        settings={
            "opening_cash": OPENING_CASH,
            "short_term_tax": SHORT_TERM,
            "long_term_and_qualified_dividend_tax": LONG_TERM,
            "all_cash_dividends_assumed_qualified": True,
            "fee": FEE,
            "slippage": SLIPPAGE,
            "idle_cash_yield": 0,
            "max_leverage": 1.0,
        },
    )
    return replay_bars, {item.fill_session: item.target for item in decisions}, events


if __name__ == "__main__":
    raise SystemExit(main())
