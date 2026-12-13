"""Reverse the dated SPY cash adjustments and test against saved as-traded closes."""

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

from check_score_inputs import EVAL_END, EVAL_START, SYMBOL  # noqa: E402

CLOSE_TOLERANCE = 0.02
REFERENCE_SESSIONS = (
    "2011-06-13",
    "2016-06-13",
    "2021-06-14",
    "2025-06-13",
    "2026-10-23",
)
EXPECTED_DISTRIBUTIONS = 62


def reconstruct_prices(adjusted: pd.DataFrame, distributions: pd.Series) -> pd.DataFrame:
    """Reverse dividend multipliers from newest to oldest on a split-free tape."""
    if (
        adjusted.empty
        or not adjusted.index.is_unique
        or not adjusted.index.is_monotonic_increasing
        or not (np.isfinite(adjusted) & adjusted.gt(0)).all().all()
    ):
        raise ValueError("Expected unique, ordered and positive SPY bars")
    if (
        not distributions.index.is_unique
        or not distributions.index.isin(adjusted.index[1:]).all()
        or not (np.isfinite(distributions) & distributions.gt(0)).all()
    ):
        raise ValueError("Each cash distribution needs a distinct ex-date and prior SPY bar")

    # Yahoo applies A_prev = (P_prev - cash) * F, where F reflects only later payouts.
    # Recover P_prev, then apply the new cumulative factor to both open and close.
    factors = pd.Series(1.0, index=adjusted.index)
    factor = 1.0
    for ex_date, payout in distributions.sort_index(ascending=False).items():
        prior_day = adjusted.index[adjusted.index.get_loc(ex_date) - 1]
        adj_prior_close = adjusted.at[prior_day, "close"]
        prior_close = adj_prior_close / factor + payout
        factor = adj_prior_close / prior_close
        factors.loc[:prior_day] = factor
    return adjusted.div(factors, axis=0)


def _compare(
    adjusted: pd.DataFrame, reconstructed: pd.DataFrame, reference: pd.Series
) -> list[dict[str, Any]]:
    """Measure fixed reference sessions with the same absolute tolerance."""
    checks = []
    for day in REFERENCE_SESSIONS:
        reconstructed_close = float(reconstructed.at[pd.Timestamp(day), "close"])
        reference_close = float(reference.at[day])
        delta = reconstructed_close - reference_close
        checks.append(
            {
                "session": day,
                "database_close": float(adjusted.at[pd.Timestamp(day), "close"]),
                "reconstructed_close": reconstructed_close,
                "reference_close": reference_close,
                "delta_dollars": delta,
                "passed": abs(delta) <= CLOSE_TOLERANCE,
            }
        )
    return checks


def build_parser() -> argparse.ArgumentParser:
    """Specify the pinned window and archived price and distribution references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", type=date.fromisoformat, required=True)
    parser.add_argument("--eval-end", type=date.fromisoformat, required=True)
    parser.add_argument("--issuer-distributions", type=Path, required=True)
    parser.add_argument("--reference-prices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Test the reconstruction without fetching prices or evaluating either portfolio."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.eval_start, args.eval_end) != (EVAL_START, EVAL_END):
        parser.error(f"B12 requires --eval-start {EVAL_START} --eval-end {EVAL_END}")
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    prior_path = study_dir(__file__) / "_b12_score_input_check.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    workbook_bytes = args.issuer_distributions.read_bytes()
    workbook_hash = sha256(workbook_bytes).hexdigest()
    reference_bytes = args.reference_prices.read_bytes()
    reference_hash = sha256(reference_bytes).hexdigest()
    if (
        workbook_hash != prior["spy_distributions"]["sha256"]
        or reference_hash != prior["first_close_check"]["reference_sha256"]
    ):
        parser.error("distribution workbook or A23 close file differs from the pinned input check")
    events = parse_ssga_distributions_xlsx(workbook_bytes, start=EVAL_START, end=EVAL_END)
    if len(events) != EXPECTED_DISTRIBUTIONS:
        parser.error(f"expected {EXPECTED_DISTRIBUTIONS} SPY distributions")
    distributions = pd.Series(
        [event["dividend"] for event in events],
        index=pd.to_datetime([event["ex_date"] for event in events]),
    )
    reference = pd.read_csv(io.BytesIO(reference_bytes), index_col="date")["Close"]
    bars = load_bars([SYMBOL], start=EVAL_START, end=EVAL_END, source="db")
    adjusted = pd.DataFrame({"open": bars.open[SYMBOL], "close": bars.close[SYMBOL]})
    adjusted.index = adjusted.index.tz_localize(None)
    sessions = mcal.get_calendar("NYSE").valid_days(EVAL_START, EVAL_END).tz_localize(None)
    if not adjusted.index.equals(sessions[: len(adjusted)]):
        parser.error("observed SPY bars must cover a contiguous prefix of NYSE sessions")
    reconstructed = reconstruct_prices(adjusted, distributions)
    checks = _compare(adjusted, reconstructed, reference)
    passed = all(check["passed"] for check in checks)
    result = {
        "status": "passed_unscored" if passed else "blocked_unscored",
        "scoring_runs": 0,
        "eval_start": EVAL_START.isoformat(),
        "eval_end": EVAL_END.isoformat(),
        "source": "public.ohlcv via load_bars(source='db'), yfinance, 1d",
        "database_bars_sha256": bars.provenance["bars_sha256"],
        "issuer_workbook_sha256": workbook_hash,
        "a23_reference_csv_sha256": reference_hash,
        "source_bars": len(adjusted),
        "latest_source_bar": adjusted.index[-1].date().isoformat(),
        "cash_distributions": len(distributions),
        "tolerance_dollars": CLOSE_TOLERANCE,
        "checks": checks,
        "provenance": binding(),
    }
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"B12 price reconstruction {'passed' if passed else 'failed'}. Evidence: {args.out}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
