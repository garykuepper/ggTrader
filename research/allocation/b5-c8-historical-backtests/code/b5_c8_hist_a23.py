"""Build and replay the saved A23 (2007-2026) close-only historical ledger for B5 and C8."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas_market_calendars as mcal

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_c8_hist_fast_replay as fast_replay  # noqa: E402
import b5_c8_hist_ledger as hist  # noqa: E402

REQUIRED_SYMBOLS: tuple[str, ...] = ("SPY", "SSO", "BIL")
A23_FILL_CONVENTION = "close_to_close_split_normalized"
DEFAULT_PAY_LAG_DAYS = 7
CALIBRATION_PREFIX_COUNT = 273
HOLDING_PERIOD_DAYS = 60


@dataclass(frozen=True)
class A23ReplaySpec:
    """Paths, verified window bounds, and metadata for an A23 historical replay."""

    a23_dir: Path
    work_dir: Path
    b5_ledger_root: Path
    b5_pin_file: Path
    b5_flat_pin_file: Path
    b5_prefix_file: Path
    b5_first_prior: date
    b5_eval_start: date
    b5_eval_end: date
    b5_last_session: date
    c8_ledger_root: Path
    c8_pin_file: Path
    c8_signal_session: date
    c8_first_traded_session: date
    c8_eval_end: date
    c8_last_session: date
    metadata: dict[str, Any]


@lru_cache(maxsize=1)
def _nyse_calendar() -> mcal.MarketCalendar:
    """Return the cached NYSE calendar instance."""
    return mcal.get_calendar("NYSE")


def _nyse_sessions_between(start: date, end: date) -> tuple[date, ...]:
    """Return consecutive NYSE session dates from start through end inclusive."""
    if end < start:
        return ()
    schedule = _nyse_calendar().schedule(start_date=start, end_date=end)
    if schedule.empty:
        return ()
    return tuple(ts.date() for ts in schedule.index)


def _require_positive_finite(value: float, label: str) -> float:
    """Validate that a numeric price is finite and strictly positive."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be finite and positive, got {value!r}")
    return float(value)


def _require_nonnegative_finite(value: float, label: str) -> float:
    """Validate that a numeric dividend is finite and nonnegative."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative, got {value!r}")
    return float(value)


def _dividend_tax_terms(symbol: str, *, spy_eligible_fraction: float = 1.0) -> tuple[float, str]:
    """Return modeled (eligible_fraction, tax_basis) for an A23 ETF distribution.

    Note: 2008-2009 BIL rows are explicitly tagged ``historical_unqualified_ordinary``
    with ``eligible_fraction=0.0`` and ``ordinary=cash_amount`` as a conservative model.
    """
    if symbol == "SPY":
        frac = float(spy_eligible_fraction)
        return frac, ("historical_spy_qdi" if frac > 0.0 else "historical_spy_unqualified")
    return 0.0, "historical_unqualified_ordinary"


def _verify_manifest_sha256(a23_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify MANIFEST.json exists and every required CSV matches its SHA-256 digest."""
    manifest_path = a23_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing A23 manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid A23 manifest JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"A23 manifest must be a JSON object: {manifest_path}")

    verified: dict[str, dict[str, Any]] = {}
    for symbol in REQUIRED_SYMBOLS:
        filename = f"{symbol}.csv"
        entry = manifest.get(filename)
        if not isinstance(entry, dict):
            raise ValueError(f"missing {filename} entry in A23 manifest")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"missing or invalid sha256 for {filename} in A23 manifest")
        csv_path = a23_dir / filename
        if not csv_path.is_file():
            raise ValueError(f"missing A23 input CSV: {csv_path}")
        actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        verified[filename] = dict(entry)
    return verified


def _modeled_a23_pay_date(ex_date: date) -> date:
    """Compute conservative ex_date + 7d pay_date, strictly after year-turn funding session."""
    candidate = ex_date + timedelta(days=DEFAULT_PAY_LAG_DAYS)
    if candidate.year != ex_date.year:
        year_sessions = _nyse_sessions_between(
            date(candidate.year, 1, 1), date(candidate.year, 1, 15)
        )
        if year_sessions and candidate <= year_sessions[0]:
            if len(year_sessions) < 2:
                raise ValueError(f"no post-year-turn NYSE session for {candidate}")
            return year_sessions[1]
    return candidate


def _parse_a23_csv(
    csv_path: Path,
    symbol: str,
    manifest_entry: dict[str, Any],
    *,
    spy_eligible_fraction: float = 1.0,
) -> tuple[list[hist.HistoricalBar], list[hist.HistoricalDividend]]:
    """Parse one verified A23 CSV into split-normalized close-only bars and dividends."""
    bars: list[hist.HistoricalBar] = []
    dividends: list[hist.HistoricalDividend] = []
    issuer = hist.DEFAULT_ISSUERS[symbol]
    eligible_fraction, tax_basis = _dividend_tax_terms(
        symbol, spy_eligible_fraction=spy_eligible_fraction
    )
    previous_day: date | None = None

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        if not {"date", "Close", "Dividends"} <= columns:
            raise ValueError(
                f"{csv_path.name} missing required columns (date, Close, Dividends): {columns}"
            )
        for row_num, row in enumerate(reader, start=2):
            session_date = date.fromisoformat(row["date"].strip())
            if previous_day is not None and session_date <= previous_day:
                raise ValueError(
                    f"{csv_path.name} row {row_num} date {session_date} is not strictly increasing"
                )
            previous_day = session_date
            close_price = _require_positive_finite(
                float(row["Close"]), f"{symbol} Close on {session_date}"
            )
            div_amount = _require_nonnegative_finite(
                float(row["Dividends"]), f"{symbol} Dividends on {session_date}"
            )
            bars.append(
                hist.HistoricalBar(
                    session_date=session_date,
                    open_price=close_price,
                    close_price=close_price,
                    source_tag=A23_FILL_CONVENTION,
                )
            )
            if div_amount > 0.0:
                dividends.append(
                    hist.HistoricalDividend(
                        ex_date=session_date,
                        pay_date=_modeled_a23_pay_date(session_date),
                        cash_amount=div_amount,
                        issuer=issuer,
                        eligible_fraction=eligible_fraction,
                        ordinary=div_amount,
                        tax_basis=tax_basis,
                        record_date=session_date,
                    )
                )

    if not bars:
        raise ValueError(f"{csv_path.name} contains zero price rows")
    expected_rows = manifest_entry.get("rows")
    if expected_rows is not None and len(bars) != int(expected_rows):
        raise ValueError(f"{csv_path.name} row count {len(bars)} != manifest rows {expected_rows}")
    expected_first = manifest_entry.get("first")
    if expected_first is not None and bars[0].session_date.isoformat() != str(expected_first):
        raise ValueError(
            f"{csv_path.name} first date {bars[0].session_date} != manifest {expected_first}"
        )
    expected_last = manifest_entry.get("last")
    if expected_last is not None and bars[-1].session_date.isoformat() != str(expected_last):
        raise ValueError(
            f"{csv_path.name} last date {bars[-1].session_date} != manifest {expected_last}"
        )
    return bars, dividends


def load_a23_verified_inputs(
    a23_dir: Path,
    *,
    spy_eligible_fraction: float = 1.0,
) -> tuple[
    dict[str, list[hist.HistoricalBar]],
    dict[str, list[hist.HistoricalDividend]],
    dict[str, Any],
]:
    """Verify A23 CSV checksums against MANIFEST.json and load close-only bars and dividends.

    A23 CSVs already contain Yahoo split-normalized closes and dividends, so ``open_price``
    is set equal to ``close_price`` with ``source_tag="close_to_close_split_normalized"`` and
    zero synthetic splits are emitted.
    """
    verified_manifest = _verify_manifest_sha256(a23_dir)
    prices: dict[str, list[hist.HistoricalBar]] = {}
    dividends: dict[str, list[hist.HistoricalDividend]] = {}
    symbol_summary: dict[str, dict[str, Any]] = {}

    for symbol in REQUIRED_SYMBOLS:
        filename = f"{symbol}.csv"
        bars, divs = _parse_a23_csv(
            a23_dir / filename,
            symbol,
            verified_manifest[filename],
            spy_eligible_fraction=spy_eligible_fraction,
        )
        prices[symbol] = bars
        dividends[symbol] = divs
        symbol_summary[symbol] = {
            "rows": len(bars),
            "first": bars[0].session_date.isoformat(),
            "last": bars[-1].session_date.isoformat(),
            "nonzero_dividends": len(divs),
        }

    metadata: dict[str, Any] = {
        "a23_dir": str(a23_dir),
        "fill_convention": A23_FILL_CONVENTION,
        "seen_dates_diagnostic": True,
        "splits_emitted": 0,
        "pay_lag_calendar_days": DEFAULT_PAY_LAG_DAYS,
        "bil_2008_2009_tax_basis": "historical_unqualified_ordinary",
        "manifest": {
            name: {key: entry[key] for key in ("sha256", "rows", "first", "last") if key in entry}
            for name, entry in verified_manifest.items()
        },
        "symbols": symbol_summary,
    }
    return prices, dividends, metadata


def _assert_nyse_aligned(
    bars: Sequence[hist.HistoricalBar], start: date, end: date, label: str
) -> list[hist.HistoricalBar]:
    """Slice bars to [start, end] and verify exact alignment with consecutive NYSE sessions."""
    sliced = [bar for bar in bars if start <= bar.session_date <= end]
    expected = _nyse_sessions_between(start, end)
    actual = tuple(bar.session_date for bar in sliced)
    if not actual or actual != expected:
        raise ValueError(
            f"{label} sessions [{start} .. {end}] do not match NYSE calendar "
            f"(got {len(actual)} vs expected {len(expected)})"
        )
    return sliced


def select_settleable_eval_end(
    sessions: Sequence[date],
    dividends: Sequence[hist.HistoricalDividend],
    last_session: date,
    *,
    start_session: date,
    require_60d_for_all: bool,
) -> date:
    """Return the latest session <= last_session whose in-window distributions all settle.

    Every distribution with ``start_session <= ex_date <= eval_end`` must have its modeled
    ``pay_date <= last_session`` and satisfy the 60-day holding classification horizon by
    ``last_session`` when qualified (B5) or whenever classification facts are present (C8).
    """
    unsettled_ex: list[date] = []
    for div in dividends:
        if div.ex_date < start_session or div.ex_date > last_session:
            continue
        receipt_ok = div.pay_date <= last_session
        needs_60d = require_60d_for_all or div.eligible_fraction > 0.0
        classify_ok = (
            div.ex_date + timedelta(days=HOLDING_PERIOD_DAYS) <= last_session
            if needs_60d
            else receipt_ok
        )
        if not (receipt_ok and classify_ok):
            unsettled_ex.append(div.ex_date)

    cutoff_ex = min(unsettled_ex) if unsettled_ex else None
    eligible = [
        day
        for day in sessions
        if start_session <= day <= last_session and (cutoff_ex is None or day < cutoff_ex)
    ]
    if not eligible:
        raise ValueError(
            f"no settleable eval_end between {start_session} and {last_session} "
            f"(earliest unsettled ex_date={cutoff_ex})"
        )
    return eligible[-1]


def _resolve_requested_eval_end(
    requested: date | None, max_settleable: date, min_start: date, label: str
) -> date:
    """Validate an optional user eval_end override against window bounds."""
    chosen = max_settleable if requested is None else requested
    if chosen < min_start:
        raise ValueError(f"{label} eval_end {chosen} precedes start {min_start}")
    if chosen > max_settleable:
        raise ValueError(
            f"{label} eval_end {chosen} exceeds latest settleable session {max_settleable}"
        )
    if not _nyse_sessions_between(chosen, chosen):
        raise ValueError(f"{label} eval_end {chosen} is not an NYSE session")
    return chosen


def prepare_a23_ledgers(  # noqa: PLR0913
    a23_dir: Path,
    work_dir: Path,
    *,
    b5_eval_end: date | None = None,
    c8_eval_end: date | None = None,
    rebuild: bool = False,
    spy_eligible_fraction: float = 1.0,
) -> A23ReplaySpec:
    """Build verified split-free B5 and C8 historical ledgers and SPY prefix from A23 inputs."""
    safe_work = hist.validate_safe_historical_path(work_dir)
    prices, dividends, metadata = load_a23_verified_inputs(
        a23_dir, spy_eligible_fraction=spy_eligible_fraction
    )

    spy_bars = prices["SPY"]
    sso_bars = prices["SSO"]
    bil_bars = prices["BIL"]
    if len(spy_bars) <= CALIBRATION_PREFIX_COUNT:
        raise ValueError(
            f"need > {CALIBRATION_PREFIX_COUNT} SPY sessions for calibration + scoring, "
            f"got {len(spy_bars)}"
        )

    b5_last_session = min(spy_bars[-1].session_date, bil_bars[-1].session_date)
    b5_first_prior = max(
        bil_bars[0].session_date, spy_bars[CALIBRATION_PREFIX_COUNT - 1].session_date
    )
    b5_nyse = _nyse_sessions_between(b5_first_prior, b5_last_session)
    if len(b5_nyse) < 2:
        raise ValueError("B5 window requires at least one prior session and one scored session")
    b5_eval_start = b5_nyse[1]

    c8_signal_session = max(spy_bars[0].session_date, sso_bars[0].session_date)
    c8_last_session = min(spy_bars[-1].session_date, sso_bars[-1].session_date)
    c8_nyse = _nyse_sessions_between(c8_signal_session, c8_last_session)
    if len(c8_nyse) < 2:
        raise ValueError("C8 window requires at least one signal session and one traded session")
    c8_first_traded_session = c8_nyse[1]

    b5_max_end = select_settleable_eval_end(
        b5_nyse,
        (*dividends["SPY"], *dividends["BIL"]),
        b5_last_session,
        start_session=b5_eval_start,
        require_60d_for_all=False,
    )
    c8_max_end = select_settleable_eval_end(
        c8_nyse,
        (*dividends["SPY"], *dividends["SSO"]),
        c8_last_session,
        start_session=c8_first_traded_session,
        require_60d_for_all=False,
    )
    resolved_b5_end = _resolve_requested_eval_end(b5_eval_end, b5_max_end, b5_eval_start, "B5")
    resolved_c8_end = _resolve_requested_eval_end(
        c8_eval_end, c8_max_end, c8_first_traded_session, "C8"
    )

    b5_spy = _assert_nyse_aligned(spy_bars, b5_first_prior, b5_last_session, "B5 SPY")
    b5_bil = _assert_nyse_aligned(bil_bars, b5_first_prior, b5_last_session, "B5 BIL")
    c8_spy = _assert_nyse_aligned(spy_bars, c8_signal_session, c8_last_session, "C8 SPY")
    c8_sso = _assert_nyse_aligned(sso_bars, c8_signal_session, c8_last_session, "C8 SSO")

    b5_ledger_root = hist.validate_safe_historical_path(safe_work / "b5_ledger")
    b5_pin_file = hist.validate_safe_historical_path(safe_work / "b5_pin_sidecar.json")
    b5_flat_pin_file = hist.validate_safe_historical_path(safe_work / "b5_pin.json")
    b5_prefix_file = hist.validate_safe_historical_path(safe_work / "b5_spy_prefix.json")
    c8_ledger_root = hist.validate_safe_historical_path(safe_work / "c8_ledger")
    c8_pin_file = hist.validate_safe_historical_path(safe_work / "c8_pin.json")

    if rebuild:
        for directory in (b5_ledger_root, c8_ledger_root):
            if directory.exists():
                shutil.rmtree(directory)

    safe_work.mkdir(parents=True, exist_ok=True)
    b5_pin = hist.build_historical_ledger(
        b5_ledger_root,
        b5_pin_file,
        prices={"SPY": b5_spy, "BIL": b5_bil},
        dividends={"SPY": dividends["SPY"], "BIL": dividends["BIL"]},
        splits={},
        source_name=f"a23_{A23_FILL_CONVENTION}",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )
    write_json(b5_flat_pin_file, b5_pin, strict=True)
    hist.build_spy_calibration_prefix(
        spy_bars,
        dividends["SPY"],
        (),
        eval_start=b5_eval_start,
        out_path=b5_prefix_file,
        count=CALIBRATION_PREFIX_COUNT,
    )

    hist.build_historical_ledger(
        c8_ledger_root,
        c8_pin_file,
        prices={"SPY": c8_spy, "SSO": c8_sso},
        dividends={"SPY": dividends["SPY"], "SSO": dividends["SSO"]},
        splits={},
        source_name=f"a23_{A23_FILL_CONVENTION}",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )

    return A23ReplaySpec(
        a23_dir=a23_dir,
        work_dir=safe_work,
        b5_ledger_root=b5_ledger_root,
        b5_pin_file=b5_pin_file,
        b5_flat_pin_file=b5_flat_pin_file,
        b5_prefix_file=b5_prefix_file,
        b5_first_prior=b5_first_prior,
        b5_eval_start=b5_eval_start,
        b5_eval_end=resolved_b5_end,
        b5_last_session=b5_last_session,
        c8_ledger_root=c8_ledger_root,
        c8_pin_file=c8_pin_file,
        c8_signal_session=c8_signal_session,
        c8_first_traded_session=c8_first_traded_session,
        c8_eval_end=resolved_c8_end,
        c8_last_session=c8_last_session,
        metadata=metadata,
    )


def _subprocess_env() -> dict[str, str]:
    """Build subprocess environment with src on PYTHONPATH."""
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


def run_b5_subprocess(spec: A23ReplaySpec, out_json: Path) -> dict[str, Any]:
    """Execute the pinned B5 CLI driver against the prepared A23 ledger."""
    safe_out = hist.validate_safe_historical_path(out_json)
    driver = ROOT / "research" / "allocation" / "b5-volatility-overlay" / "code" / "run.py"
    cmd = [
        sys.executable,
        str(driver),
        "--eval-start",
        spec.b5_eval_start.isoformat(),
        "--eval-end",
        spec.b5_eval_end.isoformat(),
        "--settlement-cutoff",
        spec.b5_last_session.isoformat(),
        "--ledger-root",
        str(spec.b5_ledger_root),
        "--pin-file",
        str(spec.b5_flat_pin_file),
        "--frozen-prefix-file",
        str(spec.b5_prefix_file),
        "--out",
        str(safe_out),
    ]
    subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), check=True)
    return json.loads(safe_out.read_text(encoding="utf-8"))


def run_c8_subprocess(spec: A23ReplaySpec, out_json: Path) -> dict[str, Any]:
    """Execute the pinned C8 Option A CLI driver against the prepared A23 ledger."""
    safe_out = hist.validate_safe_historical_path(out_json)
    driver = (
        ROOT / "research" / "allocation" / "sso-allocation-review" / "code" / "option_a_pilot.py"
    )
    cmd = [
        sys.executable,
        str(driver),
        "--mode",
        "dry-run",
        "--ledger-root",
        str(spec.c8_ledger_root),
        "--ledger-pin",
        str(spec.c8_pin_file),
        "--dry-run-start",
        spec.c8_first_traded_session.isoformat(),
        "--dry-run-end",
        spec.c8_eval_end.isoformat(),
        "--historical-market-clock",
        "--dry-run-with-conservative-settlements",
        "--out",
        str(safe_out),
    ]
    subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), check=True)
    return json.loads(safe_out.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the A23 historical ledger builder and replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--a23-dir",
        type=Path,
        default=ROOT / "data" / "external" / "a23_inputs",
        help="directory containing A23 MANIFEST.json and {SPY,SSO,BIL}.csv",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "data" / "b5_c8_historical" / "a23-2007-2026",
        help="output scratch directory for historical ledgers and SPY prefix",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=study_dir(__file__) / "_a23_20y_results.json",
        help="results JSON path to write",
    )
    parser.add_argument(
        "--b5-eval-end",
        type=date.fromisoformat,
        default=None,
        help="optional YYYY-MM-DD override for B5 eval_end (must settle by last A23 session)",
    )
    parser.add_argument(
        "--c8-eval-end",
        type=date.fromisoformat,
        default=None,
        help="optional YYYY-MM-DD override for C8 eval_end (must settle by last A23 session)",
    )
    parser.add_argument(
        "--spy-eligible-fraction",
        type=float,
        default=0.0,
        help="modeled QDI eligible fraction for A23 SPY dividends (default 0.0 conservative)",
    )
    parser.add_argument(
        "--opening-wealth",
        type=float,
        default=1000.0,
        help="opening cash per arm for B5 fast replay (default 1000.0)",
    )
    parser.add_argument(
        "--engine",
        choices=("fast", "pinned-cli"),
        default="fast",
        help="execution engine: fast in-memory ResearchAccounting v26 or pinned subprocess CLIs",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="build and verify historical ledgers without running B5/C8 replay",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="remove and recreate existing b5_ledger/c8_ledger directories under --work-dir",
    )
    return parser


def _compact_b5_payload(raw_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip high-frequency daily arrays from a B5 output while keeping all summary metrics."""
    if raw_payload is None:
        return None
    res = dict(raw_payload.get("result", {}))
    res.pop("price_cutoffs", None)
    compact_arms = {}
    for arm_name, arm_val in res.get("arms", {}).items():
        if isinstance(arm_val, dict):
            compact_arms[arm_name] = {
                k: v for k, v in arm_val.items() if k not in ("daily_marks", "spy_exposures")
            }
    res["arms"] = compact_arms
    return {**raw_payload, "result": res}


def main(argv: list[str] | None = None) -> int:
    """Build A23 historical ledgers and optionally execute B5 and C8 replays."""
    args = build_parser().parse_args(argv)
    safe_out = hist.validate_safe_historical_path(args.out)
    spec = prepare_a23_ledgers(
        args.a23_dir,
        args.work_dir,
        b5_eval_end=args.b5_eval_end,
        c8_eval_end=args.c8_eval_end,
        rebuild=args.rebuild,
        spy_eligible_fraction=args.spy_eligible_fraction,
    )
    prefix_payload = json.loads(spec.b5_prefix_file.read_text(encoding="utf-8"))
    b5_raw_path = spec.work_dir / "_b5_raw.json"
    c8_raw_path = spec.work_dir / "_c8_raw.json"
    b5_10k_sensitivity = None
    if args.prepare_only:
        b5_result = None
        c8_result = None
    elif args.engine == "fast":
        b5_pin = json.loads(spec.b5_flat_pin_file.read_text(encoding="utf-8"))
        c8_pin_sidecar = json.loads(spec.c8_pin_file.read_text(encoding="utf-8"))
        c8_pin = c8_pin_sidecar.get("ledger_pin", c8_pin_sidecar)
        b5_result = fast_replay.run_fast_b5_replay(
            spec.b5_ledger_root,
            prefix_file=spec.b5_prefix_file,
            eval_start=spec.b5_eval_start,
            eval_end=spec.b5_eval_end,
            settlement_cutoff=spec.b5_last_session,
            pin=b5_pin,
            opening_wealth=args.opening_wealth,
        )
        b5_10k_sensitivity = fast_replay.run_fast_b5_replay(
            spec.b5_ledger_root,
            prefix_file=spec.b5_prefix_file,
            eval_start=spec.b5_eval_start,
            eval_end=spec.b5_eval_end,
            settlement_cutoff=spec.b5_last_session,
            pin=b5_pin,
            opening_wealth=10_000.0,
        )
        c8_result = fast_replay.run_fast_c8_replay(
            spec.c8_ledger_root,
            eval_start=spec.c8_first_traded_session,
            eval_end=spec.c8_eval_end,
            pin=c8_pin,
        )
    else:
        b5_result = _compact_b5_payload(run_b5_subprocess(spec, b5_raw_path))
        c8_result = run_c8_subprocess(spec, c8_raw_path)
    payload = {
        "study": "b5-c8-historical-backtests",
        "dataset": "a23_2007_2026",
        "engine": "prepare_only" if args.prepare_only else args.engine,
        "spy_eligible_fraction": float(args.spy_eligible_fraction),
        "fill_convention": A23_FILL_CONVENTION,
        "seen_dates_diagnostic": True,
        "a23_metadata": spec.metadata,
        "raw_outputs": {
            "b5_raw_out": hist.portable_path(b5_raw_path, ROOT),
            "c8_raw_out": hist.portable_path(c8_raw_path, ROOT),
        },
        "windows": {
            "b5": {
                "prefix_start": prefix_payload["sessions"][0],
                "prefix_end": prefix_payload["sessions"][-1],
                "first_prior": spec.b5_first_prior.isoformat(),
                "eval_start": spec.b5_eval_start.isoformat(),
                "eval_end": spec.b5_eval_end.isoformat(),
                "ledger_last_session": spec.b5_last_session.isoformat(),
            },
            "c8": {
                "signal_session": spec.c8_signal_session.isoformat(),
                "first_traded_session": spec.c8_first_traded_session.isoformat(),
                "eval_end": spec.c8_eval_end.isoformat(),
                "ledger_last_session": spec.c8_last_session.isoformat(),
            },
        },
        "b5": b5_result,
        "b5_10k_sensitivity": b5_10k_sensitivity,
        "c8": c8_result,
        "provenance": binding(ROOT),
    }
    write_json(safe_out, payload, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
