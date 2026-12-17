"""Replay the on-disk Massive 2-year pilot ledgers through B5 and C8 historical runners."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ggTrader.lab.etf_capture import _verified_blob, _verify_ledger, ledger_pin, verify_ledger
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from b5_c8_hist_ledger import (  # noqa: E402
    DEFAULT_ISSUERS,
    HistoricalBar,
    HistoricalDividend,
    HistoricalSplit,
    build_historical_ledger,
    build_spy_calibration_prefix,
    portable_path,
    validate_safe_historical_path,
)

B5_INSTRUMENTS = ("SPY", "BIL")
C8_INSTRUMENTS = ("SPY", "SSO")
B5_ARMS = ("overlay", "monthly_75_25", "spy_buy_hold")
C8_ARMS = ("spy", "70_30", "85_15", "static_125", "static_150", "sso")
SPY_WARMUP_COUNT = 273
TRADING_DAYS_PER_YEAR = 252.0
QUALIFIED_HOLDING_DAYS = 60

DEFAULT_B5_PILOT_DIR = Path("data/b5_option_a/pilot-2024-12-10-2026-12-09")
DEFAULT_C8_PILOT_DIR = Path("data/c8_option_a/pilot-2024-12-09-2026-12-08")
DEFAULT_WORK_DIR = Path("data/b5_c8_historical/massive-2024-2026")


@dataclass(frozen=True)
class MassiveReplaySpec:
    """Paths and pinned dates for one isolated Massive historical B5 + C8 replay."""

    work_dir: Path
    b5_ledger_root: Path
    b5_pin_file: Path
    b5_prefix_file: Path
    b5_eval_start: str
    b5_eval_end: str
    b5_settlement_cutoff: str
    c8_ledger_root: Path
    c8_pin_file: Path
    c8_eval_start: str
    c8_eval_end: str
    b5_raw_out: Path
    c8_raw_out: Path


def _verify_read_only_ledger(ledger_root: Path) -> list[dict[str, Any]]:
    """Cryptographically verify a source ledger without writing anything to it."""
    records = _verify_ledger(ledger_root)
    if not records:
        raise ValueError(f"Source capture ledger is empty or missing: {ledger_root}")
    return verify_ledger(ledger_root, expected_pin=ledger_pin(records))


def _dividend_tax_terms(instrument: str) -> tuple[float, str]:
    """Return conservative historical tax eligibility and basis tag by instrument."""
    if instrument == "SPY":
        return 1.0, "historical_spy_qualified_assumed"
    return 0.0, "historical_unqualified_ordinary"


def _extract_ledger_inputs(
    ledger_root: Path,
    instruments: tuple[str, ...],
) -> tuple[
    dict[str, list[HistoricalBar]],
    dict[str, list[HistoricalDividend]],
    dict[str, list[HistoricalSplit]],
]:
    """Extract raw Massive prices, splits, and distributions from a verified pilot ledger."""
    records = _verify_read_only_ledger(ledger_root)
    allowed = set(instruments)

    prices_by_key: dict[tuple[str, date], HistoricalBar] = {}
    splits_by_key: dict[tuple[str, str], HistoricalSplit] = {}
    payables: dict[tuple[str, str], dict[str, Any]] = {}
    declarations: dict[tuple[str, str], dict[str, Any]] = {}
    dist_blobs: dict[tuple[str, str], dict[str, Any]] = {}

    for record in records:
        symbol = record["instrument"]
        if symbol not in allowed:
            continue
        kind = record["record_kind"]
        source = record["source"]
        issuer = DEFAULT_ISSUERS[symbol]

        if kind == "payable" and source in ("massive", issuer):
            blob = json.loads(_verified_blob(ledger_root, record))
            event_id = str(blob.get("event_id") or record["source_id"])
            payables[(symbol, event_id)] = blob
            continue

        if kind == "declaration" and source in ("massive", issuer):
            blob = json.loads(_verified_blob(ledger_root, record))
            event_id = str(blob.get("event_id") or record["source_id"])
            declarations[(symbol, event_id)] = blob
            continue

        if source != "massive":
            continue

        if kind == "price":
            blob = json.loads(_verified_blob(ledger_root, record))
            session_day = date.fromisoformat(str(blob.get("session_date") or record["source_id"]))
            prices_by_key[(symbol, session_day)] = HistoricalBar(
                session_date=session_day,
                open_price=float(blob["o"]),
                close_price=float(blob["c"]),
                source_tag=str(blob.get("source_tag") or "massive_pilot_raw"),
            )
        elif kind == "split":
            blob = json.loads(_verified_blob(ledger_root, record))
            event_id = str(blob.get("event_id") or record["source_id"])
            eff_raw = blob.get("effective_date") or blob["execution_date"]
            splits_by_key[(symbol, event_id)] = HistoricalSplit(
                effective_date=date.fromisoformat(str(eff_raw)),
                split_from=float(blob["split_from"]),
                split_to=float(blob["split_to"]),
                issuer=str(blob.get("issuer") or issuer),
            )
        elif kind == "distribution":
            blob = json.loads(_verified_blob(ledger_root, record))
            event_id = str(blob.get("event_id") or record["source_id"])
            dist_blobs[(symbol, event_id)] = blob

    bars: dict[str, list[HistoricalBar]] = {sym: [] for sym in instruments}
    for (symbol, _), bar in sorted(prices_by_key.items(), key=lambda item: item[0]):
        bars[symbol].append(bar)

    splits: dict[str, list[HistoricalSplit]] = {sym: [] for sym in instruments}
    for (symbol, _), split in sorted(
        splits_by_key.items(), key=lambda item: (item[0][0], item[1].effective_date, item[0][1])
    ):
        splits[symbol].append(split)

    dividends: dict[str, list[HistoricalDividend]] = {sym: [] for sym in instruments}
    for (symbol, event_id), blob in sorted(
        dist_blobs.items(),
        key=lambda item: (
            item[0][0],
            str(item[1].get("ex_dividend_date") or item[1]["effective_date"]),
            item[0][1],
        ),
    ):
        payable = payables.get((symbol, event_id), {})
        decl = declarations.get((symbol, event_id), {})
        ex_day = date.fromisoformat(str(blob.get("ex_dividend_date") or blob["effective_date"]))
        pay_raw = blob.get("pay_date") or payable.get("pay_date")
        if not pay_raw:
            raise ValueError(f"Missing pay_date for {symbol} distribution {event_id}")
        pay_day = date.fromisoformat(str(pay_raw))
        rec_raw = blob.get("record_date") or payable.get("record_date")
        decl_raw = (
            decl.get("declaration_date")
            or payable.get("declaration_date")
            or blob.get("declaration_date")
        )
        cash_amount = float(blob.get("cash_amount", blob["amount"]))
        eligible_fraction, tax_basis = _dividend_tax_terms(symbol)
        dividends[symbol].append(
            HistoricalDividend(
                ex_date=ex_day,
                pay_date=pay_day,
                cash_amount=cash_amount,
                issuer=DEFAULT_ISSUERS[symbol],
                eligible_fraction=eligible_fraction,
                ordinary=cash_amount,
                tax_basis=tax_basis,
                record_date=date.fromisoformat(str(rec_raw)) if rec_raw else None,
                declaration_date=date.fromisoformat(str(decl_raw)) if decl_raw else None,
            )
        )

    return bars, dividends, splits


def _common_sessions(
    bars: Mapping[str, Sequence[HistoricalBar]], instruments: tuple[str, ...]
) -> list[date]:
    """Return sorted shared sessions across all instruments, rejecting empty/mismatched feeds."""
    session_sets = [{bar.session_date for bar in bars[sym]} for sym in instruments]
    if not all(session_sets):
        raise ValueError("Price feed is empty for one or more instruments")
    first = session_sets[0]
    if any(days != first for days in session_sets[1:]):
        raise ValueError("Instrument session calendars disagree in source ledger")
    return sorted(first)


def _select_b5_window(
    sessions: Sequence[date],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
) -> tuple[date, date, date]:
    """Pick B5 eval_start after 273 SPY closes and latest settled/classifiable eval_end."""
    if len(sessions) < SPY_WARMUP_COUNT + 2:
        raise ValueError(
            f"B5 replay needs at least {SPY_WARMUP_COUNT + 2} sessions, got {len(sessions)}"
        )
    eval_start = sessions[SPY_WARMUP_COUNT]
    last_session = sessions[-1]

    unsettled_ex: list[date] = []
    for sym in B5_INSTRUMENTS:
        for div in dividends.get(sym, ()):
            if div.cash_amount <= 0.0 or div.ex_date < eval_start or div.ex_date > last_session:
                continue
            pos = bisect_left(sessions, div.pay_date)
            if pos >= len(sessions):
                unsettled_ex.append(div.ex_date)
                continue
            is_qualified = div.eligible_fraction > 0.0 and div.stcg == 0.0
            if is_qualified and div.ex_date + timedelta(days=QUALIFIED_HOLDING_DAYS) > last_session:
                unsettled_ex.append(div.ex_date)

    if unsettled_ex:
        cutoff_ex = min(unsettled_ex)
        candidates = [day for day in sessions if eval_start <= day < cutoff_ex]
        if not candidates:
            raise ValueError(
                f"No B5 evaluation session before unsettled distribution on {cutoff_ex}"
            )
        eval_end = candidates[-1]
    else:
        eval_end = last_session

    return eval_start, eval_end, last_session


def _select_c8_window(
    sessions: Sequence[date],
    dividends: Mapping[str, Sequence[HistoricalDividend]],
) -> tuple[date, date]:
    """Pick C8 eval_start at sessions[1] and latest eval_end settled by last_session."""
    if len(sessions) < 3:
        raise ValueError(f"C8 replay needs at least 3 sessions, got {len(sessions)}")
    eval_start = sessions[1]
    last_session = sessions[-1]

    unsettled_ex = [
        div.ex_date
        for sym in C8_INSTRUMENTS
        for div in dividends.get(sym, ())
        if div.cash_amount > 0.0
        and eval_start <= div.ex_date <= last_session
        and div.pay_date > last_session
    ]
    if unsettled_ex:
        cutoff_ex = min(unsettled_ex)
        candidates = [day for day in sessions if eval_start <= day < cutoff_ex]
        if not candidates:
            raise ValueError(
                f"No C8 evaluation session before unsettled distribution on {cutoff_ex}"
            )
        eval_end = candidates[-1]
    else:
        eval_end = last_session

    return eval_start, eval_end


def prepare_massive_historical_inputs(
    source_b5_ledger: Path,
    source_c8_ledger: Path,
    work_dir: Path,
) -> MassiveReplaySpec:
    """Build isolated scratch ledgers, flat B5 pin, and 273-close SPY prefix under work_dir."""
    safe_work = validate_safe_historical_path(work_dir)
    b5_ledger_root = validate_safe_historical_path(safe_work / "b5_ledger")
    b5_pin_file = validate_safe_historical_path(safe_work / "b5_pin.json")
    b5_prefix_file = validate_safe_historical_path(safe_work / "spy_calibration_prefix.json")
    b5_raw_out = validate_safe_historical_path(safe_work / "b5_raw_results.json")
    c8_ledger_root = validate_safe_historical_path(safe_work / "c8_ledger")
    c8_pin_file = validate_safe_historical_path(safe_work / "c8_pin.json")
    c8_raw_out = validate_safe_historical_path(safe_work / "c8_raw_results.json")

    b5_bars, b5_divs, b5_splits = _extract_ledger_inputs(source_b5_ledger, B5_INSTRUMENTS)
    c8_bars, c8_divs, c8_splits = _extract_ledger_inputs(source_c8_ledger, C8_INSTRUMENTS)

    b5_sessions = _common_sessions(b5_bars, B5_INSTRUMENTS)
    c8_sessions = _common_sessions(c8_bars, C8_INSTRUMENTS)
    b5_eval_start, b5_eval_end, b5_cutoff = _select_b5_window(b5_sessions, b5_divs)
    c8_eval_start, c8_eval_end = _select_c8_window(c8_sessions, c8_divs)

    safe_work.mkdir(parents=True, exist_ok=True)
    for scratch_dir in (b5_ledger_root, c8_ledger_root):
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir)

    b5_pin = build_historical_ledger(
        b5_ledger_root,
        b5_pin_file,
        prices=b5_bars,
        dividends=b5_divs,
        splits=b5_splits,
        source_name="massive_historical_b5",
        instruments=B5_INSTRUMENTS,
        include_settlements=True,
    )
    # b5-volatility-overlay/code/run.py expects a flat {"record_count", "final_record_sha256"} file.
    write_json(b5_pin_file, b5_pin, strict=True)

    build_spy_calibration_prefix(
        b5_bars["SPY"],
        b5_divs["SPY"],
        b5_splits["SPY"],
        eval_start=b5_eval_start,
        out_path=b5_prefix_file,
        count=SPY_WARMUP_COUNT,
    )

    build_historical_ledger(
        c8_ledger_root,
        c8_pin_file,
        prices=c8_bars,
        dividends=c8_divs,
        splits=c8_splits,
        source_name="massive_historical_c8",
        instruments=C8_INSTRUMENTS,
        include_settlements=False,
    )

    return MassiveReplaySpec(
        work_dir=safe_work,
        b5_ledger_root=b5_ledger_root,
        b5_pin_file=b5_pin_file,
        b5_prefix_file=b5_prefix_file,
        b5_eval_start=b5_eval_start.isoformat(),
        b5_eval_end=b5_eval_end.isoformat(),
        b5_settlement_cutoff=b5_cutoff.isoformat(),
        c8_ledger_root=c8_ledger_root,
        c8_pin_file=c8_pin_file,
        c8_eval_start=c8_eval_start.isoformat(),
        c8_eval_end=c8_eval_end.isoformat(),
        b5_raw_out=b5_raw_out,
        c8_raw_out=c8_raw_out,
    )


def _cagr_from_total_return(net_return: float, sessions: int) -> float | None:
    """Annualize total return over 252 trading sessions per year."""
    if sessions <= 0 or 1.0 + net_return <= 0.0:
        return None
    return float((1.0 + net_return) ** (TRADING_DAYS_PER_YEAR / sessions) - 1.0)


def _summarize_massive_outputs(
    spec: MassiveReplaySpec,
    b5_payload: Mapping[str, Any],
    c8_payload: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Summarize C8 6-arm and B5 3-arm replay payloads into one compact result document."""
    cons = c8_payload["conservative_split_dividend_dry_run"]
    if not isinstance(cons, Mapping):
        raise ValueError("C8 output missing conservative_split_dividend_dry_run section")
    c8_sessions = int(cons["event_counts"]["sessions"])
    c8_base = cons["comparisons"]["base"]
    c8_arms: dict[str, Any] = {}
    for arm_name in C8_ARMS:
        row = c8_base[arm_name]
        net_return = float(row["net_return"])
        decomp = row["decomposition"]
        sharpe = row.get("sharpe_252")
        c8_arms[arm_name] = {
            "net_return": net_return,
            "cagr": _cagr_from_total_return(net_return, c8_sessions),
            "terminal_cash": float(row["terminal_cash"]),
            "max_drawdown": float(row["max_drawdown"]),
            "sharpe": float(sharpe) if sharpe is not None else None,
            "taxes_paid": float(decomp["taxes_paid"]),
            "costs": float(decomp["trading_costs"]),
            "excess_vs_spy": float(row["excess_vs_spy"]),
            "switches": int(row["switches"]),
            "conservative_settlements": bool(row["conservative_settlements"]),
        }

    b5_result = b5_payload["result"]
    b5_raw_arms = b5_result["arms"]
    spy_total_return = float(b5_raw_arms["spy_buy_hold"]["metrics"]["total_return"])
    b5_arms: dict[str, Any] = {}
    for arm_name in B5_ARMS:
        row = b5_raw_arms[arm_name]
        metrics = row["metrics"]
        net_return = float(metrics["total_return"])
        ann_ret = metrics.get("annualized_return")
        sharpe = metrics.get("sharpe_252")
        mismatch = metrics.get("exposure_mismatch_pp")
        b5_arms[arm_name] = {
            "net_return": net_return,
            "cagr": float(ann_ret) if ann_ret is not None else None,
            "terminal_cash": float(row["settled_terminal_cash"]),
            "max_drawdown": float(metrics["max_drawdown"]),
            "sharpe": float(sharpe) if sharpe is not None else None,
            "taxes_paid": float(metrics["taxes"]),
            "costs": float(metrics["costs"]),
            "excess_vs_spy": net_return - spy_total_return,
            "mean_spy_exposure": float(metrics["mean_spy_exposure"]),
            "exposure_mismatch_pp": float(mismatch) if mismatch is not None else None,
            "descriptive_only": bool(metrics["descriptive_only"]),
        }

    b5_sessions = int(b5_raw_arms["overlay"]["metrics"]["sessions"])
    return {
        "study": "b5-c8-historical-backtests",
        "dataset": "massive_2y",
        "seen_dates_only": True,
        "tax_assumptions": {
            "SPY": "historical_spy_qualified_assumed (eligible_fraction=1.0)",
            "BIL": "historical_unqualified_ordinary (eligible_fraction=0.0)",
            "SSO": "historical_unqualified_ordinary (eligible_fraction=0.0)",
        },
        "windows": {
            "b5": {
                "eval_start": spec.b5_eval_start,
                "eval_end": spec.b5_eval_end,
                "settlement_cutoff": spec.b5_settlement_cutoff,
            },
            "c8": {
                "eval_start": spec.c8_eval_start,
                "eval_end": spec.c8_eval_end,
            },
        },
        "raw_outputs": {
            "b5_raw_out": portable_path(spec.b5_raw_out, repo_root or ROOT),
            "c8_raw_out": portable_path(spec.c8_raw_out, repo_root or ROOT),
        },
        "c8": {
            "eval_start": str(cons["eval_start"]),
            "eval_end": str(cons["eval_end"]),
            "signal_session": str(cons["signal_session"]),
            "sessions": c8_sessions,
            "checks": dict(cons["checks"]),
            "event_counts": dict(cons["event_counts"]),
            "arms": c8_arms,
        },
        "b5": {
            "eval_start": str(b5_result["eval_start"]),
            "eval_end": str(b5_result["eval_end"]),
            "settlement_cutoff": str(b5_result["settlement_cutoff"]),
            "sessions": b5_sessions,
            "opening_wealth": float(b5_result["opening_wealth"]),
            "descriptive_only": bool(b5_result["descriptive_only"]),
            "exposure_mismatch_pp": float(b5_result["exposure_mismatch_pp"]),
            "arms": b5_arms,
        },
        "provenance": binding(repo_root or ROOT),
    }


def run_massive_replay(
    spec: MassiveReplaySpec,
    *,
    python_exe: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Invoke the B5 and C8 CLI runners in subprocesses and return summarized metrics."""
    validate_safe_historical_path(spec.work_dir)
    validate_safe_historical_path(spec.b5_raw_out)
    validate_safe_historical_path(spec.c8_raw_out)

    repo = (repo_root or ROOT).resolve()
    python = Path(python_exe) if python_exe is not None else Path(sys.executable)
    env = os.environ.copy()
    src_dir = str(repo / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    b5_driver = repo / "research/allocation/b5-volatility-overlay/code/run.py"
    c8_driver = repo / "research/allocation/sso-allocation-review/code/option_a_pilot.py"

    b5_cmd = [
        str(python),
        str(b5_driver),
        "--eval-start",
        spec.b5_eval_start,
        "--eval-end",
        spec.b5_eval_end,
        "--settlement-cutoff",
        spec.b5_settlement_cutoff,
        "--ledger-root",
        str(spec.b5_ledger_root),
        "--pin-file",
        str(spec.b5_pin_file),
        "--frozen-prefix-file",
        str(spec.b5_prefix_file),
        "--out",
        str(spec.b5_raw_out),
    ]
    subprocess.run(b5_cmd, cwd=repo, env=env, check=True)

    c8_cmd = [
        str(python),
        str(c8_driver),
        "--mode",
        "dry-run",
        "--ledger-root",
        str(spec.c8_ledger_root),
        "--ledger-pin",
        str(spec.c8_pin_file),
        "--dry-run-start",
        spec.c8_eval_start,
        "--dry-run-end",
        spec.c8_eval_end,
        "--historical-market-clock",
        "--dry-run-with-conservative-settlements",
        "--out",
        str(spec.c8_raw_out),
    ]
    subprocess.run(c8_cmd, cwd=repo, env=env, check=True)

    b5_payload = json.loads(spec.b5_raw_out.read_text(encoding="utf-8"))
    c8_payload = json.loads(spec.c8_raw_out.read_text(encoding="utf-8"))
    return _summarize_massive_outputs(spec, b5_payload, c8_payload, repo_root=repo)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Massive 2-year historical replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-b5-ledger",
        type=Path,
        default=ROOT / DEFAULT_B5_PILOT_DIR,
        help="read-only B5 pilot capture ledger directory",
    )
    parser.add_argument(
        "--source-c8-ledger",
        type=Path,
        default=ROOT / DEFAULT_C8_PILOT_DIR,
        help="read-only C8 pilot capture ledger directory",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / DEFAULT_WORK_DIR,
        help="isolated scratch directory for historical ledgers and raw outputs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=study_dir(__file__) / "_massive_2y_results.json",
        help="summary results JSON path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Prepare scratch Massive ledgers, run B5 + C8 replays, and write summary JSON."""
    parser = build_parser()
    args = parser.parse_args(argv)
    work_dir = validate_safe_historical_path(args.work_dir)
    out_path = validate_safe_historical_path(args.out)

    spec = prepare_massive_historical_inputs(
        args.source_b5_ledger,
        args.source_c8_ledger,
        work_dir,
    )
    summary = run_massive_replay(spec, repo_root=ROOT)
    write_json(out_path, summary, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
