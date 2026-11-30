"""Validate the registered screen's preconditions."""

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cm_dead_stock_first_test as study
import cm_inputs
import pandas as pd
from cm_availability import load_mcgill_frame
from cm_ledger_run import TaxParams, run_book, run_spy
from cm_replay import TargetStep, exit_close, span_end_dates
from cm_signals import scores_by_month
from cm_simulation import simulate_arm, validate_calendar

from ggTrader.utils.binding import git_sha
from ggTrader.utils.io import write_json
from ggTrader.utils.study import repo_root, study_dir

ROOT = repo_root(__file__)

START = "2001-02-01"
END = "2023-12-29"


def git_dirty() -> bool:
    """Return whether tracked files differ from the current commit."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root(__file__),
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


def validate_screen(args: argparse.Namespace) -> None:
    """Refuse changed dates, an existing result, or tracked edits."""
    if (args.eval_start, args.eval_end) != (START, END):
        raise SystemExit("dates differ from registration")
    if args.out.exists():
        raise SystemExit("output already exists")
    if any(args.out.parent.glob("_screen_detail_*.json")):
        raise SystemExit("detail output already exists")
    if git_dirty():
        raise SystemExit("dirty git tree")


def claim_screen(path: Path) -> None:
    """Create the one-shot claim exclusively."""
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"timestamp": datetime.now(timezone.utc).isoformat()}, handle)
    except FileExistsError as exc:
        raise SystemExit("screen already claimed") from exc


# Registered directions: True means larger values rank first.
MEASURES = {
    "ret_12_1": True,
    "ret_6_1": True,
    "resff3_12_1": True,
    "prc_highprc_252d": True,
    "ret_1_0": False,
    "market_equity": False,
    "rvol_21d": False,
    "ivol_capm_252d": False,
    "beta_60m": False,
    "rmax1_21d": False,
    "dolvol_126d": False,
}
COSTS = (0.00183, 0.005)
LOSSES = (0.0, 0.5, 1.0)
HOLDOUT_START = "2020-01-02"
HOLDOUT_END = "2024-12-31"


def cell_grid() -> list[tuple[str, float, float]]:
    """Enumerate every registered setting."""
    return [(m, c, loss) for m in MEASURES for c in COSTS for loss in LOSSES]


def rule_hash() -> str:
    """Hash the complete study code and frozen-copy record."""
    import hashlib

    code = study_dir(__file__) / "code"
    digest = hashlib.sha256()
    for path in sorted([*code.glob("cm_*.py"), code / "frozen_copies.json"]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def require_proof(path: Path | None, commit: str, digest: str) -> None:
    """Require the saved first-test cells and matching clean code identity."""
    if path is None or not path.is_file():
        raise SystemExit("matching regression proof required")
    proof = json.loads(path.read_text())
    expected = json.loads(
        (study_dir(__file__).parent / "dead-stock-first-test" / "_holdout-A.json").read_text()
    )["result"]["strategy"]
    if (
        proof.get("start"),
        proof.get("end"),
        proof.get("matches"),
        proof.get("cell"),
        proof.get("code_commit"),
        proof.get("rule_hash"),
        proof.get("clean"),
    ) != (HOLDOUT_START, HOLDOUT_END, True, expected, commit, digest, True):
        raise SystemExit("regression proof does not match saved cells and current code")


def plan_measure(
    frame: pd.DataFrame,
    measure: str,
    high: bool,
    close: pd.DataFrame,
    release_spans: pd.DataFrame,
    *,
    top_n: int = 50,
    first_decision: str = "2001-01-31",
    last_decision: str = "2023-11-30",
) -> tuple[list[TargetStep], list[dict]]:
    """Build next-session targets using the latest eligible McGill row for each stock."""
    days = pd.DatetimeIndex(close.index)
    if days.tz is not None:
        days = days.tz_convert(None)
    months = pd.Series(days, index=days).groupby(days.to_period("M")).last()
    decisions = [
        d for d in months if pd.Timestamp(first_decision) <= d <= pd.Timestamp(last_decision)
    ]
    steps, coverage = [], []
    for day in decisions:
        current = (
            frame.loc[pd.to_datetime(frame["date"]) <= day]
            .sort_values(["date", "permno"], kind="stable")
            .drop_duplicates("permno", keep="last")
        )
        eligible = current[
            current["shrcd"].isin([10, 11])
            & current["exchcd"].isin([1, 3])
            & current["prc"].abs().ge(5)
        ]
        scores = (
            scores_by_month(eligible, measure, high, [day])
            .loc[day]
            .dropna()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
        )
        active = release_spans[
            (release_spans["first_date"] <= day) & (release_spans["last_date"] >= day)
        ].copy()
        active["priority"] = (
            active["kind"]
            .map({"placeholder": 0, "spell": 1, "linked_yahoo": 2, "yahoo": 3})
            .fillna(9)
        )
        active = (
            active[active["symbol"].isin(close.columns)]
            .sort_values(["priority", "symbol"])
            .drop_duplicates("permno")
        )
        mapping = active.set_index("permno")["symbol"]
        ranked = scores[scores.index.isin(mapping.index)]
        selected = [mapping.loc[i] for i in ranked.index[:top_n]]
        position = days.get_loc(day) + 1
        if position >= len(days):
            continue
        steps.append(
            TargetStep(
                decision_date=day,
                date=days[position],
                targets={s: 1 / len(selected) for s in selected} if selected else {},
            )
        )
        coverage.append(
            {
                "date": str(day.date()),
                "rows": len(current),
                "ranked": len(ranked),
                "skipped": len(current) - len(ranked),
            }
        )
    return steps, coverage


def run_holdout(args: argparse.Namespace) -> None:
    """Reproduce all saved first-test cells and bind proof to this code."""
    if (args.eval_start, args.eval_end) != (HOLDOUT_START, HOLDOUT_END):
        raise SystemExit("holdout dates do not match the first test")
    if args.out.exists() or git_dirty():
        raise SystemExit("output exists or dirty git tree")
    regression_commit = git_sha(ROOT)
    regression_hash = rule_hash()
    if not regression_commit:
        raise SystemExit("regression requires a recorded git commit")
    inputs = cm_inputs.read_early_inputs(HOLDOUT_START, HOLDOUT_END, 1, 1)
    read_start = (
        pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=study.WARMUP_CALENDAR_DAYS)
    ).strftime("%Y-%m-%d")
    spy, _ = cm_inputs.bars_reader.read_close_batched(
        ["SPY"], read_start, HOLDOUT_END, release_id=1
    )
    cells = simulate_arm(
        "A",
        inputs,
        HOLDOUT_START,
        HOLDOUT_END,
        costs=study.COSTS,
        taxes=tuple((name, *rates) for name, rates in study.TAXES.items()),
    )
    saved = json.loads(
        (study_dir(__file__).parent / "dead-stock-first-test" / "_holdout-A.json").read_text()
    )["result"]["strategy"]
    spy_cagr = {}
    for cost in study.COSTS:
        for tax, rates in study.TAXES.items():
            book = run_spy(
                spy["SPY"],
                params=TaxParams(*rates),
                one_way_cost=cost,
                start=HOLDOUT_START,
                end=HOLDOUT_END,
                start_cash=study.START_CASH,
            )
            spy_cagr[(cost, tax)] = book.cagr_after_tax
    actual = {}
    for cell in cells:
        key = study.cell_key(cell["dead_stock_loss"], cell["cost"], cell["tax"])
        result = {field: cell[field] for field in saved[key] if field in cell}
        result["loss"] = cell["dead_stock_loss"]
        result["one_way_cost"] = cell["cost"]
        result["gap_cagr_after_tax_pp"] = (
            cell["cagr_after_tax"] - spy_cagr[(cell["cost"], cell["tax"])]
        ) * 100.0
        actual[key] = result
    expected = {key: saved[key] for key in saved}
    if git_dirty() or git_sha(ROOT) != regression_commit or rule_hash() != regression_hash:
        raise SystemExit("code or checkout changed during regression; no proof written")
    write_json(
        args.out,
        {
            "start": HOLDOUT_START,
            "end": HOLDOUT_END,
            "cell": actual,
            "matches": actual == expected,
            "code_commit": regression_commit,
            "rule_hash": regression_hash,
            "clean": True,
        },
    )
    if actual != expected:
        raise SystemExit("Regression did not match the saved cells exactly")
    print("Regression matched exactly")


def naive_dates(series: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Return a copy indexed by plain dates; the database loader stamps UTC."""
    out = series.copy()
    index = pd.DatetimeIndex(out.index)
    out.index = index.tz_convert(None) if index.tz is not None else index
    return out


def screen_inputs() -> dict:
    """Read the registered rows, release series and database SPY prices."""
    from ggTrader.data.bars import connect_readonly, load_bars

    frame = load_mcgill_frame(2, ["date", "permno", "shrcd", "exchcd", "prc", *MEASURES])
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_convert(None)
    frame = frame[(frame["date"] >= "2000-12-01") & (frame["date"] <= "2023-11-30")]
    conn = connect_readonly()
    try:
        release = cm_inputs.bars_reader.read_release_spans(conn, 1)
    finally:
        conn.close()
    for column in ("first_date", "last_date"):
        release[column] = pd.to_datetime(release[column], utc=True).dt.tz_convert(None)
    wanted = release[release["permno"].notna() & release["permno"].isin(frame["permno"].dropna())]
    provenance: dict = {}
    close, spans = cm_inputs.bars_reader.read_close_batched(
        wanted["symbol"].tolist(), "2001-01-31", END, release_id=1, provenance_out=provenance
    )
    close = naive_dates(close)
    for column in ("first_date", "last_date"):
        if column in spans:
            spans[column] = pd.to_datetime(spans[column], utc=True).dt.tz_convert(None)
    if provenance.get("drift"):
        raise SystemExit("linked Yahoo drift detected; claim retained")
    spy = load_bars(["SPY"], START, END, source="db")
    return {
        "frame": frame,
        "release": wanted,
        "close": close,
        "spans": spans,
        "spy": naive_dates(spy.close["SPY"]),
        "provenance": provenance,
        "spy_provenance": spy.provenance,
    }


def simulate_measure(inputs: dict, measure: str, high: bool) -> tuple[list[dict], list[dict]]:
    """Run six cost and loss readings on the same monthly target steps."""
    close = inputs["close"]
    spans, censored = study.drop_file_end_rows(study._normalise_spans(inputs["spans"]), END)
    if censored:
        raise ValueError("unexpected series censored at CRSP file end")
    steps, coverage = plan_measure(inputs["frame"], measure, high, close, inputs["release"])
    if (
        not steps
        or str(steps[0].decision_date.date()) != "2001-01-31"
        or str(steps[-1].decision_date.date()) != "2023-11-30"
    ):
        raise ValueError("missing registered first or last decision")
    ends = span_end_dates(close, spans)
    flags = spans.drop_duplicates("symbol").set_index("symbol")["has_successor"]
    successors = frozenset(s for s in ends.index if bool(flags.get(s, False)))
    cells = []
    for cost in COSTS:
        for loss in LOSSES:
            book = run_book(
                close,
                steps,
                ends,
                exit_close(close, spans, loss),
                params=TaxParams(0.24, 0.15),
                one_way_cost=cost,
                start=START,
                end=END,
                successors=successors,
                start_cash=study.START_CASH,
            )
            cells.append(
                {
                    "measure": measure,
                    "cost": cost,
                    "dead_stock_loss": loss,
                    "trades": [asdict(t) for t in book.trades],
                    "account_value_daily": [
                        [str(d.date()), float(v)] for d, v in book.account_value.items()
                    ],
                    **study._cell(book),
                }
            )
    return cells, coverage


def screen_comparison(inputs: dict) -> dict:
    """Validate the registered calendar and calculate the SPY comparison."""
    spy = inputs["spy"]
    if (
        spy.index.has_duplicates
        or spy.isna().any()
        or spy.empty
        or spy.index[0] != pd.Timestamp(START)
        or spy.index[-1] != pd.Timestamp(END)
    ):
        raise ValueError("SPY does not cover the registered window")
    validate_calendar(
        inputs["close"].index, spy.ffill().pct_change(fill_method=None).fillna(0), START, END
    )
    comparison = run_spy(
        spy,
        params=TaxParams(0.24, 0.15),
        one_way_cost=0,
        start=START,
        end=END,
        start_cash=study.START_CASH,
    )
    return {"name": "SPY", **study._cell(comparison)}


def add_measure_result(result: dict, measure: str, cells: list[dict], coverage: list[dict]) -> None:
    """Add compact cells and coverage to the screen result."""
    result["cells"].extend(
        {key: value for key, value in cell.items() if key not in {"trades", "account_value_daily"}}
        for cell in cells
    )
    result["coverage"][measure] = coverage


def run_screen(args: argparse.Namespace) -> None:
    """Check proof, claim the family once, and checkpoint the registered screen."""
    validate_screen(args)
    commit, digest = git_sha(ROOT), rule_hash()
    if not commit:
        raise SystemExit("screen requires a recorded commit")
    require_proof(args.regression_proof, commit, digest)
    from ggTrader.data.bars import connect_readonly

    conn = connect_readonly()
    try:
        drift = cm_inputs.bars_reader.read_linked_drift(conn, 1)
    finally:
        conn.close()
    if drift:
        raise SystemExit("linked Yahoo drift detected")
    claim_screen(study_dir(__file__) / "_screen.claim")
    result = {
        "status": "loading",
        "provenance": {
            "code_commit": commit,
            "rule_hash": digest,
            "window": [START, END],
            "command": shlex.join(sys.argv),
            "release_id": 1,
            "mcgill_load_id": 2,
        },
        "cells": [],
        "coverage": {},
    }
    write_json(args.out, result)
    inputs = screen_inputs()
    result["comparison"] = screen_comparison(inputs)
    result["provenance"]["data_release"] = inputs["provenance"]
    result["provenance"]["spy"] = inputs["spy_provenance"]
    for measure, high in MEASURES.items():
        cells, coverage = simulate_measure(inputs, measure, high)
        detail_path = args.out.parent / f"_screen_detail_{measure}.json"
        write_json(
            detail_path, {"measure": measure, "provenance": result["provenance"], "cells": cells}
        )
        add_measure_result(result, measure, cells, coverage)
        del cells
        result["status"] = "scoring"
        write_json(args.out, result)
    if (
        len(result["cells"]) != 66
        or git_dirty()
        or git_sha(ROOT) != commit
        or rule_hash() != digest
    ):
        raise SystemExit("incomplete cells or changed code; claim retained")
    result["status"] = "complete"
    write_json(args.out, result)


def main() -> None:
    """Run the first-test regression or the registered company-measure screen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=["holdout", "screen"], required=True)
    parser.add_argument("--measure", choices=list(MEASURES), default="ret_12_1")
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--eval-end", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regression-proof", type=Path)
    args = parser.parse_args()
    if args.window == "holdout":
        run_holdout(args)
    else:
        run_screen(args)


if __name__ == "__main__":
    main()
