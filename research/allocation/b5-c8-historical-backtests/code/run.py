"""Unified orchestrator and cross-dataset summary builder for B5 and C8 historical replays."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from b5_c8_hist_ledger import portable_path, validate_safe_historical_path  # noqa: E402

STUDY_DIR = study_dir(__file__)
DEFAULT_MASSIVE_OUT = STUDY_DIR / "_massive_2y_results.json"
DEFAULT_ALPACA_OUT = STUDY_DIR / "_alpaca_10y_results.json"
DEFAULT_A23_OUT = STUDY_DIR / "_a23_20y_results.json"
DEFAULT_SUMMARY_OUT = STUDY_DIR / "_summary.json"
C8_ARM_ORDER = ("spy", "85_15", "static_125", "70_30", "static_150", "sso")
B5_ARM_ORDER = ("overlay", "monthly_75_25", "spy_buy_hold")


def _run_massive(argv: list[str] | None = None) -> int:
    """Lazily import and execute the Massive 2-year historical replay adapter."""
    import b5_c8_hist_massive

    return b5_c8_hist_massive.main(argv)


def _run_alpaca(argv: list[str] | None = None) -> int:
    """Lazily import and execute the Alpaca 10-year historical replay adapter."""
    import b5_c8_hist_alpaca

    return b5_c8_hist_alpaca.main(argv)


def _run_a23(argv: list[str] | None = None) -> int:
    """Lazily import and execute the A23 20-year historical replay adapter."""
    import b5_c8_hist_a23

    return b5_c8_hist_a23.main(argv)


_DATASET_RUNNERS: dict[str, Callable[[list[str] | None], int]] = {
    "massive": _run_massive,
    "alpaca": _run_alpaca,
    "a23": _run_a23,
}


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    """Read a dataset JSON file or raise a descriptive FileNotFoundError."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing prerequisite dataset results JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _compact_arm_metrics(arm: dict[str, Any]) -> dict[str, Any]:
    """Copy scalar summary metrics for one simulated arm while preserving unrounded precision."""
    keys = (
        "net_return",
        "cagr",
        "terminal_cash",
        "max_drawdown",
        "sharpe",
        "recovery_days",
        "taxes_paid",
        "costs",
        "excess_vs_spy",
        "gap_vs_static_125",
        "switches",
        "turnover",
        "mean_spy_exposure",
        "exposure_mismatch_pp",
        "descriptive_only",
        "settlement_date",
        "settlement_day",
    )
    return {k: arm[k] for k in keys if k in arm}


def _compact_block(block: dict[str, Any], arm_order: tuple[str, ...]) -> dict[str, Any]:
    """Extract window dates, checks, and ordered arm summaries from one replay block."""
    arms_raw = block.get("arms", {})
    ordered_arms = {
        name: _compact_arm_metrics(arms_raw[name])
        for name in arm_order
        if name in arms_raw and isinstance(arms_raw[name], dict)
    }
    for name, val in arms_raw.items():
        if name not in ordered_arms and isinstance(val, dict):
            ordered_arms[name] = _compact_arm_metrics(val)
    summary: dict[str, Any] = {}
    for field in (
        "mode",
        "eval_start",
        "eval_end",
        "signal_session",
        "settlement_cutoff",
        "sessions",
        "opening_cash",
        "opening_wealth",
        "descriptive_only",
        "exposure_mismatch_pp",
        "checks",
        "event_counts",
    ):
        if field in block:
            summary[field] = block[field]
    summary["arms"] = ordered_arms
    return summary


def summarize_datasets(
    *,
    massive_path: Path = DEFAULT_MASSIVE_OUT,
    alpaca_path: Path = DEFAULT_ALPACA_OUT,
    a23_path: Path = DEFAULT_A23_OUT,
    eval_start: str = "2006-06-22",
    eval_end: str = "2026-12-15",
) -> dict[str, Any]:
    """Consolidate Massive 2y, Alpaca 10y, and A23 20y JSON outputs into one summary payload."""
    massive = _load_json(massive_path)
    alpaca = _load_json(alpaca_path)
    a23 = _load_json(a23_path)

    alpaca_replay = alpaca.get("replay", {})
    alpaca_c8 = alpaca_replay.get("c8", {}).get("payload", {})
    alpaca_b5_full = alpaca_replay.get("b5_full_2016", {})
    alpaca_b5_post = alpaca_replay.get("b5_post_split", {}).get("payload", {})
    alpaca_b5_10k = alpaca_replay.get("b5_post_split_10k_sensitivity", {})

    massive_c8 = _compact_block(massive.get("c8", {}), C8_ARM_ORDER)
    massive_b5 = _compact_block(massive.get("b5", {}), B5_ARM_ORDER)
    alpaca_c8_summary = _compact_block(alpaca_c8, C8_ARM_ORDER)
    alpaca_b5_summary = _compact_block(alpaca_b5_post, B5_ARM_ORDER)
    alpaca_b5_10k_summary = (
        _compact_block(alpaca_b5_10k, B5_ARM_ORDER) if isinstance(alpaca_b5_10k, dict) else {}
    )
    a23_c8 = _compact_block(a23.get("c8", {}), C8_ARM_ORDER)
    a23_b5 = _compact_block(a23.get("b5", {}), B5_ARM_ORDER)
    a23_b5_10k = _compact_block(a23.get("b5_10k_sensitivity", {}), B5_ARM_ORDER)

    return {
        "study": "b5-c8-historical-backtests",
        "seen_dates_disclosure": (
            "All three historical replays evaluate already-seen market dates and do not "
            "substitute for registered prospective scoring."
        ),
        "windows": {
            "overall_eval_start": eval_start,
            "overall_eval_end": eval_end,
        },
        "source_artifacts": {
            "massive_2y": {
                "path": portable_path(massive_path, ROOT),
                "sha256": _sha256_file(massive_path),
            },
            "alpaca_10y": {
                "path": portable_path(alpaca_path, ROOT),
                "sha256": _sha256_file(alpaca_path),
            },
            "a23_20y": {
                "path": portable_path(a23_path, ROOT),
                "sha256": _sha256_file(a23_path),
            },
        },
        "datasets": {
            "massive_2y": {
                "dataset": massive.get("dataset"),
                "seen_dates_only": massive.get("seen_dates_only"),
                "tax_assumptions": massive.get("tax_assumptions"),
                "c8": massive_c8,
                "b5": massive_b5,
            },
            "alpaca_10y": {
                "dataset": alpaca.get("dataset"),
                "fill_convention": alpaca.get("fill_convention"),
                "capture": alpaca.get("capture"),
                "overlap_vs_massive": alpaca.get("overlap_vs_massive"),
                "engine": alpaca_replay.get("engine"),
                "c8": alpaca_c8_summary,
                "b5_full_2016": alpaca_b5_full,
                "b5_qdi1_block_reason": alpaca_replay.get("b5_qdi1_block_reason"),
                "b5_post_split": alpaca_b5_summary,
                "b5_post_split_10k_sensitivity": alpaca_b5_10k_summary,
            },
            "a23_20y": {
                "dataset": a23.get("dataset"),
                "engine": a23.get("engine"),
                "spy_eligible_fraction": a23.get("spy_eligible_fraction"),
                "fill_convention": a23.get("fill_convention"),
                "seen_dates_diagnostic": a23.get("seen_dates_diagnostic"),
                "a23_metadata": a23.get("a23_metadata"),
                "c8": a23_c8,
                "b5": a23_b5,
                "b5_10k_sensitivity": a23_b5_10k,
            },
        },
        "c8_comparison": {
            "massive_2y": massive_c8,
            "alpaca_10y": alpaca_c8_summary,
            "a23_20y": a23_c8,
        },
        "b5_comparison": {
            "massive_2y": massive_b5,
            "alpaca_10y_post_split": alpaca_b5_summary,
            "a23_20y": a23_b5,
        },
        "b5_10k_sensitivity_comparison": {
            "alpaca_10y_post_split_10k": alpaca_b5_10k_summary,
            "a23_20y_10k": a23_b5_10k,
        },
        "provenance": binding(ROOT),
    }


def format_scoreboard(summary: dict[str, Any]) -> str:
    """Format a compact plain-text scoreboard across all three historical datasets."""
    lines = [
        "Dataset      | Strategy | Window                   | Arm            | "
        "CAGR     | MaxDD    | Sharpe | Terminal Cash"
    ]
    lines.append("-" * 114)
    rows: list[tuple[str, str, dict[str, Any]]] = [
        ("massive_2y", "C8", summary["c8_comparison"]["massive_2y"]),
        ("massive_2y", "B5($1k)", summary["b5_comparison"]["massive_2y"]),
        ("alpaca_10y", "C8", summary["c8_comparison"]["alpaca_10y"]),
        ("alpaca_10y", "B5($1k)", summary["b5_comparison"]["alpaca_10y_post_split"]),
        (
            "alpaca_10y",
            "B5($10k)",
            summary["b5_10k_sensitivity_comparison"]["alpaca_10y_post_split_10k"],
        ),
        ("a23_20y", "C8", summary["c8_comparison"]["a23_20y"]),
        ("a23_20y", "B5($1k)", summary["b5_comparison"]["a23_20y"]),
        ("a23_20y", "B5($10k)", summary["b5_10k_sensitivity_comparison"]["a23_20y_10k"]),
    ]
    for ds_label, strat_label, block in rows:
        window = f"{block.get('eval_start', '?')}..{block.get('eval_end', '?')}"
        for arm_name, metrics in block.get("arms", {}).items():
            cagr = f"{metrics['cagr'] * 100:6.2f}%"
            dd = f"{metrics['max_drawdown'] * 100:6.2f}%"
            sharpe = f"{metrics['sharpe']:6.3f}"
            cash = f"${metrics['terminal_cash']:>11,.2f}"
            lines.append(
                f"{ds_label:<12} | {strat_label:<8} | {window:<24} | {arm_name:<14} | "
                f"{cagr} | {dd} | {sharpe} | {cash}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the unified historical B5 + C8 driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-start", default="2006-06-22", help="overall earliest start date")
    parser.add_argument(
        "--eval-end",
        default="2026-12-15",
        help="overall pinned latest evaluation date",
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "massive", "alpaca", "a23"),
        default="all",
        help="which dataset adapter(s) to execute (ignored with --summarize-existing)",
    )
    parser.add_argument(
        "--engine",
        choices=("fast", "pinned-cli"),
        default="fast",
        help="replay engine passed to Alpaca and A23 adapters",
    )
    parser.add_argument(
        "--summarize-existing",
        action="store_true",
        help="build combined _summary.json from existing dataset JSON outputs without re-running",
    )
    parser.add_argument(
        "--massive-out",
        type=Path,
        default=DEFAULT_MASSIVE_OUT,
        help="Massive 2y summary JSON path",
    )
    parser.add_argument(
        "--alpaca-out",
        type=Path,
        default=DEFAULT_ALPACA_OUT,
        help="Alpaca 10y summary JSON path",
    )
    parser.add_argument(
        "--a23-out",
        type=Path,
        default=DEFAULT_A23_OUT,
        help="A23 20y summary JSON path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SUMMARY_OUT,
        help="combined summary JSON output path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run selected historical dataset replays and/or build the combined summary JSON."""
    args = build_parser().parse_args(argv)
    massive_out = validate_safe_historical_path(args.massive_out)
    alpaca_out = validate_safe_historical_path(args.alpaca_out)
    a23_out = validate_safe_historical_path(args.a23_out)
    summary_out = validate_safe_historical_path(args.out)

    if not args.summarize_existing:
        selected = ("massive", "alpaca", "a23") if args.dataset == "all" else (args.dataset,)
        for name in selected:
            if name == "massive":
                rc = _DATASET_RUNNERS["massive"](["--out", str(massive_out)])
            elif name == "alpaca":
                rc = _DATASET_RUNNERS["alpaca"](["--engine", args.engine, "--out", str(alpaca_out)])
            else:
                rc = _DATASET_RUNNERS["a23"](["--engine", args.engine, "--out", str(a23_out)])
            if rc != 0:
                return rc

    if (
        args.summarize_existing
        or args.dataset == "all"
        or (massive_out.is_file() and alpaca_out.is_file() and a23_out.is_file())
    ):
        summary = summarize_datasets(
            massive_path=massive_out,
            alpaca_path=alpaca_out,
            a23_path=a23_out,
            eval_start=args.eval_start,
            eval_end=args.eval_end,
        )
        write_json(summary_out, summary, strict=True)
        print(format_scoreboard(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
