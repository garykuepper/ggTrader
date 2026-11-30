"""Exercise the registered screen without consuming its one-shot claim."""

import argparse
import math
import resource
import tempfile
import time
from pathlib import Path

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import cm_run

HEADLINE = (
    "after_tax_final",
    "cagr_pretax",
    "cagr_after_tax",
    "tax_paid",
    "cost_paid",
    "sharpe",
    "max_drawdown_pct",
)


def check_headline(cell: dict) -> None:
    """Reject invalid metrics or an unverified transaction chain."""
    if not all(math.isfinite(cell[key]) for key in HEADLINE):
        raise ValueError("non-finite headline result")
    if not cell["chain_verified"]:
        raise ValueError("unverified transaction chain")


def check_cells(measure: str, cells: list[dict]) -> None:
    """Require every registered setting and finite headline results."""
    expected = {(measure, cost, loss) for cost in cm_run.COSTS for loss in cm_run.LOSSES}
    actual = {(cell["measure"], cell["cost"], cell["dead_stock_loss"]) for cell in cells}
    if len(cells) != 6 or actual != expected:
        raise ValueError(f"{measure}: missing or duplicate settings")
    for cell in cells:
        check_headline(cell)
        for key in ("trades", "account_value_daily"):
            if key not in cell:
                raise ValueError(f"{measure}: missing {key}")


def run_smoke(out: Path, measures: dict[str, bool]) -> Path:
    """Exercise loading, comparison, simulation, assembly, and serialization."""
    started = time.monotonic()
    inputs = cm_run.screen_inputs()
    result = {
        "status": "scoring",
        "provenance": {"data_release": inputs["provenance"], "spy": inputs["spy_provenance"]},
        "cells": [],
        "coverage": {},
    }
    result["comparison"] = cm_run.screen_comparison(inputs)
    check_headline(result["comparison"])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        suffix=".json", prefix="cm-smoke-", dir=out, delete=False
    ) as handle:
        path = Path(handle.name)
    for measure, high in measures.items():
        cells, coverage = cm_run.simulate_measure(inputs, measure, high)
        check_cells(measure, cells)
        cm_run.write_json(
            path.with_name(f"{path.stem}-{measure}.json"),
            {"measure": measure, "provenance": result["provenance"], "cells": cells},
        )
        cm_run.add_measure_result(result, measure, cells, coverage)
        del cells
    if len(result["cells"]) != 6 * len(measures):
        raise ValueError("incomplete cell count")
    result["status"] = "complete"
    cm_run.write_json(path, result)
    print(
        f"Passed: input loading, SPY and calendar checks, {len(measures)} measures, "
        f"{len(result['cells'])} cells, assembly and JSON serialization."
    )
    print(
        f"Wall time: {time.monotonic() - started:.1f} seconds; peak memory: "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB. Output: {path}"
    )
    return path


def main() -> None:
    """Parse options and run the smoke check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", choices=list(cm_run.MEASURES), default=None)
    parser.add_argument("--all-measures", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(tempfile.gettempdir())
    if args.measure is None:
        args.measure = next(iter(cm_run.MEASURES))
    measures = (
        cm_run.MEASURES if args.all_measures else {args.measure: cm_run.MEASURES[args.measure]}
    )
    run_smoke(args.out, measures)


if __name__ == "__main__":
    main()
