"""Load inputs and run the walk-forward flow for ``ggt lab --wfo``.

Loads bars and point-in-time membership, runs :func:`~ggTrader.lab.wfo.run.run_wfo`, and writes
each successful result as JSON with a provenance block.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ggTrader.data.bars import Bars, legacy_exclusive_end, load_bars
from ggTrader.data.membership import MembershipSource, resolve_source
from ggTrader.lab.data import equity_universe_between
from ggTrader.lab.strategy import LabConfig
from ggTrader.lab.wfo import inputs
from ggTrader.lab.wfo.report import WfoResult, result_payload
from ggTrader.lab.wfo.run import WfoNotRun, run_wfo

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "lab"


def load_run_bars(
    universes: list[str],
    cfg: LabConfig,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    snapshot: str | None = None,
    source: str | None = None,
    *,
    membership: MembershipSource | None = None,
    release_id: int | None = None,
) -> Bars:
    """Bars for the union of ``universes`` plus SPY, over the warm-up and evaluation window.

    The window ends on the legacy exclusive end so a run is comparable with a legacy run of the
    same ``--eval-end``. ``max_stocks`` truncates each universe alphabetically, as the legacy CLI.
    """
    warmup_days = int(max(cfg.lookback, cfg.min_history_bars) * 1.6) + 60
    data_start = eval_start - pd.Timedelta(days=warmup_days)
    members: set[str] = {"SPY"}
    for universe in universes:
        names = equity_universe_between(
            eval_start, eval_end, universe=universe, membership=membership
        )
        if cfg.max_stocks and len(names) > cfg.max_stocks:
            names = names[: cfg.max_stocks]
        members.update(names)
    return load_bars(
        sorted(members),
        start=str(data_start.date()),
        end=legacy_exclusive_end(eval_end),
        source=source,
        snapshot_path=snapshot,
        release_id=release_id,
    )


def sleeve_inputs(
    bars: Bars,
    universe: str,
    cfg: LabConfig,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    *,
    membership: MembershipSource | None = None,
) -> tuple[Bars, pd.DataFrame]:
    """The sleeve's bars (SPY removed) and its daily eligibility mask."""
    names = equity_universe_between(eval_start, eval_end, universe=universe, membership=membership)
    if cfg.max_stocks and len(names) > cfg.max_stocks:
        names = names[: cfg.max_stocks]
    symbols = [s for s in names if s in set(bars.symbols)]
    sleeve = inputs.subset_bars(bars, symbols)
    mask = inputs.universe_mask(
        sleeve.close,
        universe,
        min_history_bars=cfg.min_history_bars,
        max_stocks=cfg.max_stocks,
        membership=membership,
    )
    return sleeve, mask


def run_vbt_wfo(
    strategy: str,
    universe: str,
    cfg: LabConfig,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    *,
    market: str,
    base_config: dict[str, Any],
    overrides: dict[str, list] | None = None,
    snapshot: str | None = None,
    source: str | None = None,
    result_json: str | None = None,
    dead_stock_loss: float = 0.0,
    release_id: int | None = None,
    membership: MembershipSource | None = None,
) -> WfoResult | str:
    """``ggt lab --wfo``: load, mask, run, print and write the provenance JSON.

    ``membership`` is the S&P 500 list source (``None``: the one selected by ``GGT_MEMBERSHIP``,
    else an error); its vintage is recorded in the result's provenance block.
    """
    from ggTrader.lab.strategies import registry

    try:
        instance = registry.get(strategy)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cls = type(instance)
    membership = resolve_source(membership)
    bars = load_run_bars(
        [universe],
        cfg,
        eval_start,
        eval_end,
        snapshot,
        source=source,
        membership=membership,
        release_id=release_id,
    )
    spy_close = bars.close["SPY"].dropna()
    sleeve, mask = sleeve_inputs(bars, universe, cfg, eval_start, eval_end, membership=membership)
    grid = cls.grid.override(overrides) if overrides else cls.grid
    print(f"  [universe] {universe}: {len(sleeve.symbols)} symbols (engine vbt)", flush=True)
    try:
        result = run_wfo(
            strategy,
            cls,
            cfg,
            sleeve,
            spy_close,
            eval_start=str(eval_start.date()),
            eval_end=str(eval_end.date()),
            market=market,
            base_config=dict(base_config),
            grid=grid,
            mask=mask,
            dead_stock_loss=dead_stock_loss,
        )
    except WfoNotRun as exc:
        # `ggt lab --wfo` prints and returns the message for a window with no fold, as it
        # did when run_wfo returned it; nothing is written.
        print(exc)
        return str(exc)
    write_wfo_json(
        result,
        bars,
        result_json
        or str(
            DEFAULT_RESULTS_DIR
            / f"wfo_{strategy}_{universe}_{eval_start.date()}_{eval_end.date()}_vbt.json"
        ),
        strategy=strategy,
        universe=universe,
        eval_start=str(eval_start.date()),
        eval_end=str(eval_end.date()),
        membership=membership,
    )
    return result


def _asof(fields: dict[str, Any]) -> date | None:
    """The run's evaluation end as a date (for the membership age), if it was given."""
    end = fields.get("eval_end")
    return date.fromisoformat(str(end)) if end else None


def write_wfo_json(
    result: WfoResult,
    bars: Bars,
    path: str,
    *,
    membership: MembershipSource | None = None,
    **fields: Any,
) -> Path:
    """Write the run record with a provenance block.

    The block names the tape, the definitions and (when given) the membership vintage; the
    payload itself is unchanged by it.
    """
    from ggTrader.data.bars import tape_sha256_of
    from ggTrader.engine.provenance import provenance
    from ggTrader.lab.strategies import registry
    from ggTrader.utils.results import write_result_json

    cls = registry.REGISTRY.get(str(fields.get("strategy")))
    # The strategy's own source is part of what produced the number; hash it so an edited
    # or out-of-tree strategy is identified by its result.
    rule = getattr(result, "diagnostics", {}).get("dead_stock_rule")
    extra = registry.source_sha256(cls) if cls else {}
    if rule is not None:
        extra["dead_stock_loss"] = rule["loss"]
    block = provenance(
        tape_sha256=tape_sha256_of(bars),
        data_release=(bars.provenance or {}).get("data_release"),
        extra=extra or None,
        membership=None if membership is None else membership.provenance(_asof(fields)),
    )
    tape = (bars.provenance or {}).get("snapshot") or {}
    release_fields = {
        key: bars.provenance[key]
        for key in ("data_release", "drift")
        if key in (bars.provenance or {})
    }
    if rule is not None:
        release_fields["dead_stock_rule"] = rule
    payload = result_payload(
        result, bars_summary=bars.summary(), tape=tape or None, **release_fields, **fields
    )
    out = write_result_json(path, payload, provenance=block)
    print(f"  result JSON: {out}", flush=True)
    return out
