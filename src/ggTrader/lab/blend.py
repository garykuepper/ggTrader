"""Portfolio-of-sleeves blend: gated WFO per sleeve, combined by the vol overlay.

Run each sleeve through the gated WFO and combine its OOS curve with the validated
inverse-vol / target-vol overlay. blend_curves is the pure math (no I/O); run_blend
orchestrates data load, WFO, blend, and persistence.
"""

from __future__ import annotations

from datetime import date
from functools import reduce
from typing import Any, NamedTuple

import pandas as pd

from ggTrader.data.bars import tape_sha256_of
from ggTrader.data.membership import MembershipSource, resolve_source
from ggTrader.lab import persist
from ggTrader.lab.allocation import combine_sleeves
from ggTrader.lab.data import STOCK_BASE_CONFIG
from ggTrader.lab.strategy import LabConfig
from ggTrader.lab.wfo.report import curve_summary


def blend_curves(
    curves: dict[str, pd.Series],
    *,
    target_vol: float = 0.068,
    window: int = 60,
    max_leverage: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Align sleeve OOS equity curves on common dates, blend to a target vol.

    Returns (blend_equity, returns_df, diag). blend_equity is a cumprod curve
    starting at START_CASH; returns_df is the aligned per-sleeve daily returns.
    """
    common = reduce(lambda a, b: a.intersection(b), (c.index for c in curves.values()))
    returns_df = pd.DataFrame(
        {label: curves[label].reindex(common).pct_change(fill_method=None) for label in curves}
    ).dropna()
    blended, diag = combine_sleeves(
        returns_df, target_vol=target_vol, window=window, max_leverage=max_leverage
    )
    start_cash = float(STOCK_BASE_CONFIG["START_CASH"])
    blend_equity = (1.0 + blended).cumprod() * start_cash
    return blend_equity, returns_df, diag


class BlendResult(NamedTuple):
    """Result of ``run_blend``: equity curves, overlay diagnostics, result table and run id."""

    blended_equity: pd.Series
    sleeve_equity: dict[str, pd.Series]
    diag: pd.DataFrame
    table: str
    run_id: str


def _row(label: str, s: dict[str, Any]) -> str:
    return (
        f"| {label} | {s['cagr_pct']:.2f}% | {s['sharpe']:.2f} | {s['sortino']:.2f} "
        f"| {s['ann_vol_pct']:.2f}% | {s['max_drawdown_pct']:.2f}% |"
    )


def _engine_curves(
    sleeves: list[tuple[str, str]],
    cfg: LabConfig,
    eval_start: str,
    eval_end: str,
    market: str,
    base_config: dict,
    snapshot: str | None,
    membership: MembershipSource,
    source: str | None,
    release_id: int | None,
    dead_stock_loss: float,
) -> tuple[dict[str, pd.Series], pd.Series, dict[str, Any]]:
    """Per-sleeve OOS curves, the SPY close and the provenance block, on the engine."""
    # Kept lazy: hoisting would load ggTrader.engine (engine/__init__ configures it at import)
    # before lab.persist has loaded SQLAlchemy and the persistence logger.
    from ggTrader.engine.provenance import (  # noqa: PLC0415 - import-order dependency
        provenance as build_provenance,
    )

    # Kept lazy: lab.strategies calls registry.discover() at import, so hoisting it would put
    # discovery before the engine import and wrap a broken strategy module in StrategyModuleError.
    from ggTrader.lab.strategies import registry  # noqa: PLC0415 - discovery error boundary

    # Kept lazy: tests/lab/test_blend.py and tests/lab/test_cli.py replace these at call time.
    from ggTrader.lab.wfo import WfoNotRun, run_wfo  # noqa: PLC0415 - patched by tests
    from ggTrader.lab.wfo.cli_support import (  # noqa: PLC0415 - patched by tests
        load_run_bars,
        sleeve_inputs,
    )

    es = pd.Timestamp(eval_start, tz="UTC")
    ee = pd.Timestamp(eval_end, tz="UTC")
    bars = load_run_bars(
        sorted({u for _, u in sleeves}),
        cfg,
        es,
        ee,
        snapshot,
        source=source,
        membership=membership,
        release_id=release_id,
    )
    spy_close = bars.close["SPY"].dropna()
    curves: dict[str, pd.Series] = {}
    sources: dict[str, Any] = {}
    rules: dict[str, Any] = {}
    for strategy, universe in sleeves:
        label = f"{strategy}@{universe}"
        if label in curves:
            raise SystemExit(f"duplicate sleeve {label!r}; each strategy@universe must be unique")
        try:
            cls = type(registry.get(strategy))
        except ValueError as exc:
            raise SystemExit(f"blend sleeve {label!r}: {exc}") from exc
        sources[label] = registry.source_sha256(cls)
        sleeve, mask = sleeve_inputs(bars, universe, cfg, es, ee, membership=membership)
        if not sleeve.symbols:
            raise SystemExit(
                f"blend sleeve {label!r}: no symbols available for universe {universe!r}"
            )
        try:
            result = run_wfo(
                strategy,
                cls,
                cfg,
                sleeve,
                spy_close,
                eval_start=eval_start,
                eval_end=eval_end,
                market=market,
                base_config=base_config,
                grid=cls.grid,
                mask=mask,
                dead_stock_loss=dead_stock_loss,
            )
        except WfoNotRun as exc:
            raise SystemExit(
                f"blend sleeve {label!r}: WFO produced no valid folds ({exc})"
            ) from None
        curves[label] = result.oos_equity
        rule = result.diagnostics.get("dead_stock_rule")
        if rule is not None:
            rules[label] = rule
    extra = {"strategy_sources": sources}
    if rules:
        extra["dead_stock_loss"] = dead_stock_loss
        extra["dead_stock_rule"] = rules
    stamp = build_provenance(
        tape_sha256=tape_sha256_of(bars),
        data_release=(bars.provenance or {}).get("data_release"),
        extra=extra,
        membership=membership.provenance(date.fromisoformat(eval_end)),
    )
    return curves, spy_close, stamp


def run_blend(
    sleeves: list[tuple[str, str]],
    cfg: LabConfig,
    eval_start: str,
    eval_end: str,
    *,
    market: str,
    base_config: dict,
    target_vol: float = 0.068,
    window: int = 60,
    max_leverage: float = 1.0,
    snapshot: str | None = None,
    source: str | None = None,
    release_id: int | None = None,
    dead_stock_loss: float = 0.0,
    membership: MembershipSource | None = None,
) -> BlendResult:
    """Run every sleeve through the gated WFO and return the blended result.

    The sleeve OOS curves are combined (inverse-vol -> target-vol) and persisted as a lab run;
    the result is a ``BlendResult``.

    Each sleeve runs through the vectorbt-engine walk-forward (``lab.wfo``) using database bars
    by default (``snapshot`` selects a tape file); the ``lab_runs`` row carries provenance.
    Only strategies ported to the engine contract can be sleeves. ``membership`` is the S&P 500
    list source (``None``: the one selected by ``GGT_MEMBERSHIP``, else an error); its vintage is
    stored in the run's provenance.

    NOTE: max_leverage defaults to 1.0, the deployed value
    (src/ggTrader/paper/overlay.py). Until 2026-11 the default was 2.0 (the idealised research
    value); a run quoted from that default overstated the deployed blend (the trap was hit on
    2026-07-13 and 2026-08-18). Pass 2.0 explicitly for the unconstrained comparison.
    """
    curves, spy_close, stamp = _engine_curves(
        sleeves,
        cfg,
        eval_start,
        eval_end,
        market,
        base_config,
        snapshot,
        resolve_source(membership),
        source,
        release_id,
        dead_stock_loss,
    )

    blend_eq, returns_df, diag = blend_curves(
        curves, target_vol=target_vol, window=window, max_leverage=max_leverage
    )
    common = returns_df.index
    start_cash = float(STOCK_BASE_CONFIG["START_CASH"])
    spy_common = spy_close.reindex(common).ffill()
    spy_bench = start_cash * (spy_common / spy_common.dropna().iloc[0])
    spy_stats = curve_summary(spy_common)

    # Build the report table.
    rows = [
        "| Strategy | CAGR | Sharpe | Sortino | Vol | Max DD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label in curves:
        rows.append(_row(label, curve_summary(curves[label].reindex(common))))
    rows.append(_row("Inverse-vol + target-vol blend", curve_summary(blend_eq)))
    rows.append(_row("SPY", spy_stats))
    table = "\n".join(rows)

    # Persist as a normal lab run.
    persist.init_schema()
    labels = list(curves)
    run_id = persist.start_run(
        f"blend:{','.join(labels)}",
        market,
        "blend",
        eval_start,
        eval_end,
        params={
            "sleeves": labels,
            "target_vol": target_vol,
            "window": window,
            "max_leverage": max_leverage,
            "engine": "vbt",
        },
        provenance=stamp,
    )
    for label in labels:
        sleeve_eq = curves[label].reindex(common)
        persist.write_returns_equity(
            run_id, label, sleeve_eq.pct_change(fill_method=None).dropna(), sleeve_eq, spy_bench
        )
    persist.write_returns_equity(
        run_id, "blend", blend_eq.pct_change(fill_method=None).dropna(), blend_eq, spy_bench
    )
    persist.write_summary(
        run_id,
        "blend",
        curve_summary(blend_eq),
        spy_stats,
        {
            "avg_leverage": float(diag["scale"].mean()),
            "max_leverage": float(diag["scale"].max()),
            "sleeves": labels,
        },
    )
    persist.finish_run(run_id)

    return BlendResult(
        blended_equity=blend_eq,
        sleeve_equity={label: curves[label].reindex(common) for label in labels},
        diag=diag,
        table=table,
        run_id=run_id,
    )
