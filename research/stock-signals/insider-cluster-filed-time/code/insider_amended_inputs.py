"""Check the owner-approved as-traded price and cash distribution inputs."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ggTrader.data.bars import Bars, connect_readonly
from ggTrader.lab.etf_provider_contract import parse_ssga_distributions_xlsx
from ggTrader.utils.manifest import file_record

WORKBOOK_SHA = "8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6"
A23_SPY_SHA = "83c63d73d2d2e5b17bd4a2d484248175ff71a282c501a6eef6ead72b9bd6264d"
CLOSE_TOLERANCE = 0.01
SPY_SPLIT_SOURCES = (
    "https://finabase.io/symbol/spy/dividends",
    "https://www.marilux.dev/en/data/SPY/",
)


@dataclass(frozen=True)
class SpyInputs:
    """A reconstructed price path, the associated cash payouts and its independent check."""

    prices: pd.DataFrame
    payouts: list[dict[str, Any]]
    evidence: dict[str, Any]


def reconstruct(
    adjusted: pd.DataFrame, distributions: pd.Series, terminal_close: float
) -> pd.DataFrame:
    """Remove cash adjustment factors using one level anchor and exact ex-dates."""
    if (
        adjusted.empty
        or not adjusted.index.is_unique
        or not adjusted.index.is_monotonic_increasing
        or not (np.isfinite(adjusted) & adjusted.gt(0)).all().all()
        or not isfinite(terminal_close)
        or terminal_close <= 0
    ):
        raise ValueError("SPY reconstruction requires ordered positive bars and a closing anchor")
    if (
        not distributions.index.is_unique
        or not distributions.index.isin(adjusted.index[1:]).all()
        or not (np.isfinite(distributions) & distributions.gt(0)).all()
    ):
        raise ValueError("Each SPY distribution requires one exact ex-date and preceding close")
    closes = adjusted["close"]
    inverse = terminal_close / float(closes.iloc[-1])
    steps = pd.Series(0.0, index=closes.index)
    prior_indices = adjusted.index.get_indexer(distributions.index) - 1
    steps.iloc[prior_indices] = distributions.to_numpy() / closes.iloc[prior_indices].to_numpy()
    # On an ex-date, the price immediately before the payout had one extra cash adjustment.
    multipliers = inverse + steps.iloc[::-1].cumsum().iloc[::-1]
    return adjusted.mul(multipliers, axis=0)


def reconcile(
    adjusted: pd.DataFrame, payouts: pd.Series, anchor: pd.Series
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Test every A23 close except the single close used to set the price scale."""
    reference = anchor.reindex(adjusted.index)
    if reference.isna().any() or not (np.isfinite(reference) & reference.gt(0)).all():
        raise ValueError("The saved A23 reference does not cover all the SPY sessions")
    rebuilt = reconstruct(adjusted, payouts, float(reference.iloc[-1]))
    checks = pd.DataFrame(
        {
            "adjusted_close": adjusted["close"],
            "rebuilt_close": rebuilt["close"],
            "a23_close": reference,
            "rebuilt_minus_a23": rebuilt["close"] - reference,
        }
    )
    independent = checks.iloc[:-1]
    absolute = independent["rebuilt_minus_a23"].abs()
    failed = absolute.gt(CLOSE_TOLERANCE)
    evidence = {
        "passed": bool(len(absolute) and not failed.any()),
        "close_tolerance_dollars": CLOSE_TOLERANCE,
        "sessions": len(checks),
        "independent_sessions": len(independent),
        "sessions_outside_tolerance": int(failed.sum()),
        "absolute_difference_median_dollars": float(absolute.median()),
        "absolute_difference_max_dollars": float(absolute.max()),
        "worst_session": absolute.idxmax() if len(absolute) else None,
        "scale_anchor": checks.index[-1],
        "checks": checks.reset_index(names="session").to_dict("records"),
    }
    return rebuilt, evidence


def verify_spy(bars: Bars, sessions: pd.DatetimeIndex, workbook: Path, a23_path: Path) -> SpyInputs:
    """Verify workbook and A23 file hashes, then reconstruct the pinned SPY bars."""
    workbook_proof = file_record(workbook)
    a23_proof = file_record(a23_path)
    if workbook_proof["sha256"] != WORKBOOK_SHA or a23_proof["sha256"] != A23_SPY_SHA:
        raise ValueError("SPY distribution workbook or saved A23 price fingerprint differs")
    start, end = sessions[0].date(), sessions[-1].date()
    rows = parse_ssga_distributions_xlsx(workbook.read_bytes(), start=start, end=end)
    if any(row["stcg"] or row["ltcg"] for row in rows):
        raise ValueError("SPY workbook includes an unexpected non-dividend payout")
    for row in rows:
        if date.fromisoformat(row["pay_date"]) < date.fromisoformat(row["ex_date"]):
            raise ValueError("SPY workbook records a payment before its ex-date")
    payouts = pd.Series(
        [float(row["dividend"]) for row in rows],
        index=pd.to_datetime([row["ex_date"] for row in rows], utc=True),
        dtype=float,
    )
    anchor = pd.read_csv(a23_path, usecols=["date", "Close"], parse_dates=["date"]).set_index(
        "date"
    )
    anchor.index = anchor.index.tz_localize("UTC")
    prices = pd.DataFrame(
        {"open": bars.open.loc[sessions, "SPY"], "close": bars.close.loc[sessions, "SPY"]}
    )
    rebuilt, evidence = reconcile(prices, payouts, anchor["Close"])
    return SpyInputs(
        rebuilt,
        rows,
        {
            **evidence,
            "workbook": workbook_proof,
            "anchor_prices": a23_proof,
            "distributions_in_window": len(rows),
            "distributions": rows,
            "published_split_records_in_window": 0,
            "split_sources": SPY_SPLIT_SOURCES,
        },
    )


def _linked_close_rows(
    events: list[dict[str, Any]], release_id: int
) -> tuple[dict[str, str], list[tuple[Any, ...]]]:
    """Read exact CRSP closes through release-approved return-based ticker links."""
    requested = [
        {
            "idx": idx,
            "symbol": row["symbol"],
            "entry_day": row["entry_day"],
            "exit_day": row["exit_day"],
        }
        for idx, row in enumerate(events)
    ]
    conn = connect_readonly()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema || '.' || table_name,
                       string_agg(column_name, ', ' ORDER BY ordinal_position)
                FROM information_schema.columns
                WHERE (table_schema, table_name) IN (
                    ('ref', 'loads'), ('ref', 'release_loads'), ('ref', 'splice_links'),
                    ('market', 'stock_spans'), ('kaggle_crsp', 'daily'))
                GROUP BY table_schema, table_name ORDER BY table_schema, table_name
                """
            )
            schemas = dict(cur.fetchall())
            cur.execute(
                """
                WITH requested AS (
                    SELECT * FROM jsonb_to_recordset(%s::jsonb)
                    AS q(idx int, symbol text, entry_day date, exit_day date)
                ),
                pinned AS (
                    SELECT r.release_id,
                        (d.checks->'derivation_identity'->>'parent_load_id')::bigint AS raw_id
                    FROM ref.release_loads r
                    JOIN ref.loads d ON d.load_id=r.load_id AND d.status='complete'
                    WHERE r.release_id=%s AND r.role='crsp-bars'
                )
                SELECT q.idx, l.permno, e.raw_close, x.raw_close, e.is_midpoint, x.is_midpoint
                FROM requested q CROSS JOIN pinned p
                LEFT JOIN market.stock_spans s ON s.release_id=p.release_id
                    AND s.symbol=q.symbol AND s.kind='linked_yahoo' AND NOT s.possible_double
                LEFT JOIN ref.splice_links l ON l.release_id=p.release_id
                    AND l.symbol=s.symbol AND l.permno=s.permno
                LEFT JOIN market.prices_daily_sources e ON e.source='crsp_daily'
                    AND e.load_id=p.raw_id AND e.permno=l.permno AND e.date=q.entry_day
                LEFT JOIN market.prices_daily_sources x ON x.source='crsp_daily'
                    AND x.load_id=p.raw_id AND x.permno=l.permno AND x.date=q.exit_day
                ORDER BY q.idx
                """,
                (json.dumps(requested), release_id),
            )
            return schemas, cur.fetchall()
    finally:
        conn.close()


def _positive(value: float | None) -> bool:
    """Check one reported price without treating a zero or missing value as a quote."""
    return value is not None and isfinite(value) and value > 0


def stock_coverage(
    bars: Bars,
    events: list[dict[str, Any]],
    release_id: int,
    yahoo: dict[str, int],
) -> dict[str, Any]:
    """Count exact raw fills, linked closing coverage, and action coverage."""
    if bars.flags is None:
        raise ValueError("Combined bars need source and midpoint flags for this check")
    if yahoo["raw_open"] or yahoo["raw_close"]:
        raise ValueError("Historical Yahoo schema changed and needs direct source validation")
    schema, rows = _linked_close_rows(events, release_id)
    daily_columns = set(schema["kaggle_crsp.daily"].split(", "))
    if daily_columns.intersection({"open", "raw_open", "divamt", "retx", "dlret"}):
        raise ValueError("Retained CRSP fields changed and need direct source validation")
    evidence = []
    for idx, permno, raw_entry, raw_exit, entry_mid, exit_mid in rows:
        event = events[idx]
        entry, exit_day = event["entry_day"], event["exit_day"]
        symbol = event["symbol"]
        source, prices = {}, {}
        for side, day in (("entry", entry), ("exit", exit_day)):
            key = pd.Timestamp(day, tz="UTC"), symbol
            bar = bars.flags.loc[key] if key in bars.flags.index else None
            source[side] = str(bar["source"]) if bar is not None else None
            prices[side] = (
                bar is not None and _positive(bar["abs_prc"]) and not bar["midpoint_flag"]
            )
        evidence.append(
            {
                "symbol": symbol,
                "entry_day": entry,
                "exit_day": exit_day,
                "entry_bar_source": source["entry"],
                "exit_bar_source": source["exit"],
                "verified_exact_as_traded_open": False,
                "direct_as_traded_entry_close": bool(prices["entry"]),
                "direct_as_traded_exit_close": bool(prices["exit"]),
                "crsp_linked_security_number": permno,
                "crsp_linked_as_traded_entry_close": _positive(raw_entry) and not entry_mid,
                "crsp_linked_as_traded_exit_close": _positive(raw_exit) and not exit_mid,
                "verified_cash_distribution_coverage": False,
            }
        )
    if len(evidence) != len(events) or [row[0] for row in rows] != list(range(len(events))):
        raise ValueError("CRSP closing coverage did not return exactly one row per possible entry")
    return {
        "possible_entries": len(events),
        "entry_sources": dict(Counter(str(row["entry_bar_source"]) for row in evidence)),
        "exit_sources": dict(Counter(str(row["exit_bar_source"]) for row in evidence)),
        "verified_exact_as_traded_opens": 0,
        "direct_as_traded_entry_closes": sum(
            row["direct_as_traded_entry_close"] for row in evidence
        ),
        "direct_as_traded_exit_closes": sum(row["direct_as_traded_exit_close"] for row in evidence),
        "linked_crsp_as_traded_entry_closes": sum(
            row["crsp_linked_as_traded_entry_close"] for row in evidence
        ),
        "linked_crsp_as_traded_exit_closes": sum(
            row["crsp_linked_as_traded_exit_close"] for row in evidence
        ),
        "linked_crsp_as_traded_closes_at_both_endpoints": sum(
            row["crsp_linked_as_traded_entry_close"] and row["crsp_linked_as_traded_exit_close"]
            for row in evidence
        ),
        "verified_cash_distribution_coverage": 0,
        "missing_at_least_one_required_execution_input": len(evidence),
        "crsp_schema": schema,
        "events": evidence,
    }
