"""Check the owner-approved as-traded price and cash distribution inputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from math import isclose, isfinite, prod
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from capture_yahoo_stock_inputs import GAP_BASELINE_SHA, LAST, START, select_price_gaps
from insider_cluster_filed_time import HOLD_SESSIONS
from insider_score_book import SpinOff
from insider_stock_sources import (
    RELEASE_ID,
    archive_inventory,
    crsp_action_evidence,
    crsp_candidates,
    has_dated_identity,
)

from ggTrader.data.bars import Bars, connect_readonly
from ggTrader.lab.etf_provider_contract import parse_ssga_distributions_xlsx
from ggTrader.utils.binding import binding
from ggTrader.utils.json_safe import canonical_hash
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


def share_factor(actions: list[dict[str, Any]], day: str) -> float:
    """Undo the capture's share restatements effective strictly after an endpoint."""
    return prod((action["ratio"] for action in actions if action["date"] > day), start=1.0)


def exact_crsp_close(rows: list[dict[str, Any]], day: str) -> float | None:
    """Take only the positive traded close on the supplied session."""
    prices = [row["prc"] for row in rows if row["date"] == day]
    if len(prices) > 1:
        raise ValueError(f"Duplicate CRSP observation on {day}")
    return prices[0] if prices and _positive(prices[0]) else None


def entry_identity(event: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    """Attach the filing identity only after confirming all registered dates."""
    if (
        event["symbol"],
        event["entry_day"],
        event.get("exit_day", event["scheduled_exit_day"]),
    ) != (saved["symbol"], saved["entry_day"], saved["exit_day"]):
        raise ValueError("Yahoo input does not match its pinned event")
    return {
        "issuer_cik": event["issuer_cik"],
        "filing_accession": event["purchases"][-1]["accession"],
        "filing_day": event["public_day"],
        "symbol": event["symbol"],
        "entry_day": event["entry_day"],
        "entry_open_utc": event["entry_open_utc"],
        "scheduled_exit_day": event["scheduled_exit_day"],
        "exit_day": saved["exit_day"],
        "ended_day_no_successor": event["ended_day_no_successor"],
    }


EVAL_START = "2015-01-02"
EVAL_END = "2024-12-31"
MINIMUM_VERIFIED = 120
POSSIBLE_ENTRIES = 146
PRICE_RECOVERY_SHA256 = "96b92c886dc361224257f1eec69d0c2c780bb5c83b32c1088798e3b74ce7cc77"
CASH_RATIO_TOLERANCE = 2e-5
PROVIDER_MILL = "0.001"
MEMBERSHIP_SHA256 = "0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5"
CAPTURE_CHECK_SHA256 = "7ecaecd68bfcd3fbbfe90be070b292b334b2b5d3743d7d75a88b353f3cdde316"
CLOSE_RELATIVE_TOLERANCE = 0.01
STUDY = study_dir(__file__)
UNCONFIRMED_SHARE_RESTATEMENT = (
    "later_share_restatement_lacks_independent_share_change_confirmation"
)


def _source_record(path: Path) -> dict[str, Any]:
    """Record repository paths relative to the checkout and archive paths absolutely."""
    absolute = path.resolve()
    record = file_record(absolute)
    if absolute.is_relative_to(ROOT):
        record["path"] = absolute.relative_to(ROOT).as_posix()
    return record


def _pinned_file(path: Path, proof: dict[str, Any]) -> dict[str, Any]:
    """Measure and validate a retained file independently of its stored location."""
    measured = _source_record(path)
    if any(measured[field] != proof[field] for field in ("sha256", "bytes") if field in proof):
        raise ValueError(f"Retained source fingerprint differs: {path}")
    return measured


def _capture_inputs(study: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Read the registered population and verify every member of the retained capture."""
    capture_path = study / "_standard_yahoo_input_check.json"
    capture_proof = _pinned_file(capture_path, {"sha256": CAPTURE_CHECK_SHA256})
    saved = json.loads(capture_path.read_text())
    prior = saved["provenance"]
    coverage_path = study / "_event_coverage.json"
    coverage_proof = _pinned_file(coverage_path, prior["coverage"])
    preflight_proof = _pinned_file(
        study / "_amended_score_preflight.json", prior["prior_input_checks"]
    )
    capture_manifest_path = Path(prior["capture_manifest"]["path"])
    manifest_proof = _pinned_file(capture_manifest_path, prior["capture_manifest"])
    manifest = json.loads(capture_manifest_path.read_text())
    _pinned_file(coverage_path, manifest["coverage_record"])
    coverage = json.loads(coverage_path.read_text())
    membership = coverage["provenance"]
    if (
        membership["membership_sha256"] != MEMBERSHIP_SHA256
        or membership["membership"]["load_id"] != 4
        or prior["combined_release_id"] != RELEASE_ID
        or any(
            (doc["eval_start"], doc["eval_end"]) != (EVAL_START, EVAL_END)
            for doc in (saved, coverage)
        )
    ):
        raise ValueError("Saved dates, membership or release differ from the registration")
    events = []
    by_session = {
        (row["symbol"], row["entry_day"], row["exit_day"]): row
        for row in coverage["events"]
        if row["disposition"] == "admitted"
    }
    for index, check in enumerate(saved["events"]):
        key = (check["symbol"], check["entry_day"], check["exit_day"])
        events.append({"index": index, **entry_identity(by_session.pop(key), check)})
    keys = {(row["issuer_cik"], row["filing_accession"], row["entry_day"]) for row in events}
    if len(keys) != len(events) or by_session or len(events) != POSSIBLE_ENTRIES:
        raise ValueError("Verification needs one row per pinned possible entry")

    measured = 0
    for record in manifest["records"].values():
        for field in ("file", "raw_response"):
            if field in record:
                _pinned_file(Path(record[field]["path"]), record[field])
                measured += 1
    if measured != saved["capture"]["files_rehashed"]:
        raise ValueError("Retained capture does not include the original file count")
    return (
        saved,
        events,
        {
            "capture_summary": capture_proof,
            "coverage": coverage_proof,
            "prior_input_checks": preflight_proof,
            "manifest": manifest_proof,
            "capture_files_verified": measured,
            "manifest_data": manifest,
        },
    )


def _supplemental_records(
    path: Path, study: Path, original: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Bind a completed or provider-stopped supplement to the registered gap rows."""
    gaps, baseline = select_price_gaps(study / "_stock_price_verification.json")
    symbols = sorted({row["symbol"] for row in gaps})
    manifest = json.loads(path.read_text())
    if (
        manifest["status"] not in {"completed", "provider_stopped"}
        or manifest.get("gap_baseline", {}).get("sha256") != baseline["sha256"]
        or manifest["symbols"] != symbols
        or not set(manifest["records"]).issubset(symbols)
        or any(
            manifest[field] != original[field]
            for field in (
                "capture_start",
                "capture_end_inclusive",
                "protocol_dates",
                "possible_entries",
                "source",
                "yfinance_version",
                "transport",
            )
        )
    ):
        raise ValueError("Supplemental Yahoo capture differs from the registered gap selection")
    _pinned_file(study / "_event_coverage.json", manifest["coverage_record"])
    for record in manifest["records"].values():
        for field in ("file", "raw_response"):
            if record["status"] == "captured" or field in record:
                proof = record[field]
                retained = Path(proof["path"]).resolve()
                if retained.parent != path.resolve().parent:
                    raise ValueError("Supplemental Yahoo capture file is outside its archive")
                _pinned_file(retained, {"sha256": proof["sha256"], "bytes": proof["bytes"]})
    return {
        row["index"]: manifest["records"][row["symbol"]]
        for row in gaps
        if row["symbol"] in manifest["records"]
    }, _source_record(path)


def _spin_off_factor_matches(record: dict[str, Any]) -> bool:
    """Reproduce the parent price adjustment from the distributed child value."""
    prior = record["parent_prior_close"]
    child_value = record["child_price"] * record["child_shares_per_parent"]
    return 0 < child_value < prior and isclose(
        record["factor"], prior / (prior - child_value), rel_tol=1e-12
    )


def _adjustment_records(path: Path) -> dict[tuple[int, int, str], dict[str, Any]]:
    """Load archived independent evidence keyed by issuer, security and effective session."""
    result = {}
    for record in json.loads(path.read_text()):
        key = (record["issuer_cik"], record["permno"], record["date"])
        factor = record["factor"]
        if (
            key in result
            or any(type(value) is not int or value <= 0 for value in key[:2])
            or date.fromisoformat(key[2]).isoformat() != key[2]
            or type(factor) not in (int, float)
            or not _positive(factor)
            or record["event_type"] not in {"split", "spin_off"}
            or record["security_class"] != "common stock"
            or not record["method"].strip()
            or not record["sources"]
        ):
            raise ValueError(f"Invalid independent price adjustment: {key}")
        if record["event_type"] == "spin_off" and not _spin_off_factor_matches(record):
            raise ValueError(f"Independent spin-off calculation differs: {key}")
        for source in record["sources"]:
            url = urlsplit(source["url"])
            if url.scheme != "https" or not url.hostname or not source["locator"].strip():
                raise ValueError(f"Missing independent source citation: {key}")
            if url.hostname == "yahoo.com" or url.hostname.endswith(".yahoo.com"):
                raise ValueError(f"Yahoo cannot independently verify its own adjustment: {key}")
            _pinned_file(
                Path(source["path"]), {"sha256": source["sha256"], "bytes": source["bytes"]}
            )
        result[key] = record
    return result


def _retained_archive_diagnostics(
    study: Path, exclusions: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Carry forward the pinned inventory of archives outside the registered price check."""
    path = study / "_stock_price_verification.json"
    proof = _pinned_file(path, {"sha256": GAP_BASELINE_SHA})
    baseline = json.loads(path.read_text())
    by_key = {
        (row["issuer_cik"], row["filing_accession"], row["entry_day"]): row
        for row in baseline["events"]
    }
    excluded_details = {}
    for row in exclusions:
        key = (row["issuer_cik"], row["filing_accession"], row["entry_day"])
        prior = by_key[key]
        if prior["exit_day"] != row["exit_day"]:
            raise ValueError("Archived diagnostic dates differ from the registered entry")
        excluded_details[row["index"]] = prior.get("independent_archive_leads", {})
    return {
        "carried_from_price_baseline": proof,
        "count_scope": "baseline exclusions",
        **baseline["independent_archive_inventory"],
    }, excluded_details


def _independent_adjustment(
    row: dict[str, Any], action: dict[str, Any], records: dict[tuple[int, int, str], dict[str, Any]]
) -> dict[str, Any] | None:
    """Corroborate the provider factor without treating a spin-off as a share split."""
    if not records:
        return None
    record = records.get((row["issuer_cik"], row["crsp_permno"], action["date"]))
    if record is None:
        return None
    factor = record["factor"]
    error = abs(action["ratio"] - factor) / factor
    if record["event_type"] == "split":
        corroborated = error <= 1e-9
    else:
        observed = action.get("crsp_daily_share_and_return_evidence") or {}
        corroborated = (
            observed.get("prior_close") == record["parent_prior_close"]
            and error <= CLOSE_RELATIVE_TOLERANCE
        )
    return {**record, "relative_difference": error, "corroborated": corroborated}


def _endpoint_prices(
    record: dict[str, Any], *, cash: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read exact Yahoo chart observations and check the processed CSV share actions."""
    if record["status"] != "captured":
        return {}, []
    with Path(record["file"]["path"]).open(newline="", encoding="utf-8") as handle:
        csv_rows = {row["session"][:10]: row for row in csv.DictReader(handle)}
    if len(csv_rows) != record["rows"]:
        raise ValueError("Yahoo CSV has missing or duplicate sessions")
    raw = json.loads(Path(record["raw_response"]["path"]).read_text())["chart"]["result"][0]
    zone = ZoneInfo(raw["meta"]["exchangeTimezoneName"])
    candles = raw["indicators"]["quote"][0]
    stamps = raw["timestamp"]
    sessions = [datetime.fromtimestamp(stamp, zone).date().isoformat() for stamp in stamps]
    observations = {
        day: {
            "chart_timestamp": datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
            "open": open_price,
            "close": close,
        }
        for day, stamp, open_price, close in zip(
            sessions, stamps, candles["open"], candles["close"], strict=True
        )
    }
    if len(observations) != len(sessions):
        raise ValueError("Yahoo chart repeats a daily session")
    if cash:
        chart_cash = {}
        for action in (raw.get("events") or {}).get("dividends", {}).values():
            day = datetime.fromtimestamp(action["date"], zone).date().isoformat()
            # Yahoo can include an action on the exclusive end date of the capture.
            if not START <= day <= LAST:
                continue
            if day in chart_cash or not _positive(action["amount"]):
                raise ValueError(f"Invalid or repeated chart cash distribution on {day}")
            chart_cash[day] = action["amount"]
        other_actions = (raw.get("events") or {}).keys() - {"dividends", "splits"}
        for kind in other_actions:
            for action in raw["events"][kind].values():
                day = datetime.fromtimestamp(action["date"], zone).date().isoformat()
                if START <= day <= LAST:
                    observations[day].setdefault("other_actions", []).append(kind)
    dates = sorted(csv_rows)
    ratios = {
        datetime.fromtimestamp(action["date"], zone).date().isoformat(): action
        for action in (raw.get("events") or {}).get("splits", {}).values()
    }
    actions = []
    for index, day in enumerate(dates):
        row = csv_rows[day]
        quotes = observations.get(day)
        if quotes is None:
            raise ValueError(f"Yahoo CSV has no chart observation on {day}")
        for field in ("open", "close"):
            stored = float(row[field.title()]) if row[field.title()] else None
            charted = quotes[field]
            if stored != charted and (
                stored is None or charted is None or not isclose(stored, charted, rel_tol=1e-12)
            ):
                raise ValueError(f"Yahoo chart and CSV disagree on the {field} for {day}")
        quotes["adjusted_close"] = float(row["Adj Close"]) if row["Adj Close"] else None
        quotes["cash_dividend"] = float(row["Dividends"])
        if cash:
            quotes["chart_cash_dividend"] = chart_cash.pop(day, 0.0)
        ratio = float(row["Stock Splits"])
        if ratio != 0:
            action = ratios.pop(day, {})
            numerator, denominator = action.get("numerator"), action.get("denominator")
            if (
                not all(_positive(value) for value in (ratio, numerator, denominator))
                or abs(numerator / denominator - ratio) > 1e-9
            ):
                raise ValueError("Yahoo chart and CSV disagree on a split ratio")
            actions.append(
                {
                    "date": day,
                    "ratio": ratio,
                    "prior_date": dates[index - 1] if index else None,
                    "provider_label": "Stock Splits",
                    "chart_record": action,
                }
            )
    if ratios:
        raise ValueError("Retained Yahoo CSV omits a chart share-adjustment date")
    if cash and chart_cash:
        raise ValueError(
            f"Retained Yahoo CSV omits chart distribution sessions: {sorted(chart_cash)}"
        )
    return observations, actions


def _compare_close(yahoo: float | None, crsp: float | None, factor: float = 1.0) -> float | None:
    """Measure relative difference only for two observed positive closing prices."""
    return abs(yahoo * factor - crsp) / crsp if _positive(yahoo) and _positive(crsp) else None


def _pair_agrees(sides: list[dict[str, Any]], field: str) -> bool:
    """Require a passing independent comparison at each endpoint."""
    return all(
        side[field] is not None and side[field] <= CLOSE_RELATIVE_TOLERANCE for side in sides
    )


def corroborate_ratio(ratio: float, observation: dict[str, Any]) -> bool:
    """Check that traded closes, total return and shares support Yahoo's scale change."""
    values = [
        observation.get(field) for field in ("prior_close", "close", "prior_shares", "shares")
    ]
    total_return = observation.get("total_return")
    if (
        not _positive(ratio)
        or not all(_positive(value) for value in values)
        or (total_return is None or not isfinite(total_return))
    ):
        return False
    prior, close, prior_shares, shares = values
    return (
        abs(prior * (1 + total_return) / close / ratio - 1) <= CLOSE_RELATIVE_TOLERANCE
        and abs(shares / prior_shares / ratio - 1) <= CLOSE_RELATIVE_TOLERANCE
    )


def _assemble_row(
    event: dict[str, Any],
    saved: dict[str, Any],
    provider: dict[str, Any],
    bars: dict[str, Any],
    actions: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    verify_saved_quotes: bool = True,
) -> dict[str, Any]:
    """Reproduce each baseline quote and adopt a new match only after the dated join."""
    linked = [
        row for row in candidates if row["permno"] is not None and has_dated_identity(row, event)
    ]
    original = [saved[f"crsp_{side}_close"] for side in ("entry", "exit")]
    permno = saved["linked_crsp_permno"]
    candidate_source = "release_1_approved_splice" if permno is not None else None
    new = [
        side
        for side in linked
        if all(
            exact_crsp_close(side["exact"] or [], event[day]) is not None
            for day in ("entry_day", "exit_day")
        )
    ]
    closes = original
    if any(close is None for close in original) and len(new) == 1:
        permno = new[0]["permno"]
        closes = [
            exact_crsp_close(new[0]["exact"], event[day]) for day in ("entry_day", "exit_day")
        ]
        candidate_source = "release_1_crsp_daily_with_dated_mcgill_and_sec_identity"

    prices = []
    for side, close, baseline in zip(("entry", "exit"), closes, original, strict=True):
        day = event[f"{side}_day"]
        chart = bars.get(day, {})
        factor = share_factor(actions, day) if chart else None
        if verify_saved_quotes and chart.get("close") != saved[f"yahoo_{side}_close"]:
            raise ValueError(
                f"Yahoo chart and saved {side} close disagree for {event['symbol']} {day}"
            )
        prices.append(
            {
                "day": day,
                "yahoo_close": chart.get("close"),
                "yahoo_close_source": "yfinance_retained_chart"
                if _positive(chart.get("close"))
                else None,
                "yahoo_adjusted_close": chart.get("adjusted_close"),
                "yahoo_chart_timestamp": chart.get("chart_timestamp"),
                "share_adjustment_factor": factor,
                "yahoo_close_in_candidate_traded_units": chart["close"] * factor
                if _positive(chart.get("close")) and factor is not None
                else None,
                "crsp_close": close,
                "crsp_source": candidate_source if close is not None else None,
                "baseline_crsp_close": baseline,
                "baseline_relative_difference": _compare_close(chart.get("close"), baseline),
                "basis_adjusted_relative_difference": _compare_close(
                    chart.get("close"), close, factor
                )
                if factor is not None
                else None,
            }
        )
    opening = bars.get(event["entry_day"], {}).get("open")
    if verify_saved_quotes and opening != saved["yahoo_open"]:
        raise ValueError(
            f"Yahoo chart and saved open disagree for {event['symbol']} {event['entry_day']}"
        )
    prices[0].update(
        {
            "yahoo_open": opening,
            "yahoo_open_source": "yfinance_retained_chart" if _positive(opening) else None,
            "candidate_as_traded_open": opening * prices[0]["share_adjustment_factor"]
            if _positive(opening)
            else None,
        }
    )
    return {
        **event,
        "entry": prices[0],
        "exit": prices[1],
        "yahoo_capture": provider,
        "yahoo_later_share_adjustments": [a for a in actions if a["date"] > event["entry_day"]],
        "crsp_permno": permno,
        "exact_dated_crsp_pair_candidates": [candidate["permno"] for candidate in new],
        "crsp_dated_candidates": [{**c, "dated_identity_matches": c in linked} for c in candidates],
        "both_linked_closes": all(close is not None for close in closes),
        "baseline_closes_match": _pair_agrees(prices, "baseline_relative_difference"),
        "basis_adjusted_closes_match": _pair_agrees(prices, "basis_adjusted_relative_difference"),
    }


def _disposition(row: dict[str, Any]) -> str | None:
    """Return the first blocking fact for a registration-priced entry."""
    if not _positive(row["entry"]["yahoo_open"]):
        return "yahoo_exact_open_missing"
    if not _positive(row["exit"]["yahoo_close"]):
        return "yahoo_exact_exit_close_missing"
    if not row["both_linked_closes"]:
        if len(row["exact_dated_crsp_pair_candidates"]) > 1:
            return "ambiguous_dated_crsp_candidates"
        for candidate in row["crsp_dated_candidates"]:
            if candidate["dated_identity_matches"]:
                if any((bar["prc"] or 0) < 0 for bar in candidate["exact"] or []):
                    return "identified_crsp_endpoint_is_midpoint"
                return "identified_crsp_exact_traded_close_missing"
        if any(candidate["exact"] for candidate in row["crsp_dated_candidates"]):
            return "crsp_quote_has_no_matching_dated_issuer_and_share_class"
        return "no_crsp_exact_traded_close_on_candidate_identifiers"
    if not row["basis_adjusted_closes_match"]:
        return "linked_closes_outside_one_percent_after_share_adjustment"
    if row["entry"]["yahoo_chart_timestamp"] != row["entry_open_utc"]:
        return "yahoo_daily_bar_timestamp_does_not_match_registered_open"
    if any(
        not action["crsp_share_change_corroborated"]
        and not (action.get("independent_price_adjustment") or {}).get("corroborated", False)
        for action in row["yahoo_later_share_adjustments"]
    ):
        return UNCONFIRMED_SHARE_RESTATEMENT
    return None


def verify_stock_prices(
    archive_root: Path,
    *,
    eval_start: str = EVAL_START,
    eval_end: str = EVAL_END,
    study: Path = STUDY,
    price_adjustments: Path | None = None,
    supplemental_capture: Path | None = None,
) -> dict[str, Any]:
    """Reproduce the exact capture, audit alternate CRSP identities and measure the ceiling."""
    if (eval_start, eval_end) != (EVAL_START, EVAL_END):
        raise ValueError("Stock price verification requires the registered evaluation window")
    code_binding = binding(ROOT)
    checked_utc = datetime.now(timezone.utc).isoformat()
    saved, events, evidence = _capture_inputs(study)
    manifest = evidence.pop("manifest_data")
    supplement = {}
    if supplemental_capture is not None:
        supplement, evidence["supplemental_capture"] = _supplemental_records(
            supplemental_capture, study, manifest
        )
        evidence["supplemental_selection_code"] = _source_record(
            STUDY / "code/capture_yahoo_stock_inputs.py"
        )
    adjustments = {}
    if price_adjustments is not None:
        adjustments = _adjustment_records(price_adjustments)
        evidence["independent_price_adjustments"] = _source_record(price_adjustments)
    incomplete = [
        event
        for event, old in zip(events, saved["events"], strict=True)
        if old["crsp_entry_close"] is None or old["crsp_exit_close"] is None
    ]
    crsp, candidates = crsp_candidates(incomplete)
    by_index: dict[int, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_index.setdefault(candidate["idx"], []).append(candidate)
    retained = {}
    rows = []
    for event, old in zip(events, saved["events"], strict=True):
        symbol = event["symbol"]
        record = manifest["records"].get(symbol, {"status": "unattempted_after_provider_stop"})
        if symbol not in retained:
            retained[symbol] = _endpoint_prices(record)
        bars, actions = retained[symbol]
        rows.append(
            _assemble_row(event, old, record, bars, actions, by_index.get(event["index"], []))
        )

    original_rows = rows.copy()
    supplemental_prices = {}
    for index, record in supplement.items():
        row = original_rows[index]
        if not row["both_linked_closes"] or _positive(row["entry"]["yahoo_open"]):
            raise ValueError("Supplemental Yahoo row no longer qualifies as a pinned price gap")
        if record["status"] != "captured":
            rows[index] = {**row, "supplemental_yahoo_capture": record}
            continue
        symbol = row["symbol"]
        if symbol not in supplemental_prices:
            supplemental_prices[symbol] = _endpoint_prices(record)
        bars, actions = supplemental_prices[symbol]
        rows[index] = _assemble_row(
            events[index],
            saved["events"][index],
            record,
            bars,
            actions,
            by_index.get(index, []),
            verify_saved_quotes=False,
        )
        rows[index]["supplemental_yahoo_capture"] = record

    requests = {
        (row["crsp_permno"], action["date"], action["prior_date"])
        for row in rows
        if row["basis_adjusted_closes_match"]
        for action in row["yahoo_later_share_adjustments"]
        if action["prior_date"] and action["date"] <= eval_end
    }
    observations = crsp_action_evidence(
        [
            {"permno": permno, "date": day, "prior_date": prior}
            for permno, day, prior in sorted(requests)
        ]
    )
    by_action = {(row["permno"], row["date"]): row for row in observations}
    for row in rows:
        row["yahoo_later_share_adjustments"] = [
            {
                **action,
                "crsp_daily_share_and_return_evidence": independent,
                "crsp_share_change_corroborated": corroborate_ratio(
                    action["ratio"], independent or {}
                ),
            }
            for action in row["yahoo_later_share_adjustments"]
            for independent in [by_action.get((row["crsp_permno"], action["date"]))]
        ]
        if price_adjustments is not None:
            for action in row["yahoo_later_share_adjustments"]:
                action["independent_price_adjustment"] = _independent_adjustment(
                    row, action, adjustments
                )
                action["during_holding_period"] = action["date"] <= row["exit_day"]
        row["exclusion_reason"] = _disposition(row)
        row["execution_price_pair_verified"] = row["exclusion_reason"] is None

    exclusions = [row for row in rows if row["exclusion_reason"] is not None]
    if supplemental_capture is not None or price_adjustments is not None:
        archives, archive_rows = _retained_archive_diagnostics(study, exclusions)
    else:
        archives, archive_rows = archive_inventory(archive_root.resolve(), exclusions)
    for row in exclusions:
        row["independent_archive_leads"] = archive_rows[row["index"]]
    total = Counter(row["exclusion_reason"] or "execution_price_pair_verified" for row in rows)
    checks = {
        "yahoo_open_and_exit_close": sum(
            _positive(r["entry"]["yahoo_open"]) and _positive(r["exit"]["yahoo_close"])
            for r in rows
        ),
        "baseline_crsp_pairs": sum(
            r["entry"]["baseline_crsp_close"] is not None
            and r["exit"]["baseline_crsp_close"] is not None
            for r in rows
        ),
        "baseline_pairs_comparable_with_yahoo": sum(
            r["entry"]["baseline_relative_difference"] is not None
            and r["exit"]["baseline_relative_difference"] is not None
            for r in original_rows
        ),
        "baseline_unadjusted_pairs_within_1_percent": sum(
            r["baseline_closes_match"] for r in original_rows
        ),
        "baseline_share_adjusted_pairs_within_1_percent": sum(
            r["basis_adjusted_closes_match"]
            and r["entry"]["baseline_crsp_close"] is not None
            and r["exit"]["baseline_crsp_close"] is not None
            for r in original_rows
        ),
        "crsp_pairs_with_dated_recoveries": sum(r["both_linked_closes"] for r in rows),
        "recovered_crsp_pairs": sum(
            r["entry"]["crsp_source"] == "release_1_crsp_daily_with_dated_mcgill_and_sec_identity"
            and r["both_linked_closes"]
            for r in rows
        ),
        "share_adjusted_pairs_within_1_percent": sum(
            r["basis_adjusted_closes_match"] for r in rows
        ),
        "execution_price_pairs_verified": total["execution_price_pair_verified"],
    }
    reference = saved["checks"]
    if (
        sum(
            _positive(r["entry"]["yahoo_open"]) and _positive(r["exit"]["yahoo_close"])
            for r in original_rows
        )
        != reference["yahoo_open_and_exit_close"]
    ):
        raise ValueError("Saved coverage does not reproduce: yahoo_open_and_exit_close")
    for computed, pinned in (
        ("baseline_crsp_pairs", "linked_crsp_at_both_endpoints"),
        ("baseline_pairs_comparable_with_yahoo", "both_closes_compared"),
        ("baseline_unadjusted_pairs_within_1_percent", "both_closes_within_one_percent"),
    ):
        if checks[computed] != reference[pinned]:
            raise ValueError(f"Saved coverage does not reproduce: {pinned}")
    uncaptured = [row for row in rows if row["exclusion_reason"] == "yahoo_exact_open_missing"]
    uncaptured_linked = sum(row["both_linked_closes"] for row in uncaptured)
    verified = checks["execution_price_pairs_verified"]
    restatements_confirmed_ceiling = verified + total[UNCONFIRMED_SHARE_RESTATEMENT]
    return {
        "study": "insider-cluster-filed-time",
        "eval_start": eval_start,
        "eval_end": eval_end,
        "membership": "db:4",
        "membership_sha256": MEMBERSHIP_SHA256,
        "combined_release_id": RELEASE_ID,
        "dead_stock_loss": 1.0,
        "possible_entries": POSSIBLE_ENTRIES,
        "minimum_verified": MINIMUM_VERIFIED,
        "close_relative_tolerance": CLOSE_RELATIVE_TOLERANCE,
        "checks": checks,
        "coverage_scenarios": {
            "original_targeted_unlinked_yahoo_pairs": sum(
                _positive(old["yahoo_open"])
                and _positive(old["yahoo_exit_close"])
                and (old["crsp_entry_close"] is None or old["crsp_exit_close"] is None)
                for old in saved["events"]
            ),
            "missing_registered_yahoo_pairs": len(uncaptured),
            "missing_registered_yahoo_with_linked_crsp_pair": uncaptured_linked,
            "missing_registered_yahoo_pairs_recovered_from_held_registered_inputs": sum(
                rows[index]["execution_price_pair_verified"] for index in supplement
            ),
            "verified_shortfall": max(0, MINIMUM_VERIFIED - verified),
            "ceiling_if_only_yahoo_missing_pairs_with_linked_crsp_are_restored": verified
            + uncaptured_linked,
            "ceiling_if_only_share_restatements_are_confirmed": restatements_confirmed_ceiling,
            "ceiling_if_both_gaps_are_fully_resolved": restatements_confirmed_ceiling
            + uncaptured_linked,
        },
        "execution_dispositions": dict(total),
        "scoring_runs": 0,
        "status": "price_gate_passed_actions_still_required"
        if checks["execution_price_pairs_verified"] >= MINIMUM_VERIFIED
        else "price_gate_failed",
        "provenance": {
            **code_binding,
            "checked_utc": checked_utc,
            **evidence,
            "crsp_identity": crsp,
            "crsp_share_observations_sha256": canonical_hash(observations),
            "verification_code": [
                _source_record(STUDY / "code" / name)
                for name in ("insider_amended_inputs.py", "insider_stock_sources.py")
            ],
        },
        "independent_archive_inventory": archives,
        "events": rows,
    }


@dataclass(frozen=True)
class VerifiedStockInputs:
    """Stock quotes, approved cash payments and their preflight checks."""

    opens: pd.DataFrame
    closes: pd.DataFrame
    rows: list[dict[str, Any]]
    distributions: list[dict[str, Any]]
    evidence: dict[str, Any]
    spin_offs: tuple[SpinOff, ...] = ()


def _price_rows(
    document: dict[str, Any],
    events: list[dict[str, Any]],
    sessions: pd.DatetimeIndex,
    ended: dict[str, date],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join the registered population and determine which exact opens can be used."""
    by_key = {
        (event["issuer_cik"], event["purchases"][-1]["accession"], event["entry_day"]): event
        for event in events
    }
    rows = document["events"]
    if len(rows) != len(by_key) or len(by_key) != len(events) or len(rows) != POSSIBLE_ENTRIES:
        raise ValueError("Price evidence must contain the entire registered entry population")
    verified, exclusions = [], []
    for index, row in enumerate(rows):
        event = by_key.pop((row["issuer_cik"], row["filing_accession"], row["entry_day"]), None)
        if event is None or row["index"] != index:
            raise ValueError(f"Duplicate or unmatched filing identity at price row {index}")
        entry = _day(row["entry_day"])
        planned = sessions[sessions.get_loc(entry) + HOLD_SESSIONS - 1].date()
        last = ended.get(event["symbol"])
        exit_day = min(planned, last) if last and entry.date() <= last else planned
        identity = entry_identity(event, row)
        if (
            any(row[field] != value for field, value in identity.items())
            or row["scheduled_exit_day"] != planned.isoformat()
            or row["ended_day_no_successor"] != (last.isoformat() if last else None)
            or row["exit_day"] != exit_day.isoformat()
        ):
            raise ValueError(f"Registered holding identity or exact session differs at row {index}")
        reason = _disposition(row)
        if (
            reason != row["exclusion_reason"]
            or (reason is None) != row["execution_price_pair_verified"]
        ):
            raise ValueError(f"Price coverage does not reproduce for entry {index}")
        open_price = row["entry"]
        # An independently verified open still requires its actual exit, even below the gate.
        open_verified = (
            _positive(open_price["candidate_as_traded_open"])
            and open_price["yahoo_chart_timestamp"] == row["entry_open_utc"]
            and open_price["basis_adjusted_relative_difference"] is not None
            and open_price["basis_adjusted_relative_difference"] <= CLOSE_RELATIVE_TOLERANCE
            and not any(
                not action["crsp_share_change_corroborated"]
                and not (action.get("independent_price_adjustment") or {}).get("corroborated")
                for action in row["yahoo_later_share_adjustments"]
            )
        )
        if reason is None:
            if not open_verified or type(row["crsp_permno"]) is not int or row["crsp_permno"] <= 0:
                raise ValueError(f"Entry {index} lacks a dated security identity or exact open")
            if last and last < entry.date():
                raise ValueError(f"Entry {index} occurs after the last tradable bar on {last}")
            verified.append(row)
        else:
            exclusions.append(
                {
                    "entry_index": index,
                    "symbol": row["symbol"],
                    "issuer_cik": row["issuer_cik"],
                    "entry_day": row["entry_day"],
                    "exit_day": row["exit_day"],
                    "reason": reason,
                    "disposition": "unresolved_exit" if open_verified else "cancelled_open",
                }
            )
    if len(verified) != document["checks"]["execution_price_pairs_verified"]:
        raise ValueError("Price coverage total differs from the entry-level count")
    return verified, exclusions


def _day(value: str) -> pd.Timestamp:
    """Require a date without an intraday time or timezone."""
    day = date.fromisoformat(value)
    if value != day.isoformat():
        raise ValueError(f"Expected YYYY-MM-DD date, received {value!r}")
    return pd.Timestamp(day, tz="UTC")


def _security(item: dict[str, Any]) -> tuple[int, int, str]:
    """Use both issuer and permanent security ID to distinguish reused tickers."""
    issuer, permno, symbol = item["issuer_cik"], item["crsp_permno"], item["symbol"]
    if any(type(value) is not int or value <= 0 for value in (issuer, permno)) or not symbol:
        raise ValueError("Accounting evidence requires issuer, permanent security ID and ticker")
    return issuer, permno, symbol


def _spin_off_source(source: dict[str, Any]) -> None:
    """Verify the saved bytes and require a citation for each spin-off input."""
    url = urlsplit(source["url"])
    if url.scheme != "https" or not url.hostname or not source["locator"].strip():
        raise ValueError("Spin-off evidence requires a source citation")
    path = ROOT / source["path"]
    _pinned_file(path, {"sha256": source["sha256"]})


def _read_spin_offs(path: Path) -> list[tuple[SpinOff, dict[str, Any]]]:
    """Read taxable spin-offs and check the declared terms and source fingerprints."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Spin-off bundle must contain sourced records")
    result, seen = [], set()
    for record in records:
        parent = _security(record)
        child = _security(
            {
                "issuer_cik": record["child_issuer_cik"],
                "crsp_permno": record["child_permno"],
                "symbol": record["child"],
            }
        )
        ex_day, pay_day = _day(record["ex_day"]), _day(record["cash_pay_day"])
        key = parent, ex_day
        terms = (record["ratio"], record["value_per_child"], record["cash_per_child"])
        if (
            key in seen
            or parent[2] == child[2]
            or pay_day < ex_day
            or any(type(value) not in (int, float) or not _positive(value) for value in terms)
            or not record["resolved_blocker"].strip()
            or record["evidence_level"]
            not in {"agent_notice", "broker_statement", "modeled_assumption"}
            or not record["sources"]
        ):
            raise ValueError(f"Invalid or duplicate sourced spin-off: {key}")
        if record["evidence_level"] == "modeled_assumption":
            url = urlsplit(record["cash_assumption_url"])
            if url.scheme != "https" or not url.hostname:
                raise ValueError("Modeled fractional cash requires a source citation")
        for source in [*record["sources"], record["child_marks"]]:
            _spin_off_source(source)
        _validated_child_marks(record)
        for payment in record["child_distributions"]:
            _spin_off_source(payment["source"])
            if (
                not ex_day < _day(payment["ex_day"]) <= _day(payment["pay_day"])
                or type(payment["per_share"]) not in (int, float)
                or not _positive(payment["per_share"])
            ):
                raise ValueError(f"Invalid child cash distribution: {payment['ex_day']}")
        result.append((SpinOff(parent[2], child[2], ex_day, *terms, pay_day), record))
        seen.add(key)
    return result


def load_spin_offs(path: Path) -> tuple[SpinOff, ...]:
    """Load modeled spin-off actions only after validating their source fingerprints."""
    return tuple(action for action, _ in _read_spin_offs(path))


def _validated_child_marks(record: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate child security identity, reference close, and Yahoo/CRSP close agreement."""
    path = ROOT / record["child_marks"]["path"]
    document = json.loads(path.read_text(encoding="utf-8"))
    if document["symbol"] != record["child"] or document["permno"] != record["child_permno"]:
        raise ValueError("Retained spin-off child marks have a different security identity")
    marks = document["marks"]
    if not isinstance(marks, list) or not marks:
        raise ValueError("Retained spin-off child marks are empty")
    dates: list[str] = []
    for mark in marks:
        day = mark["date"]
        _day(day)
        if dates and day <= dates[-1]:
            raise ValueError("Retained spin-off child marks must be strictly ordered by date")
        dates.append(day)
        for field in ("yahoo_open", "yahoo_close", "crsp_close"):
            value = mark[field]
            if type(value) not in (int, float) or not _positive(value):
                raise ValueError(f"Spin-off child mark missing positive {field} on {day}")
        diff = _compare_close(mark["yahoo_close"], mark["crsp_close"])
        if diff is None or diff > CLOSE_RELATIVE_TOLERANCE:
            raise ValueError(f"Spin-off child Yahoo and CRSP closes disagree on {day}")
    prior = [mark for mark in marks if mark["date"] < record["ex_day"]]
    if not prior or not isclose(
        prior[-1]["crsp_close"], record["value_per_child"], rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("Spin-off child reference close does not match value_per_child")
    return document, marks


def _spin_off_child_marks(
    record: dict[str, Any], holding_sessions: pd.DatetimeIndex
) -> dict[str, tuple[float, float]]:
    """Require exact child session marks and reconcile the issuer's cash events."""
    document, all_marks = _validated_child_marks(record)
    ex_day = _day(record["ex_day"])
    prior_sessions = holding_sessions[holding_sessions < ex_day]
    child_sessions = holding_sessions[holding_sessions >= ex_day]
    if prior_sessions.empty or child_sessions.empty or child_sessions[0] != ex_day:
        raise ValueError("Spin-off ex-day must follow an active holding session")
    eve_day = prior_sessions[-1].strftime("%Y-%m-%d")
    eve = [mark for mark in all_marks if mark["date"] == eve_day]
    if len(eve) != 1 or not isclose(
        eve[0]["crsp_close"], record["value_per_child"], rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(f"Spin-off child reference mark missing or mismatched for {eve_day}")
    days = child_sessions.strftime("%Y-%m-%d").tolist()
    marks = [mark for mark in all_marks if record["ex_day"] <= mark["date"]]
    if [mark["date"] for mark in marks] != days:
        raise ValueError("Spin-off child marks must cover each session through the parent exit")
    declared = record["child_distributions"]
    payouts = {item["ex_day"]: item["per_share"] for item in declared}
    actions = document["yahoo_actions"]
    if (
        len(payouts) != len(declared)
        or set(payouts).difference(days)
        or set(actions).difference({"dividends"})
        or payouts != {day: item["amount"] for day, item in actions.get("dividends", {}).items()}
    ):
        raise ValueError("Spin-off child cash distributions differ from the retained tape")
    return {mark["date"]: (mark["yahoo_open"], mark["yahoo_close"]) for mark in marks}


def _matched_spin_off(
    row: dict[str, Any],
    coverage: dict[str, Any] | None,
    actions: list[dict[str, Any]],
    spin_offs: list[tuple[SpinOff, dict[str, Any]]],
) -> tuple[SpinOff, dict[str, Any]] | None:
    """Join the sourced action to the corroborated price change and its accounting blocker."""
    if coverage is None:
        return None
    for spin_off, record in spin_offs:
        if (
            _security(record) != _security(row)
            or record["resolved_blocker"] not in coverage["blockers"]
        ):
            continue
        ex_day = record["ex_day"]
        if not any(
            item["ex_day"] == ex_day
            and item["kind"] == "unsupported"
            and item["description"] == record["resolved_blocker"]
            for item in actions
        ):
            continue
        for adjustment in row["yahoo_later_share_adjustments"]:
            proof = adjustment.get("independent_price_adjustment") or {}
            if (
                adjustment["date"] == ex_day
                and proof.get("event_type") == "spin_off"
                and proof.get("child_shares_per_parent") == spin_off.ratio
                and proof.get("child_price") == spin_off.value_per_child
                and _spin_off_factor_matches(proof)
                and (
                    _independent_adjustment(
                        row, adjustment, {(row["issuer_cik"], row["crsp_permno"], ex_day): proof}
                    )
                    or {}
                ).get("corroborated")
            ):
                return spin_off, record
    return None


def _accounting_bundle(
    evidence: dict[str, Any], rows: list[dict[str, Any]], price_sha: str
) -> tuple[
    dict[int, dict[str, Any]],
    dict[tuple[int, int, str], list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    """Validate independent source files and dated security and holding joins."""
    if evidence["price_recovery_sha256"] != price_sha:
        raise ValueError("Accounting bundle fingerprint differs from the pinned price evidence")
    sources = {}
    for source in evidence["sources"]:
        source_id, url = source["id"], source["url"]
        host = urlsplit(url).hostname or ""
        if (
            not source_id
            or source_id in sources
            or not url.strip()
            or host == "yahoo.com"
            or host.endswith(".yahoo.com")
        ):
            raise ValueError(f"Invalid or non-independent accounting source {source_id!r}")
        measured = _pinned_file(ROOT / source["path"], {"sha256": source["sha256"]})
        sources[source_id] = {**measured, "id": source_id, "url": url}
    by_index = {row["index"]: row for row in rows}
    holdings = {}
    for record in evidence["holdings"]:
        index = record["entry_index"]
        row = by_index.get(index)
        if (
            type(index) is not int
            or row is None
            or index in holdings
            or _security(record) != _security(row)
            or any(record[field] != row[field] for field in ("entry_day", "exit_day"))
            or record["coverage"] not in {"complete", "unresolved"}
            or not set(record["source_ids"]).issubset(sources)
            or (
                record["coverage"] == "complete"
                and (not record["source_ids"] or record["blockers"])
            )
            or (record["coverage"] == "unresolved" and not record["blockers"])
            or not isinstance(record["blockers"], list)
            or any(
                not isinstance(reason, str) or not reason.strip() for reason in record["blockers"]
            )
        ):
            raise ValueError(f"Invalid or unmatched accounting coverage for entry {index}")
        holdings[index] = record
    actions: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    seen = set()
    for item in evidence["actions"]:
        security = _security(item)
        ex_day, kind = item["ex_day"], item["kind"]
        key = security, ex_day, kind
        _day(ex_day)
        if (
            key in seen
            or item["source_id"] not in sources
            or not item["locator"].strip()
            or kind not in {"cash", "split", "unsupported"}
            or not any(
                _security(row) == security and row["entry_day"] < ex_day <= row["exit_day"]
                for row in rows
            )
        ):
            raise ValueError(f"Duplicate, unverified or unmatched in-holding action: {key}")
        if kind == "cash" and (
            type(item.get("per_share")) not in (int, float)
            or not _positive(item["per_share"])
            or not item.get("pay_day")
            or _day(item["pay_day"]) < _day(ex_day)
        ):
            raise ValueError(f"Invalid amount or payment date for cash distribution: {key}")
        if kind == "split" and not _positive(item["ratio"]):
            raise ValueError(f"Invalid share split ratio for {key}")
        if kind == "unsupported" and not item["description"].strip():
            raise ValueError(f"Unsupported action needs a description: {key}")
        seen.add(key)
        actions.setdefault(security, []).append(item)
    return holdings, actions, list(sources.values())


def _provider_cash_basis(amount: float, verified: float, factor: float) -> str | None:
    """Reconcile the independent nominal amount against observed provider precision."""
    shown = Decimal(str(amount))
    for basis, divisor in (("as_traded", 1.0), ("share_restated", factor)):
        expected = verified / divisor
        if isclose(amount, expected, rel_tol=1e-4, abs_tol=1e-5):
            return basis
        if shown.as_tuple().exponent == -3 and shown == Decimal(str(expected)).quantize(
            Decimal(PROVIDER_MILL), rounding=ROUND_HALF_UP
        ):
            return f"{basis}_rounded"
    return None


def _verify_holding(
    row: dict[str, Any],
    sessions: pd.DatetimeIndex,
    bars: dict[str, Any],
    adjustments: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    resolved_spin_off_day: str | None = None,
) -> tuple[dict[str, tuple[float, float]], list[str], list[dict[str, Any]]]:
    """Reconcile marks and every provider cash and share observation during a holding."""
    first, last = row["entry_day"], row["exit_day"]
    reported = [action for action in adjustments if action["date"] > first]
    pinned = row["yahoo_later_share_adjustments"]
    if [(a["date"], a["ratio"]) for a in reported] != [(a["date"], a["ratio"]) for a in pinned]:
        raise ValueError("Retained Yahoo share adjustments differ from the pinned price record")
    for side, day in (("entry", first), ("exit", last)):
        quote, saved = bars.get(day, {}), row[side]
        factor = share_factor(reported, day)
        if (
            quote.get("chart_timestamp") != saved["yahoo_chart_timestamp"]
            or quote.get("close") != saved["yahoo_close"]
            or factor != saved["share_adjustment_factor"]
            or not isclose(
                quote["close"] * factor,
                saved["yahoo_close_in_candidate_traded_units"],
                rel_tol=1e-12,
            )
            or abs(quote["close"] * factor / saved["crsp_close"] - 1) > CLOSE_RELATIVE_TOLERANCE
            or (
                side == "entry"
                and (
                    quote["open"] != saved["yahoo_open"]
                    or quote["open"] * factor != saved["candidate_as_traded_open"]
                )
            )
        ):
            raise ValueError(f"Retained exact {side} quote does not reproduce for {day}")
    issues, marks, cash_observations = [], {}, []
    cash = {action["ex_day"]: action for action in actions if action["kind"] == "cash"}
    for action in pinned:
        if action["date"] <= last and action["date"] != resolved_spin_off_day:
            kind = (action.get("independent_price_adjustment") or {}).get("event_type")
            detail = kind or "unclassified provider share adjustment"
            issues.append(f"{action['date']}: {detail} (provider price factor {action['ratio']})")
    for action in actions:
        if action["kind"] != "cash" and not (
            action["kind"] == "unsupported" and action["ex_day"] == resolved_spin_off_day
        ):
            detail = action.get("description") or f"share split {action.get('ratio')}"
            issues.append(f"{action['ex_day']}: unsupported holding action: {detail}")
    session_days = sessions.strftime("%Y-%m-%d")
    for day in sorted(set(bars).difference(session_days)):
        bar = bars[day]
        if first < day <= last and (
            bar["cash_dividend"] or bar["chart_cash_dividend"] or bar.get("other_actions")
        ):
            issues.append(f"{day}: provider action outside the verified trading calendar")
    prior = None
    for day in session_days:
        bar = bars.get(day, {})
        if not all(_positive(bar.get(field)) for field in ("open", "close", "adjusted_close")):
            issues.append(f"{day}: missing exact daily valuation quote")
            prior = None
            continue
        factor = share_factor(reported, day)
        marks[day] = bar["open"] * factor, bar["close"] * factor
        if day != first:
            amount = bar["cash_dividend"]
            if not isclose(amount, bar["chart_cash_dividend"], rel_tol=1e-9, abs_tol=1e-9):
                issues.append(f"{day}: chart and CSV cash distribution amounts differ")
            if bar.get("other_actions"):
                issues.append(f"{day}: unsupported chart action types: {bar['other_actions']}")
            if prior is not None:
                observed = (prior["adjusted_close"] / prior["close"]) / (
                    bar["adjusted_close"] / bar["close"]
                )
                expected = 1 - amount / prior["close"]
                if not isclose(observed, expected, rel_tol=0, abs_tol=CASH_RATIO_TOLERANCE):
                    issues.append(
                        f"{day}: cash price adjustment mismatch ({observed} vs {expected})"
                    )
            if amount > 0:
                payment = cash.pop(day, None)
                as_traded = amount * factor
                basis = None
                if payment is None:
                    issues.append(f"{day}: independent cash amount and payable date unverified")
                else:
                    basis = _provider_cash_basis(amount, payment["per_share"], factor)
                    if basis is None:
                        issues.append(
                            f"{day}: independent cash {payment['per_share']} disagrees with "
                            f"provider observations {amount:.6f} and {as_traded:.6f} per share"
                        )
                cash_observations.append(
                    {
                        "ex_day": day,
                        "provider_cash_per_share": amount,
                        "price_share_factor": factor,
                        "provider_cash_basis": basis,
                    }
                )
        prior = bar
    issues.extend(f"{day}: independent cash action missing from provider" for day in cash)
    return marks, issues, cash_observations


def verified_stock_inputs(
    study: Path,
    events: list[dict[str, Any]],
    sessions: pd.DatetimeIndex,
    ended: dict[str, date],
    bundle: Path | None,
    spin_off_bundle: Path | None = None,
) -> VerifiedStockInputs:
    """Check the registered quotes and cash action evidence without running any score."""
    price_path = study / "_stock_price_gap_recovery.json"
    price_proof = _pinned_file(price_path, {"sha256": PRICE_RECOVERY_SHA256})
    prices = json.loads(price_path.read_text(encoding="utf-8"))
    expected = {
        "eval_start": EVAL_START,
        "eval_end": EVAL_END,
        "membership": "db:4",
        "membership_sha256": MEMBERSHIP_SHA256,
        "combined_release_id": RELEASE_ID,
        "dead_stock_loss": 1.0,
        "possible_entries": POSSIBLE_ENTRIES,
        "minimum_verified": MINIMUM_VERIFIED,
        "close_relative_tolerance": CLOSE_RELATIVE_TOLERANCE,
        "status": "price_gate_passed_actions_still_required",
        "scoring_runs": 0,
    }
    if any(prices.get(key) != value for key, value in expected.items()):
        raise ValueError("Pinned price evidence differs from the registered protocol")
    _pinned_file(study / "_event_coverage.json", prices["provenance"]["coverage"])

    rows, exclusions = _price_rows(prices, events, sessions, ended)
    holdings, actions, sources = {}, {}, []
    bundle_proof = None
    bundle_error = None
    try:
        if bundle is None:
            raise ValueError("Independent stock action and cash evidence bundle is missing")
        bundle_proof = _source_record(bundle)
        document = json.loads(bundle.read_text(encoding="utf-8"))
        holdings, actions, sources = _accounting_bundle(document, rows, price_proof["sha256"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        bundle_error = str(exc)

    spin_offs, accepted_spin_offs, accepted_records, child_cash = [], [], [], []
    spin_off_proof = spin_off_error = None
    if spin_off_bundle is not None:
        try:
            spin_off_proof = _source_record(spin_off_bundle)
            spin_offs = _read_spin_offs(spin_off_bundle)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            spin_off_error = str(exc)

    captures = {}
    all_marks = {}
    securities = {}
    checks = []
    for row in rows:
        index, symbol = row["index"], row["symbol"]
        security = _security(row)
        coverage = holdings.get(index)
        issues = []
        if coverage is None:
            issues.append("No independent coverage for this holding")
        elif coverage["coverage"] == "unresolved":
            issues.extend(coverage["blockers"])
        if securities.setdefault(symbol, security) != security:
            issues.append(
                "The score book cannot distinguish reused tickers for different securities"
            )
        capture = row["yahoo_capture"]
        key = capture["file"]["path"], capture["raw_response"]["path"]
        start, finish = row["entry_day"], row["exit_day"]
        holding_actions = [
            action for action in actions.get(security, []) if start < action["ex_day"] <= finish
        ]
        cash_observations = []
        holding_sessions = sessions[(sessions >= _day(start)) & (sessions <= _day(finish))]
        resolved_day = None
        try:
            matched = _matched_spin_off(row, coverage, holding_actions, spin_offs)
            if matched is not None:
                spin_off, record = matched
                child = spin_off.child
                child_security = record["child_issuer_cik"], record["child_permno"], child
                child_marks = _spin_off_child_marks(record, holding_sessions)
                if securities.setdefault(child, child_security) != child_security:
                    raise ValueError(f"Conflicting security identity for spin-off child {child}")
                ticker_marks = all_marks.setdefault(child, {})
                if any(
                    day in ticker_marks and ticker_marks[day] != mark
                    for day, mark in child_marks.items()
                ):
                    raise ValueError(f"Conflicting marks for spin-off child {child}")
                ticker_marks.update(child_marks)
                for payment in record["child_distributions"]:
                    child_cash.append({**payment, "kind": "cash", "symbol": child})
                resolved_day = record["ex_day"]
                issues.remove(record["resolved_blocker"])
                accepted_spin_offs.append(spin_off)
                accepted_records.append(record)
            if key not in captures:
                for proof in (capture["file"], capture["raw_response"]):
                    _pinned_file(Path(proof["path"]), proof)
                captures[key] = _endpoint_prices(capture, cash=True)
            bars, adjustments = captures[key]
            marks, observations, cash_observations = _verify_holding(
                row,
                holding_sessions,
                bars,
                adjustments,
                holding_actions,
                resolved_day,
            )
            ticker_marks = all_marks.setdefault(symbol, {})
            for day, mark in marks.items():
                if ticker_marks.setdefault(day, mark) != mark:
                    issues.append(f"{day}: retained quotes disagree across overlapping holdings")
            issues.extend(observations)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            issues.append(f"Retained stock quotes could not be verified: {exc}")
        checks.append(
            {
                "entry_index": index,
                "issuer_cik": row["issuer_cik"],
                "crsp_permno": row["crsp_permno"],
                "symbol": symbol,
                "entry_day": start,
                "exit_day": finish,
                "provider_cash_observations": cash_observations,
                "documented_actions": holding_actions,
                "failed_checks": issues,
            }
        )
    opens, closes = {}, {}
    for symbol, marks in all_marks.items():
        indexed = pd.to_datetime(list(marks), utc=True)
        opens[symbol] = pd.Series([mark[0] for mark in marks.values()], index=indexed)
        closes[symbol] = pd.Series([mark[1] for mark in marks.values()], index=indexed)
    unresolved = sum(row["disposition"] == "unresolved_exit" for row in exclusions)
    passed = sum(not row["failed_checks"] for row in checks)
    spin_off_evidence = {}
    if spin_off_bundle is not None:
        if not spin_off_error and len(accepted_spin_offs) != len(spin_offs):
            spin_off_error = "Spin-off records did not match the corroborated holding actions"
        spin_off_evidence = {
            "spin_off_bundle": spin_off_proof,
            "spin_off_bundle_error": spin_off_error,
            "spin_offs": accepted_records,
        }
    return VerifiedStockInputs(
        pd.DataFrame(opens).reindex(sessions),
        pd.DataFrame(closes).reindex(sessions),
        rows,
        [action for group in actions.values() for action in group if action["kind"] == "cash"]
        + child_cash,
        {
            "price_evidence": price_proof,
            "action_bundle": bundle_proof,
            "action_bundle_error": bundle_error,
            "independent_sources": sources,
            "possible_entries": len(events),
            "verified_execution_price_pairs": len(rows),
            "minimum_verified_execution_price_pairs": MINIMUM_VERIFIED,
            "unresolved_exits": unresolved,
            "cancelled_opens": len(exclusions) - unresolved,
            "exclusions": exclusions,
            "verified_holding_action_coverage": passed,
            "unverified_holding_action_coverage": len(rows) - passed,
            "holding_checks": checks,
            "passed": len(rows) >= MINIMUM_VERIFIED
            and not unresolved
            and not bundle_error
            and not spin_off_error
            and passed == len(rows),
            **spin_off_evidence,
        },
        tuple(accepted_spin_offs),
    )


def _publish_verification(output: Path, result: dict[str, Any]) -> None:
    """Publish a complete result atomically, preserving any existing destination."""
    with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8") as temporary:
        json.dump(result, temporary, allow_nan=False, indent=2)
        temporary.write("\n")
        temporary.flush()
        # A same-directory hard link is atomic and fails if the output already exists.
        output.hardlink_to(temporary.name)


def build_parser() -> argparse.ArgumentParser:
    """Describe the pinned, read-only stock price feasibility command."""
    parser = argparse.ArgumentParser(
        description="Verify retained Yahoo and CRSP stock execution prices without scoring."
    )
    parser.add_argument(
        "--eval-start",
        required=True,
        choices=[EVAL_START],
        help="First session of the registered evaluation window.",
    )
    parser.add_argument(
        "--eval-end",
        required=True,
        choices=[EVAL_END],
        help="Last session of the registered evaluation window and the CRSP cutoff.",
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="Read-only root of the held Quandl WIKI, Finzdata, Stooq and Yahoo archives.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path for a new JSON result. An existing file is preserved.",
    )
    parser.add_argument(
        "--price-adjustments", type=Path, help="archived independent price-adjustment records"
    )
    parser.add_argument(
        "--supplemental-capture", type=Path, help="manifest from the targeted Yahoo capture"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the read-only price feasibility check and save a standalone evidence record."""
    parser = build_parser()
    args = parser.parse_args(argv)
    result = verify_stock_prices(
        args.archive_root,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        price_adjustments=args.price_adjustments,
        supplemental_capture=args.supplemental_capture,
    )
    _publish_verification(args.out, result)
    print(json.dumps(result["checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
