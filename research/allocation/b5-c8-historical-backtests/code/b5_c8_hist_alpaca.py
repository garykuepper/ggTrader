"""Capture, reconcile, and replay 2016-2026 raw Alpaca SIP bars for C8 and B5."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from ggTrader.lab.etf_capture import _verified_blob, _verify_ledger
from ggTrader.lab.etf_provider_contract import (
    parse_proshares_sso_distributions_json,
    parse_proshares_sso_splits_csv,
    parse_ssga_distributions_xlsx,
)
from ggTrader.lab.massive_c8_client import (
    fetch_proshares_distributions,
    fetch_proshares_splits,
    fetch_ssga_workbook,
)
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_c8_hist_fast_replay as fast_replay  # noqa: E402
import b5_c8_hist_ledger as hist  # noqa: E402

ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ALPACA_SYMBOLS: tuple[str, ...] = ("SPY", "SSO", "BIL")
ALPACA_SOURCE_TAG = "alpaca_sip_raw"
ALPACA_BLOCK_STATUSES = frozenset({401, 403, 429})
ALPACA_PAGE_LIMIT = 10000
MAX_PAGES_PER_FETCH = 200
DEFAULT_TIMEOUT_SECONDS = 30.0
OVERLAP_CLOSE_TOLERANCE = 0.02
CALIBRATION_PREFIX_COUNT = 273

DEFAULT_START = "2016-01-04"
DEFAULT_END = "2026-12-15"
DEFAULT_WORK_DIR = Path("data/b5_c8_historical/alpaca-2016-2026")
DEFAULT_SSGA_WORKBOOK = Path(
    "data/b5_option_a/pilot-2024-12-10-2026-12-09/issuer/ssga-8a040bab43d2.xlsx"
)
DEFAULT_MASSIVE_B5_LEDGER = Path("data/b5_option_a/pilot-2024-12-10-2026-12-09")
DEFAULT_MASSIVE_C8_LEDGER = Path("data/c8_option_a/pilot-2024-12-09-2026-12-08")
DEFAULT_OUT = study_dir(__file__) / "_alpaca_10y_results.json"

BIL_REVERSE_SPLIT_DATE = date(2017, 11, 30)
POST_BIL_SPLIT_START = date(2017, 12, 1)


def bil_reverse_split() -> hist.HistoricalSplit:
    """Return the documented 2017-11-30 State Street BIL 1-for-2 reverse split record."""
    return hist.HistoricalSplit(
        effective_date=BIL_REVERSE_SPLIT_DATE,
        split_from=2.0,
        split_to=1.0,
        issuer="state_street",
    )


C8_PILOT_SCRIPT = ROOT / "research/allocation/sso-allocation-review/code/option_a_pilot.py"
B5_RUN_SCRIPT = ROOT / "research/allocation/b5-volatility-overlay/code/run.py"

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class AlpacaLedgerBundle:
    """Paths, pins, and settled date bounds for the derived Alpaca C8 and B5 ledgers."""

    work_dir: Path
    first_session: date
    last_captured_session: date
    spy_eligible_fraction: float
    c8_ledger_root: Path
    c8_pin_file: Path
    c8_pin: dict[str, Any]
    c8_signal_session: date
    c8_eval_start: date
    c8_eval_end: date
    b5_full_ledger_root: Path
    b5_full_pin_file: Path
    b5_full_flat_pin_file: Path
    b5_full_prefix_file: Path
    b5_full_pin: dict[str, Any]
    b5_full_eval_start: date
    b5_full_eval_end: date
    b5_post_split_ledger_root: Path | None
    b5_post_split_pin_file: Path | None
    b5_post_split_flat_pin_file: Path | None
    b5_post_split_prefix_file: Path | None
    b5_post_split_pin: dict[str, Any] | None
    b5_post_split_eval_start: date | None
    b5_post_split_eval_end: date | None


def load_alpaca_credentials(env_file: Path | None = None) -> tuple[str, str]:
    """Read Alpaca REST API credentials strictly at live capture runtime without logging them."""
    key = (os.environ.get("APCA_API_KEY_ID") or "").strip()
    secret = (os.environ.get("APCA_API_SECRET_KEY") or "").strip()
    if (not key or not secret) and env_file is not None and env_file.is_file():
        values = dotenv_values(env_file, interpolate=False)
        key = key or (values.get("APCA_API_KEY_ID") or "").strip()
        secret = secret or (values.get("APCA_API_SECRET_KEY") or "").strip()
    if not key or not secret:
        raise RuntimeError(
            "Alpaca live capture requires APCA_API_KEY_ID and APCA_API_SECRET_KEY "
            "in the environment or --env-file"
        )
    return key, secret


def _parse_alpaca_timestamp(raw_stamp: Any) -> date:
    """Convert an Alpaca RFC-3339 UTC timestamp string to its New York session date."""
    if not isinstance(raw_stamp, str) or not raw_stamp.strip():
        raise ValueError(f"invalid Alpaca bar timestamp: {raw_stamp!r}")
    normalized = raw_stamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Alpaca bar timestamp must include timezone: {raw_stamp!r}")
    return parsed.astimezone(hist.MARKET_ZONE).date()


def _parse_positive_price(value: Any, label: str) -> float:
    """Validate that an Alpaca OHLC numeric field is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be finite and positive, got {value!r}")
    return number


def fetch_alpaca_raw_bars(  # noqa: PLR0913
    symbols: Sequence[str],
    start: date,
    end: date,
    *,
    api_key: str,
    api_secret: str,
    session: Any | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, list[hist.HistoricalBar]]:
    """Fetch raw unadjusted SIP daily bars from Alpaca, paginating cleanly and failing closed."""
    ordered_symbols = tuple(dict.fromkeys(sym.strip().upper() for sym in symbols if sym.strip()))
    if not ordered_symbols:
        raise ValueError("symbols must be a non-empty sequence of tickers")
    if start > end:
        raise ValueError(f"start date {start} must not follow end date {end}")
    if not api_key.strip() or not api_secret.strip():
        raise ValueError("Alpaca API credentials must be non-empty")

    headers = {
        "APCA-API-KEY-ID": api_key.strip(),
        "APCA-API-SECRET-KEY": api_secret.strip(),
        "Accept": "application/json",
    }
    base_params: dict[str, Any] = {
        "symbols": ",".join(ordered_symbols),
        "timeframe": "1Day",
        "adjustment": "raw",
        "feed": "sip",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "limit": ALPACA_PAGE_LIMIT,
    }

    owns_session = session is None
    client = requests.Session() if owns_session else session
    bars_by_symbol: dict[str, dict[date, hist.HistoricalBar]] = {sym: {} for sym in ordered_symbols}
    seen_tokens: set[str] = set()
    page_token: str | None = None
    pages = 0

    try:
        while True:
            pages += 1
            if pages > MAX_PAGES_PER_FETCH:
                raise RuntimeError(
                    f"Alpaca bars pagination exceeded safety limit ({MAX_PAGES_PER_FETCH} pages)"
                )
            params = dict(base_params)
            if page_token is not None:
                params["page_token"] = page_token
            try:
                response = client.get(
                    ALPACA_BARS_URL,
                    headers=headers,
                    params=params,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                raise RuntimeError(
                    f"Alpaca market data transport error ({type(exc).__name__})"
                ) from None

            status = int(response.status_code)
            if status in ALPACA_BLOCK_STATUSES:
                # Fail immediately without retry and without echoing credentials or response body.
                raise RuntimeError(f"Alpaca market data request blocked with HTTP {status}")
            if status >= 400:
                raise RuntimeError(f"Alpaca market data request failed with HTTP {status}")

            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError("Alpaca market data returned invalid JSON") from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Alpaca market data response must be a JSON object")

            raw_bars = payload.get("bars")
            if raw_bars is None:
                raw_bars = {}
            if not isinstance(raw_bars, dict):
                raise RuntimeError("Alpaca market data response 'bars' must be an object")

            for sym, rows in raw_bars.items():
                if sym not in bars_by_symbol:
                    continue
                if not isinstance(rows, list):
                    raise RuntimeError(f"Alpaca bars for {sym} must be a list")
                symbol_map = bars_by_symbol[sym]
                for row in rows:
                    if not isinstance(row, dict):
                        raise ValueError(f"Alpaca bar row for {sym} must be an object")
                    session_day = _parse_alpaca_timestamp(row.get("t"))
                    if session_day < start or session_day > end:
                        continue
                    open_px = _parse_positive_price(row.get("o"), f"{sym} open on {session_day}")
                    close_px = _parse_positive_price(row.get("c"), f"{sym} close on {session_day}")
                    bar = hist.HistoricalBar(
                        session_date=session_day,
                        open_price=open_px,
                        close_price=close_px,
                        source_tag=ALPACA_SOURCE_TAG,
                    )
                    existing = symbol_map.get(session_day)
                    if existing is not None and existing != bar:
                        raise ValueError(
                            f"conflicting duplicate Alpaca bar for {sym} on {session_day}"
                        )
                    symbol_map[session_day] = bar

            next_token = payload.get("next_page_token")
            if not next_token:
                break
            if not isinstance(next_token, str):
                raise RuntimeError("Alpaca next_page_token must be a string or null")
            if next_token in seen_tokens:
                raise RuntimeError("Alpaca pagination repeated next_page_token")
            seen_tokens.add(next_token)
            page_token = next_token
    finally:
        if owns_session and hasattr(client, "close"):
            client.close()

    return {
        sym: [bars_by_symbol[sym][day] for day in sorted(bars_by_symbol[sym])]
        for sym in ordered_symbols
    }


def _bars_cache_path(cache_dir: Path, symbols: Sequence[str], start: date, end: date) -> Path:
    """Return the sanitized raw-bar cache file path inside cache_dir."""
    tag = "-".join(sym.upper() for sym in symbols)
    return cache_dir / f"alpaca_sip_raw_{tag}_{start.isoformat()}_{end.isoformat()}.json"


def load_or_fetch_alpaca_bars(  # noqa: PLR0913
    symbols: Sequence[str],
    start: date,
    end: date,
    *,
    cache_dir: Path,
    env_file: Path | None = None,
    refresh_cache: bool = False,
    session: Any | None = None,
) -> tuple[dict[str, list[hist.HistoricalBar]], bool]:
    """Load cached Alpaca SIP raw bars or fetch them live and cache sanitized JSON."""
    safe_cache = hist.validate_safe_historical_path(cache_dir)
    cache_path = _bars_cache_path(safe_cache, symbols, start, end)
    if cache_path.is_file() and not refresh_cache:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        bars = {
            sym: [
                hist.HistoricalBar(
                    session_date=date.fromisoformat(row["session_date"]),
                    open_price=float(row["open_price"]),
                    close_price=float(row["close_price"]),
                    source_tag=str(row["source_tag"]),
                )
                for row in raw["bars"][sym]
            ]
            for sym in symbols
        }
        return bars, True

    api_key, api_secret = load_alpaca_credentials(env_file)
    bars = fetch_alpaca_raw_bars(
        symbols,
        start,
        end,
        api_key=api_key,
        api_secret=api_secret,
        session=session,
    )
    safe_cache.mkdir(parents=True, exist_ok=True)
    # Persist only sanitized price rows and query dates (never credentials or headers).
    serialized = {
        "source": ALPACA_SOURCE_TAG,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "bars": {
            sym: [
                {
                    "session_date": bar.session_date.isoformat(),
                    "open_price": bar.open_price,
                    "close_price": bar.close_price,
                    "source_tag": bar.source_tag,
                }
                for bar in sym_bars
            ]
            for sym, sym_bars in bars.items()
        },
    }
    write_json(cache_path, serialized, strict=True)
    return bars, False


def _ratio_to_split_terms(ratio: float) -> tuple[float, float]:
    """Convert a new-per-old split ratio into clean (split_from, split_to) floats."""
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
    frac = Fraction(ratio).limit_denominator(1000)
    if math.isclose(frac.numerator / frac.denominator, ratio, rel_tol=1e-9, abs_tol=1e-12):
        return float(frac.denominator), float(frac.numerator)
    return 1.0, float(ratio)


def _cached_bytes(
    cache_path: Path | None,
    *,
    refresh_cache: bool,
    fetcher: Callable[[], bytes],
) -> bytes:
    """Return cached raw issuer bytes when present, otherwise fetch and persist."""
    if cache_path is not None:
        safe_path = hist.validate_safe_historical_path(cache_path)
        if safe_path.is_file() and not refresh_cache:
            return safe_path.read_bytes()
        raw = fetcher()
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_bytes(raw)
        return raw
    return fetcher()


def _snap_pay_date_to_nyse(
    pay_date: date,
    nyse_sessions: tuple[date, ...],
    nyse_set: set[date],
    *,
    ex_date: date | None = None,
) -> tuple[date, bool]:
    """Keep NYSE-session pay dates unchanged and advance invalid or year-turn-first pay dates.

    Cross-year RIC distributions paying exactly on the first NYSE session of year+1 violate
    v25 ``close_and_fund`` pre-settlement ordering (``earliest_cash > payment``); advance such
    cross-year payouts by one trading session as a conservative +1 session cash lag.
    """
    adjusted = False
    if pay_date in nyse_set:
        snapped = pay_date
    else:
        idx = bisect_left(nyse_sessions, pay_date)
        if idx >= len(nyse_sessions):
            raise ValueError(f"pay_date {pay_date} exceeds NYSE calendar horizon")
        snapped = nyse_sessions[idx]
        adjusted = True
    if ex_date is not None and snapped.year != ex_date.year:
        first_in_year = next((day for day in nyse_sessions if day.year == snapped.year), None)
        if first_in_year is not None and snapped <= first_in_year:
            idx = bisect_left(nyse_sessions, first_in_year)
            if idx + 1 >= len(nyse_sessions):
                raise ValueError(
                    f"pay_date {pay_date} lacks following NYSE session after year turn"
                )
            snapped = nyse_sessions[idx + 1]
            adjusted = True
    return snapped, adjusted


def load_issuer_actions(  # noqa: PLR0913
    *,
    start: date,
    end: date,
    ssga_workbook_path: Path | None = None,
    ssga_bytes: bytes | None = None,
    proshares_splits_bytes: bytes | None = None,
    proshares_distributions_by_year: Mapping[int, bytes] | None = None,
    cache_dir: Path | None = None,
    refresh_cache: bool = False,
    spy_eligible_fraction: float = 1.0,
) -> tuple[
    dict[str, list[hist.HistoricalDividend]],
    dict[str, list[hist.HistoricalSplit]],
    dict[str, Any],
]:
    """Load raw-nominal 2016-2026 SSGA (SPY/BIL) and ProShares (SSO) splits and dividends."""
    if start > end:
        raise ValueError(f"start date {start} must not follow end date {end}")
    if (
        isinstance(spy_eligible_fraction, bool)
        or not math.isfinite(spy_eligible_fraction)
        or not 0.0 <= spy_eligible_fraction <= 1.0
    ):
        raise ValueError(
            f"spy_eligible_fraction must be in [0.0, 1.0], got {spy_eligible_fraction!r}"
        )

    safe_cache = hist.validate_safe_historical_path(cache_dir) if cache_dir is not None else None

    if ssga_bytes is not None:
        ssga_raw = ssga_bytes
        ssga_source = "injected_bytes"
    elif ssga_workbook_path is not None and ssga_workbook_path.is_file():
        ssga_raw = ssga_workbook_path.read_bytes()
        ssga_source = str(ssga_workbook_path)
    else:
        ssga_cache = safe_cache / "ssga_distributions.xlsx" if safe_cache is not None else None
        ssga_raw = _cached_bytes(
            ssga_cache, refresh_cache=refresh_cache, fetcher=fetch_ssga_workbook
        )
        ssga_source = str(ssga_cache) if ssga_cache is not None else "live_ssga_workbook"

    if proshares_splits_bytes is not None:
        splits_raw = proshares_splits_bytes
    else:
        splits_cache = safe_cache / "proshares_splits.csv" if safe_cache is not None else None
        splits_raw = _cached_bytes(
            splits_cache, refresh_cache=refresh_cache, fetcher=fetch_proshares_splits
        )

    all_sso_splits_parsed = parse_proshares_sso_splits_csv(splits_raw)
    all_sso_splits: list[hist.HistoricalSplit] = []
    seen_sso_split_dates: set[date] = set()
    for row in all_sso_splits_parsed:
        eff_date = date.fromisoformat(row["execution_date"])
        if eff_date in seen_sso_split_dates:
            raise ValueError(f"duplicate ProShares SSO split on {eff_date}")
        seen_sso_split_dates.add(eff_date)
        split_from, split_to = _ratio_to_split_terms(float(row["ratio"]))
        all_sso_splits.append(
            hist.HistoricalSplit(
                effective_date=eff_date,
                split_from=split_from,
                split_to=split_to,
                issuer="proshares",
            )
        )
    all_sso_splits.sort(key=lambda item: item.effective_date)
    in_window_sso_splits = [s for s in all_sso_splits if start <= s.effective_date <= end]
    bil_splits = [bil_reverse_split()] if start <= BIL_REVERSE_SPLIT_DATE <= end else []

    nyse_sessions = hist._nyse_sessions_between(start, end + timedelta(days=90))
    nyse_set = set(nyse_sessions)
    snapped_pay_dates: list[dict[str, str]] = []

    spy_rows = parse_ssga_distributions_xlsx(ssga_raw, symbol="SPY", start=start, end=end)
    bil_rows = parse_ssga_distributions_xlsx(
        ssga_raw, symbol="BIL", start=max(start, date(2010, 1, 1)), end=end
    )

    spy_tax_basis = (
        "modeled_ssga_spy_qdi" if spy_eligible_fraction > 0.0 else "modeled_ssga_spy_unqualified"
    )
    spy_divs: list[hist.HistoricalDividend] = []
    for row in spy_rows:
        ordinary = float(row["dividend"])
        stcg = float(row["stcg"])
        ltcg = float(row["ltcg"])
        total = math.fsum((ordinary, stcg, ltcg))
        if total <= 0.0:
            continue
        ex_day = date.fromisoformat(row["ex_date"])
        raw_pay = date.fromisoformat(row["pay_date"])
        pay_day, snapped = _snap_pay_date_to_nyse(raw_pay, nyse_sessions, nyse_set, ex_date=ex_day)
        if snapped:
            snapped_pay_dates.append(
                {
                    "symbol": "SPY",
                    "ex_date": ex_day.isoformat(),
                    "raw_pay_date": raw_pay.isoformat(),
                    "snapped_pay_date": pay_day.isoformat(),
                }
            )
        spy_divs.append(
            hist.HistoricalDividend(
                ex_date=ex_day,
                pay_date=pay_day,
                cash_amount=total,
                issuer="state_street",
                eligible_fraction=float(spy_eligible_fraction),
                ordinary=ordinary,
                tax_basis=spy_tax_basis,
                record_date=date.fromisoformat(row["record_date"]),
                stcg=stcg,
                ltcg=ltcg,
            )
        )

    bil_divs: list[hist.HistoricalDividend] = []
    for row in bil_rows:
        ordinary = float(row["dividend"])
        stcg = float(row["stcg"])
        ltcg = float(row["ltcg"])
        total = math.fsum((ordinary, stcg, ltcg))
        if total <= 0.0:
            continue
        ex_day = date.fromisoformat(row["ex_date"])
        raw_pay = date.fromisoformat(row["pay_date"])
        pay_day, snapped = _snap_pay_date_to_nyse(raw_pay, nyse_sessions, nyse_set, ex_date=ex_day)
        if snapped:
            snapped_pay_dates.append(
                {
                    "symbol": "BIL",
                    "ex_date": ex_day.isoformat(),
                    "raw_pay_date": raw_pay.isoformat(),
                    "snapped_pay_date": pay_day.isoformat(),
                }
            )
        bil_divs.append(
            hist.HistoricalDividend(
                ex_date=ex_day,
                pay_date=pay_day,
                cash_amount=total,
                issuer="state_street",
                eligible_fraction=0.0,
                ordinary=ordinary,
                tax_basis="modeled_ssga_bil_ordinary",
                record_date=date.fromisoformat(row["record_date"]),
                stcg=stcg,
                ltcg=ltcg,
            )
        )

    # ProShares distributionsummary reports split-adjusted cash amounts divided by all later splits
    # (see ggTrader.lab.massive_c8_client._dividend_mismatches). Multiply back by the product of
    # future splits so pre-split raw holdings receive exact nominal dollars per share.
    sso_seen: dict[date, tuple[date, float, float, float]] = {}
    sso_divs: list[hist.HistoricalDividend] = []
    for year in range(start.year, end.year + 1):
        if proshares_distributions_by_year is not None:
            if year not in proshares_distributions_by_year:
                raise ValueError(f"missing injected ProShares distribution bytes for year {year}")
            year_raw = proshares_distributions_by_year[year]
        else:
            year_cache = (
                safe_cache / f"proshares_sso_distributions_{year}.json"
                if safe_cache is not None
                else None
            )
            year_raw = _cached_bytes(
                year_cache,
                refresh_cache=refresh_cache,
                fetcher=lambda y=year: fetch_proshares_distributions(y),
            )
        for row in parse_proshares_sso_distributions_json(year_raw):
            ex_day = date.fromisoformat(row["ex_date"])
            if ex_day < start or ex_day > end:
                continue
            raw_pay = date.fromisoformat(row["pay_date"])
            factor = math.prod(
                s.split_to / s.split_from for s in all_sso_splits if s.effective_date > ex_day
            )
            ordinary = float(row["dividend"]) * factor
            stcg = float(row["stcg"]) * factor
            ltcg = float(row["ltcg"]) * factor
            total = math.fsum((ordinary, stcg, ltcg))
            if total <= 0.0:
                continue
            signature = (raw_pay, round(ordinary, 10), round(stcg, 10), round(ltcg, 10))
            prior = sso_seen.get(ex_day)
            if prior is not None:
                if prior == signature:
                    continue
                raise ValueError(f"conflicting duplicate ProShares SSO distribution on {ex_day}")
            sso_seen[ex_day] = signature
            pay_day, snapped = _snap_pay_date_to_nyse(
                raw_pay, nyse_sessions, nyse_set, ex_date=ex_day
            )
            if snapped:
                snapped_pay_dates.append(
                    {
                        "symbol": "SSO",
                        "ex_date": ex_day.isoformat(),
                        "raw_pay_date": raw_pay.isoformat(),
                        "snapped_pay_date": pay_day.isoformat(),
                    }
                )
            sso_divs.append(
                hist.HistoricalDividend(
                    ex_date=ex_day,
                    pay_date=pay_day,
                    cash_amount=total,
                    issuer="proshares",
                    eligible_fraction=0.0,
                    ordinary=ordinary,
                    tax_basis="modeled_proshares_unadjusted_from_issuer_splits",
                    record_date=date.fromisoformat(row["record_date"]),
                    stcg=stcg,
                    ltcg=ltcg,
                )
            )

    spy_divs.sort(key=lambda item: (item.ex_date, item.pay_date))
    bil_divs.sort(key=lambda item: (item.ex_date, item.pay_date))
    sso_divs.sort(key=lambda item: (item.ex_date, item.pay_date))

    dividends = {"SPY": spy_divs, "SSO": sso_divs, "BIL": bil_divs}
    splits = {"SPY": [], "SSO": in_window_sso_splits, "BIL": bil_splits}
    meta = {
        "ssga_source": ssga_source,
        "spy_eligible_fraction": float(spy_eligible_fraction),
        "spy_distribution_count": len(spy_divs),
        "bil_distribution_count": len(bil_divs),
        "sso_distribution_count": len(sso_divs),
        "sso_split_count": len(in_window_sso_splits),
        "bil_split_count": len(bil_splits),
        "snapped_non_session_pay_dates": snapped_pay_dates,
    }
    return dividends, splits, meta


def _read_massive_prices(massive_ledger: Path) -> dict[str, dict[date, tuple[float, float]]]:
    """Read latest verified raw Massive (open, close) prices from a hash-chained ledger."""
    records = _verify_ledger(massive_ledger)
    prices: dict[str, dict[date, tuple[float, float]]] = {}
    for record in records:
        if record.get("record_kind") != "price" or record.get("source") != "massive":
            continue
        blob = json.loads(_verified_blob(massive_ledger, record))
        session_day = date.fromisoformat(blob["session_date"])
        prices.setdefault(record["instrument"], {})[session_day] = (
            float(blob["o"]),
            float(blob["c"]),
        )
    return prices


def reconcile_alpaca_vs_massive_overlap(
    alpaca_bars: Mapping[str, Sequence[hist.HistoricalBar]],
    massive_ledger: Path,
    *,
    tolerance: float = OVERLAP_CLOSE_TOLERANCE,
) -> dict[str, Any]:
    """Compare overlapping Alpaca raw SIP closes against verified Massive pilot closes."""
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and nonnegative, got {tolerance!r}")
    massive_prices = _read_massive_prices(massive_ledger)
    by_symbol: dict[str, dict[str, Any]] = {}
    all_exceedances: list[dict[str, Any]] = []
    all_close_diffs: list[float] = []
    unique_overlap_dates: set[date] = set()

    for symbol in sorted(massive_prices):
        alpaca_seq = alpaca_bars.get(symbol) or ()
        alpaca_by_day = {bar.session_date: bar for bar in alpaca_seq}
        common_days = sorted(massive_prices[symbol].keys() & alpaca_by_day.keys())
        if not common_days:
            by_symbol[symbol] = {
                "overlap_days": 0,
                "first_overlap_date": None,
                "last_overlap_date": None,
                "max_abs_close_diff": None,
                "mean_abs_close_diff": None,
                "max_abs_open_diff": None,
                "within_tolerance": False,
                "exceedances": [],
            }
            continue

        close_diffs: list[float] = []
        open_diffs: list[float] = []
        sym_exceedances: list[dict[str, Any]] = []
        for day in common_days:
            unique_overlap_dates.add(day)
            m_open, m_close = massive_prices[symbol][day]
            a_bar = alpaca_by_day[day]
            c_diff = abs(a_bar.close_price - m_close)
            o_diff = abs(a_bar.open_price - m_open)
            close_diffs.append(c_diff)
            open_diffs.append(o_diff)
            all_close_diffs.append(c_diff)
            if c_diff > tolerance:
                entry = {
                    "symbol": symbol,
                    "session_date": day.isoformat(),
                    "alpaca_close": a_bar.close_price,
                    "massive_close": m_close,
                    "abs_close_diff": c_diff,
                }
                sym_exceedances.append(entry)
                all_exceedances.append(entry)

        max_close = max(close_diffs)
        mean_close = math.fsum(close_diffs) / len(close_diffs)
        max_open = max(open_diffs)
        by_symbol[symbol] = {
            "overlap_days": len(common_days),
            "first_overlap_date": common_days[0].isoformat(),
            "last_overlap_date": common_days[-1].isoformat(),
            "max_abs_close_diff": max_close,
            "mean_abs_close_diff": mean_close,
            "max_abs_open_diff": max_open,
            "within_tolerance": max_close <= tolerance,
            "exceedances": sym_exceedances,
        }

    return {
        "massive_ledger": str(massive_ledger),
        "tolerance": float(tolerance),
        "overlap_days": len(unique_overlap_dates),
        "overlap_pair_count": len(all_close_diffs),
        "max_abs_close_diff": max(all_close_diffs) if all_close_diffs else None,
        "mean_abs_close_diff": (
            math.fsum(all_close_diffs) / len(all_close_diffs) if all_close_diffs else None
        ),
        "within_tolerance": bool(by_symbol)
        and all(item["within_tolerance"] for item in by_symbol.values()),
        "exceedances": all_exceedances,
        "by_symbol": by_symbol,
    }


def select_settled_eval_end(
    sessions: Sequence[date],
    dividends_by_symbol: Mapping[str, Sequence[hist.HistoricalDividend]],
    *,
    eval_start: date,
    require_60d_for_qualified: bool = False,
) -> date:
    """Choose the latest eval_end whose in-window distributions fully settle within capture."""
    ordered = sorted(set(sessions))
    if not ordered:
        raise ValueError("sessions must be non-empty")
    last_captured = ordered[-1]
    candidate = last_captured

    blocking_ex_dates: list[date] = []
    for divs in dividends_by_symbol.values():
        for div in divs:
            if div.cash_amount <= 0.0:
                continue
            if div.ex_date < eval_start or div.ex_date > last_captured:
                continue
            needs_pay_trim = div.pay_date > last_captured
            needs_qdi_trim = (
                require_60d_for_qualified
                and div.eligible_fraction > 0.0
                and (div.ex_date + timedelta(days=60)) > last_captured
            )
            if needs_pay_trim or needs_qdi_trim:
                blocking_ex_dates.append(div.ex_date)

    if blocking_ex_dates:
        earliest_block = min(blocking_ex_dates)
        prior = [day for day in ordered if day < earliest_block]
        if not prior:
            raise ValueError(
                f"no captured session precedes unsettled distribution on {earliest_block}"
            )
        candidate = prior[-1]

    if candidate < eval_start:
        raise ValueError(
            f"settled eval_end {candidate} precedes eval_start {eval_start} "
            f"(last captured {last_captured})"
        )
    return candidate


def _aligned_pair_bars(
    bars: Mapping[str, Sequence[hist.HistoricalBar]],
    instruments: tuple[str, ...],
    *,
    start_floor: date | None = None,
) -> tuple[list[date], dict[str, list[hist.HistoricalBar]]]:
    """Extract consecutive NYSE-aligned bars shared by an instrument pair."""
    by_sym = {
        sym: {
            bar.session_date: bar
            for bar in bars[sym]
            if start_floor is None or bar.session_date >= start_floor
        }
        for sym in instruments
    }
    common = sorted(set.intersection(*(set(by_sym[sym]) for sym in instruments)))
    if not common:
        raise ValueError(f"no overlapping bar sessions for {instruments}")
    expected = hist._nyse_sessions_between(common[0], common[-1])
    if tuple(common) != expected:
        missing = sorted(set(expected) - set(common))
        extra = sorted(set(common) - set(expected))
        raise ValueError(
            f"Alpaca sessions for {instruments} do not match consecutive NYSE calendar "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    aligned = {sym: [by_sym[sym][day] for day in common] for sym in instruments}
    return common, aligned


def _reset_derived_dir(path: Path) -> Path:
    """Remove and recreate a disposable derived ledger directory outside live Option A roots."""
    safe = hist.validate_safe_historical_path(path)
    if safe.exists():
        shutil.rmtree(safe)
    return safe


def prepare_alpaca_ledgers(
    work_dir: Path,
    *,
    bars: Mapping[str, Sequence[hist.HistoricalBar]],
    dividends: Mapping[str, Sequence[hist.HistoricalDividend]],
    splits: Mapping[str, Sequence[hist.HistoricalSplit]],
    spy_eligible_fraction: float = 1.0,
) -> AlpacaLedgerBundle:
    """Build C8, full-2016 B5, and clean post-BIL-split B5 ledgers, pins, and SPY prefixes."""
    safe_work = hist.validate_safe_historical_path(work_dir)
    safe_work.mkdir(parents=True, exist_ok=True)

    c8_sessions, c8_bars = _aligned_pair_bars(bars, ("SPY", "SSO"))
    if len(c8_sessions) < 3:
        raise ValueError("C8 replay requires at least 3 aligned NYSE sessions")
    c8_signal_session = c8_sessions[0]
    c8_eval_start = c8_sessions[1]
    c8_divs = {"SPY": list(dividends.get("SPY", ())), "SSO": list(dividends.get("SSO", ()))}
    c8_splits = {"SPY": list(splits.get("SPY", ())), "SSO": list(splits.get("SSO", ()))}
    c8_eval_end = select_settled_eval_end(
        c8_sessions, c8_divs, eval_start=c8_eval_start, require_60d_for_qualified=False
    )

    c8_root = _reset_derived_dir(safe_work / "c8_ledger")
    c8_pin_file = hist.validate_safe_historical_path(safe_work / "c8_pin.json")
    # Build C8 with include_settlements=False so option_a_pilot.py's conservative dry-run stub
    # supplies per-arm cross-year observe_ric observed_amount cleanly.
    c8_pin = hist.build_historical_ledger(
        c8_root,
        c8_pin_file,
        prices=c8_bars,
        dividends=c8_divs,
        splits=c8_splits,
        source_name="alpaca_sip_raw_c8",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )

    b5_full_sessions, b5_full_bars = _aligned_pair_bars(bars, ("SPY", "BIL"))
    if len(b5_full_sessions) <= CALIBRATION_PREFIX_COUNT:
        raise ValueError(
            f"B5 replay requires > {CALIBRATION_PREFIX_COUNT} aligned NYSE sessions, "
            f"got {len(b5_full_sessions)}"
        )
    b5_full_eval_start = b5_full_sessions[CALIBRATION_PREFIX_COUNT]
    b5_full_divs = {"SPY": list(dividends.get("SPY", ())), "BIL": list(dividends.get("BIL", ()))}
    b5_full_splits = {"SPY": list(splits.get("SPY", ())), "BIL": list(splits.get("BIL", ()))}
    b5_full_eval_end = select_settled_eval_end(
        b5_full_sessions,
        b5_full_divs,
        eval_start=b5_full_eval_start,
        require_60d_for_qualified=spy_eligible_fraction > 0.0,
    )

    b5_full_root = _reset_derived_dir(safe_work / "b5_full_ledger")
    b5_full_pin_file = hist.validate_safe_historical_path(safe_work / "b5_full_pin.json")
    b5_full_flat_pin_file = hist.validate_safe_historical_path(safe_work / "b5_full_flat_pin.json")
    b5_full_prefix_file = hist.validate_safe_historical_path(safe_work / "b5_full_spy_prefix.json")
    b5_full_pin = hist.build_historical_ledger(
        b5_full_root,
        b5_full_pin_file,
        prices=b5_full_bars,
        dividends=b5_full_divs,
        splits=b5_full_splits,
        source_name="alpaca_sip_raw_b5_full",
        instruments=("SPY", "BIL"),
        include_settlements=True,
    )
    # b5-volatility-overlay/code/run.py reads a flat {"record_count", "final_record_sha256"} pin.
    write_json(b5_full_flat_pin_file, b5_full_pin, strict=True)
    hist.build_spy_calibration_prefix(
        b5_full_bars["SPY"],
        b5_full_divs["SPY"],
        b5_full_splits["SPY"],
        eval_start=b5_full_eval_start,
        out_path=b5_full_prefix_file,
        count=CALIBRATION_PREFIX_COUNT,
    )

    post_split_root: Path | None = None
    post_split_pin_file: Path | None = None
    post_split_flat_pin_file: Path | None = None
    post_split_prefix_file: Path | None = None
    post_split_pin: dict[str, Any] | None = None
    post_split_eval_start: date | None = None
    post_split_eval_end: date | None = None

    post_candidates = [day for day in b5_full_sessions if day >= POST_BIL_SPLIT_START]
    if len(post_candidates) > CALIBRATION_PREFIX_COUNT:
        post_sessions, post_bars = _aligned_pair_bars(
            bars, ("SPY", "BIL"), start_floor=POST_BIL_SPLIT_START
        )
        post_split_eval_start = post_sessions[CALIBRATION_PREFIX_COUNT]
        post_divs = {
            "SPY": [d for d in b5_full_divs["SPY"] if d.ex_date >= POST_BIL_SPLIT_START],
            "BIL": [d for d in b5_full_divs["BIL"] if d.ex_date >= POST_BIL_SPLIT_START],
        }
        post_splits = {"SPY": [], "BIL": []}
        post_split_eval_end = select_settled_eval_end(
            post_sessions,
            post_divs,
            eval_start=post_split_eval_start,
            require_60d_for_qualified=spy_eligible_fraction > 0.0,
        )
        post_split_root = _reset_derived_dir(safe_work / "b5_post_split_ledger")
        post_split_pin_file = hist.validate_safe_historical_path(
            safe_work / "b5_post_split_pin.json"
        )
        post_split_flat_pin_file = hist.validate_safe_historical_path(
            safe_work / "b5_post_split_flat_pin.json"
        )
        post_split_prefix_file = hist.validate_safe_historical_path(
            safe_work / "b5_post_split_spy_prefix.json"
        )
        post_split_pin = hist.build_historical_ledger(
            post_split_root,
            post_split_pin_file,
            prices=post_bars,
            dividends=post_divs,
            splits=post_splits,
            source_name="alpaca_sip_raw_b5_post_bil_split",
            instruments=("SPY", "BIL"),
            include_settlements=True,
        )
        write_json(post_split_flat_pin_file, post_split_pin, strict=True)
        hist.build_spy_calibration_prefix(
            post_bars["SPY"],
            post_divs["SPY"],
            post_splits["SPY"],
            eval_start=post_split_eval_start,
            out_path=post_split_prefix_file,
            count=CALIBRATION_PREFIX_COUNT,
        )

    return AlpacaLedgerBundle(
        work_dir=safe_work,
        first_session=min(c8_sessions[0], b5_full_sessions[0]),
        last_captured_session=b5_full_sessions[-1],
        spy_eligible_fraction=float(spy_eligible_fraction),
        c8_ledger_root=c8_root,
        c8_pin_file=c8_pin_file,
        c8_pin=c8_pin,
        c8_signal_session=c8_signal_session,
        c8_eval_start=c8_eval_start,
        c8_eval_end=c8_eval_end,
        b5_full_ledger_root=b5_full_root,
        b5_full_pin_file=b5_full_pin_file,
        b5_full_flat_pin_file=b5_full_flat_pin_file,
        b5_full_prefix_file=b5_full_prefix_file,
        b5_full_pin=b5_full_pin,
        b5_full_eval_start=b5_full_eval_start,
        b5_full_eval_end=b5_full_eval_end,
        b5_post_split_ledger_root=post_split_root,
        b5_post_split_pin_file=post_split_pin_file,
        b5_post_split_flat_pin_file=post_split_flat_pin_file,
        b5_post_split_prefix_file=post_split_prefix_file,
        b5_post_split_pin=post_split_pin,
        b5_post_split_eval_start=post_split_eval_start,
        b5_post_split_eval_end=post_split_eval_end,
    )


def _subprocess_env() -> dict[str, str]:
    """Return a clean child environment with src on PYTHONPATH and no API secrets."""
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith("APCA_") and key != "MASSIVE_API_KEY"
    }
    src_path = str(ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}:{existing}" if existing else src_path
    return env


def _extract_error_line(stderr: str, stdout: str) -> str:
    """Return the most informative non-empty trailing error line from subprocess output."""
    for text in (stderr, stdout):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return "subprocess exited non-zero without output"


def run_alpaca_replay(
    bundle: AlpacaLedgerBundle,
    *,
    python_executable: str | None = None,
    opening_wealth: float | None = None,
    try_full_b5: bool = True,
    subprocess_runner: SubprocessRunner = subprocess.run,
) -> dict[str, Any]:
    """Execute C8 and B5 CLI replays as subprocesses, capturing v26 reverse-split blocks."""
    py_exe = python_executable or sys.executable
    env = _subprocess_env()
    out_dir = hist.validate_safe_historical_path(bundle.work_dir / "replay_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    c8_out = out_dir / "c8_alpaca_replay.json"
    c8_cmd = [
        py_exe,
        str(C8_PILOT_SCRIPT),
        "--mode",
        "dry-run",
        "--ledger-root",
        str(bundle.c8_ledger_root),
        "--ledger-pin",
        str(bundle.c8_pin_file),
        "--dry-run-start",
        bundle.c8_eval_start.isoformat(),
        "--dry-run-end",
        bundle.c8_eval_end.isoformat(),
        "--historical-market-clock",
        "--dry-run-with-conservative-settlements",
        "--out",
        str(c8_out),
    ]
    c8_proc = subprocess_runner(c8_cmd, capture_output=True, text=True, check=False, env=env)
    if c8_proc.returncode != 0:
        detail = _extract_error_line(c8_proc.stderr, c8_proc.stdout)
        raise RuntimeError(f"C8 Alpaca replay failed (rc={c8_proc.returncode}): {detail}")
    c8_result: dict[str, Any] = {
        "status": "ok",
        "signal_session": bundle.c8_signal_session.isoformat(),
        "eval_start": bundle.c8_eval_start.isoformat(),
        "eval_end": bundle.c8_eval_end.isoformat(),
        "out_path": str(c8_out),
        "payload": json.loads(c8_out.read_text(encoding="utf-8")),
    }

    b5_full_result: dict[str, Any]
    b5_full_block_reason: str | None = None
    if try_full_b5:
        b5_full_out = out_dir / "b5_full_2016_replay.json"
        b5_full_cmd = [
            py_exe,
            str(B5_RUN_SCRIPT),
            "--eval-start",
            bundle.b5_full_eval_start.isoformat(),
            "--eval-end",
            bundle.b5_full_eval_end.isoformat(),
            "--settlement-cutoff",
            bundle.last_captured_session.isoformat(),
            "--ledger-root",
            str(bundle.b5_full_ledger_root),
            "--pin-file",
            str(bundle.b5_full_flat_pin_file),
            "--frozen-prefix-file",
            str(bundle.b5_full_prefix_file),
            "--out",
            str(b5_full_out),
        ]
        if opening_wealth is not None:
            b5_full_cmd.extend(["--opening-wealth", str(opening_wealth)])
        full_proc = subprocess_runner(
            b5_full_cmd, capture_output=True, text=True, check=False, env=env
        )
        if full_proc.returncode == 0:
            b5_full_result = {
                "status": "ok",
                "eval_start": bundle.b5_full_eval_start.isoformat(),
                "eval_end": bundle.b5_full_eval_end.isoformat(),
                "settlement_cutoff": bundle.last_captured_session.isoformat(),
                "out_path": str(b5_full_out),
                "payload": json.loads(b5_full_out.read_text(encoding="utf-8")),
            }
        else:
            combined = f"{full_proc.stderr}\n{full_proc.stdout}"
            if "fractional shares" in combined.lower():
                b5_full_block_reason = _extract_error_line(full_proc.stderr, full_proc.stdout)
                b5_full_result = {
                    "status": "blocked_fractional_reverse_split",
                    "eval_start": bundle.b5_full_eval_start.isoformat(),
                    "eval_end": bundle.b5_full_eval_end.isoformat(),
                    "settlement_cutoff": bundle.last_captured_session.isoformat(),
                    "block_reason": b5_full_block_reason,
                }
            else:
                detail = _extract_error_line(full_proc.stderr, full_proc.stdout)
                raise RuntimeError(
                    f"B5 full-2016 Alpaca replay failed unexpectedly (rc={full_proc.returncode}): "
                    f"{detail}"
                )
    else:
        b5_full_result = {
            "status": "skipped",
            "eval_start": bundle.b5_full_eval_start.isoformat(),
            "eval_end": bundle.b5_full_eval_end.isoformat(),
        }

    b5_post_split_result: dict[str, Any]
    if (
        bundle.b5_post_split_ledger_root is not None
        and bundle.b5_post_split_flat_pin_file is not None
        and bundle.b5_post_split_prefix_file is not None
        and bundle.b5_post_split_eval_start is not None
        and bundle.b5_post_split_eval_end is not None
    ):
        b5_post_out = out_dir / "b5_post_split_replay.json"
        b5_post_cmd = [
            py_exe,
            str(B5_RUN_SCRIPT),
            "--eval-start",
            bundle.b5_post_split_eval_start.isoformat(),
            "--eval-end",
            bundle.b5_post_split_eval_end.isoformat(),
            "--settlement-cutoff",
            bundle.last_captured_session.isoformat(),
            "--ledger-root",
            str(bundle.b5_post_split_ledger_root),
            "--pin-file",
            str(bundle.b5_post_split_flat_pin_file),
            "--frozen-prefix-file",
            str(bundle.b5_post_split_prefix_file),
            "--out",
            str(b5_post_out),
        ]
        if opening_wealth is not None:
            b5_post_cmd.extend(["--opening-wealth", str(opening_wealth)])
        post_proc = subprocess_runner(
            b5_post_cmd, capture_output=True, text=True, check=False, env=env
        )
        if post_proc.returncode != 0:
            detail = _extract_error_line(post_proc.stderr, post_proc.stdout)
            raise RuntimeError(
                f"B5 post-split Alpaca replay failed (rc={post_proc.returncode}): {detail}"
            )
        b5_post_split_result = {
            "status": "ok",
            "warmup_start": POST_BIL_SPLIT_START.isoformat(),
            "eval_start": bundle.b5_post_split_eval_start.isoformat(),
            "eval_end": bundle.b5_post_split_eval_end.isoformat(),
            "settlement_cutoff": bundle.last_captured_session.isoformat(),
            "out_path": str(b5_post_out),
            "payload": json.loads(b5_post_out.read_text(encoding="utf-8")),
        }
    else:
        b5_post_split_result = {"status": "unavailable_insufficient_post_split_sessions"}

    return {
        "c8": c8_result,
        "b5_full_2016": b5_full_result,
        "b5_full_2016_block_reason": b5_full_block_reason,
        "b5_post_split": b5_post_split_result,
    }


def _resolve_read_path(path: Path) -> Path:
    """Resolve a read-only input path relative to ROOT when not already absolute."""
    return path if path.is_absolute() else ROOT / path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with pinned historical date bounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"first capture date YYYY-MM-DD (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help=f"last capture date YYYY-MM-DD (default: {DEFAULT_END})",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="scratch directory for Alpaca cache, derived ledgers, and subprocess outputs",
    )
    parser.add_argument(
        "--ssga-workbook",
        type=Path,
        default=DEFAULT_SSGA_WORKBOOK,
        help="read-only State Street historical distributions XLSX workbook",
    )
    parser.add_argument(
        "--massive-b5-ledger",
        type=Path,
        default=DEFAULT_MASSIVE_B5_LEDGER,
        help="read-only Massive B5 pilot ledger for 2024-2026 overlap cross-check",
    )
    parser.add_argument(
        "--massive-c8-ledger",
        type=Path,
        default=DEFAULT_MASSIVE_C8_LEDGER,
        help="read-only Massive C8 pilot ledger for 2024-2026 overlap cross-check",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="capture-only .env file for APCA_API_KEY_ID / APCA_API_SECRET_KEY",
    )
    parser.add_argument(
        "--spy-eligible-fraction",
        type=float,
        default=1.0,
        help="modeled QDI eligible fraction for historical SPY dividends (default: 1.0)",
    )
    parser.add_argument(
        "--opening-wealth",
        type=float,
        default=None,
        help="optional B5 opening cash override (default uses B5 study default)",
    )
    parser.add_argument(
        "--skip-full-b5",
        action="store_true",
        help="skip attempting the full 2016 B5 run across the 2017-11-30 BIL reverse split",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="re-download Alpaca bars and ProShares issuer files instead of reusing raw_cache",
    )
    parser.add_argument(
        "--engine",
        choices=("fast", "pinned-cli"),
        default="fast",
        help="execution engine: fast in-memory ResearchAccounting v26 or pinned subprocess CLIs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output JSON path for consolidated Alpaca 10y results",
    )
    return parser


def _compact_replay_for_summary(replay: dict[str, Any]) -> dict[str, Any]:
    """Strip 2,500-session B5 daily arrays in main() JSON while keeping raw files on disk."""
    compact = dict(replay)
    for key in ("b5_full_2016", "b5_post_split"):
        section = compact.get(key)
        if isinstance(section, dict) and isinstance(section.get("payload"), dict):
            payload = section["payload"]
            if "result" not in payload:
                continue
            payload_copy = dict(payload)
            result_copy = dict(payload_copy.get("result", {}))
            result_copy.pop("price_cutoffs", None)
            result_copy["arms"] = {
                arm_name: {
                    k: v for k, v in arm_val.items() if k not in ("daily_marks", "spy_exposures")
                }
                for arm_name, arm_val in result_copy.get("arms", {}).items()
                if isinstance(arm_val, dict)
            }
            payload_copy["result"] = result_copy
            compact[key] = {**section, "payload": payload_copy}
    return compact


def run_alpaca_fast_replay(  # noqa: PLR0913
    bundle: AlpacaLedgerBundle,
    *,
    bars: Mapping[str, Sequence[hist.HistoricalBar]],
    ssga_workbook_path: Path | None,
    cache_dir: Path,
    refresh_cache: bool,
    opening_wealth: float | None = None,
    try_full_b5: bool = True,
) -> dict[str, Any]:
    """Run C8 (11y) and B5 (post-split 8y + sensitivity) using parity-verified fast replay."""
    wealth = 1000.0 if opening_wealth is None else float(opening_wealth)
    c8_payload = fast_replay.run_fast_c8_replay(
        bundle.c8_ledger_root,
        eval_start=bundle.c8_eval_start,
        eval_end=bundle.c8_eval_end,
        pin=bundle.c8_pin,
    )

    b5_full_result: dict[str, Any]
    b5_full_block_reason: str | None = None
    if try_full_b5:
        try:
            full_payload = fast_replay.run_fast_b5_replay(
                bundle.b5_full_ledger_root,
                prefix_file=bundle.b5_full_prefix_file,
                eval_start=bundle.b5_full_eval_start,
                eval_end=bundle.b5_full_eval_end,
                settlement_cutoff=bundle.last_captured_session,
                pin=bundle.b5_full_pin,
                opening_wealth=wealth,
            )
            b5_full_result = {
                "status": "ok",
                "eval_start": bundle.b5_full_eval_start.isoformat(),
                "eval_end": bundle.b5_full_eval_end.isoformat(),
                "settlement_cutoff": bundle.last_captured_session.isoformat(),
                "payload": full_payload,
            }
        except ValueError as exc:
            msg = str(exc).lower()
            if any(
                token in msg
                for token in ("fractional", "qualification lot", "holding-period", "wash")
            ):
                b5_full_block_reason = str(exc)
                b5_full_result = {
                    "status": (
                        "blocked_fractional_reverse_split"
                        if "fractional" in msg
                        else "blocked_qdi_holding_history"
                    ),
                    "eval_start": bundle.b5_full_eval_start.isoformat(),
                    "eval_end": bundle.b5_full_eval_end.isoformat(),
                    "settlement_cutoff": bundle.last_captured_session.isoformat(),
                    "block_reason": b5_full_block_reason,
                }
            else:
                raise
    else:
        b5_full_result = {
            "status": "skipped",
            "eval_start": bundle.b5_full_eval_start.isoformat(),
            "eval_end": bundle.b5_full_eval_end.isoformat(),
        }

    b5_qdi1_block_reason: str | None = None
    b5_post_split_result: dict[str, Any] = {
        "status": "unavailable_insufficient_post_split_sessions"
    }
    b5_post_split_10k: dict[str, Any] | None = None

    if (
        bundle.b5_post_split_ledger_root is not None
        and bundle.b5_post_split_pin is not None
        and bundle.b5_post_split_prefix_file is not None
        and bundle.b5_post_split_eval_start is not None
        and bundle.b5_post_split_eval_end is not None
    ):
        run_qdi0_fallback = bundle.spy_eligible_fraction == 0.0
        if bundle.spy_eligible_fraction > 0.0:
            try:
                qdi_payload = fast_replay.run_fast_b5_replay(
                    bundle.b5_post_split_ledger_root,
                    prefix_file=bundle.b5_post_split_prefix_file,
                    eval_start=bundle.b5_post_split_eval_start,
                    eval_end=bundle.b5_post_split_eval_end,
                    settlement_cutoff=bundle.last_captured_session,
                    pin=bundle.b5_post_split_pin,
                    opening_wealth=wealth,
                )
                b5_post_split_result = {
                    "status": "ok",
                    "warmup_start": POST_BIL_SPLIT_START.isoformat(),
                    "eval_start": bundle.b5_post_split_eval_start.isoformat(),
                    "eval_end": bundle.b5_post_split_eval_end.isoformat(),
                    "settlement_cutoff": bundle.last_captured_session.isoformat(),
                    "spy_eligible_fraction": bundle.spy_eligible_fraction,
                    "payload": qdi_payload,
                }
                b5_post_split_10k = fast_replay.run_fast_b5_replay(
                    bundle.b5_post_split_ledger_root,
                    prefix_file=bundle.b5_post_split_prefix_file,
                    eval_start=bundle.b5_post_split_eval_start,
                    eval_end=bundle.b5_post_split_eval_end,
                    settlement_cutoff=bundle.last_captured_session,
                    pin=bundle.b5_post_split_pin,
                    opening_wealth=10_000.0,
                )
            except ValueError as exc:
                msg = str(exc).lower()
                if any(token in msg for token in ("holding-period", "wash", "qualification lot")):
                    b5_qdi1_block_reason = str(exc)
                    run_qdi0_fallback = True
                else:
                    raise

        if run_qdi0_fallback:
            qdi0_divs, _, _ = load_issuer_actions(
                start=POST_BIL_SPLIT_START,
                end=bundle.last_captured_session,
                ssga_workbook_path=ssga_workbook_path,
                cache_dir=cache_dir,
                refresh_cache=refresh_cache,
                spy_eligible_fraction=0.0,
            )
            post_sessions, post_bars = _aligned_pair_bars(
                bars, ("SPY", "BIL"), start_floor=POST_BIL_SPLIT_START
            )
            qdi0_divs_pair = {
                "SPY": [d for d in qdi0_divs["SPY"] if d.ex_date >= POST_BIL_SPLIT_START],
                "BIL": [d for d in qdi0_divs["BIL"] if d.ex_date >= POST_BIL_SPLIT_START],
            }
            qdi0_eval_start = post_sessions[CALIBRATION_PREFIX_COUNT]
            qdi0_eval_end = select_settled_eval_end(
                post_sessions,
                qdi0_divs_pair,
                eval_start=qdi0_eval_start,
                require_60d_for_qualified=False,
            )
            qdi0_root = _reset_derived_dir(bundle.work_dir / "b5_post_split_qdi0_ledger")
            qdi0_pin_file = hist.validate_safe_historical_path(
                bundle.work_dir / "b5_post_split_qdi0_pin.json"
            )
            qdi0_prefix_file = hist.validate_safe_historical_path(
                bundle.work_dir / "b5_post_split_qdi0_prefix.json"
            )
            qdi0_pin = hist.build_historical_ledger(
                qdi0_root,
                qdi0_pin_file,
                prices=post_bars,
                dividends=qdi0_divs_pair,
                splits={"SPY": [], "BIL": []},
                source_name="alpaca_sip_raw_b5_post_bil_split_qdi0",
                instruments=("SPY", "BIL"),
                include_settlements=True,
            )
            hist.build_spy_calibration_prefix(
                post_bars["SPY"],
                qdi0_divs_pair["SPY"],
                [],
                eval_start=qdi0_eval_start,
                out_path=qdi0_prefix_file,
                count=CALIBRATION_PREFIX_COUNT,
            )
            qdi0_payload = fast_replay.run_fast_b5_replay(
                qdi0_root,
                prefix_file=qdi0_prefix_file,
                eval_start=qdi0_eval_start,
                eval_end=qdi0_eval_end,
                settlement_cutoff=bundle.last_captured_session,
                pin=qdi0_pin,
                opening_wealth=wealth,
            )
            b5_post_split_result = {
                "status": "ok",
                "warmup_start": POST_BIL_SPLIT_START.isoformat(),
                "eval_start": qdi0_eval_start.isoformat(),
                "eval_end": qdi0_eval_end.isoformat(),
                "settlement_cutoff": bundle.last_captured_session.isoformat(),
                "spy_eligible_fraction": 0.0,
                "payload": qdi0_payload,
            }
            b5_post_split_10k = fast_replay.run_fast_b5_replay(
                qdi0_root,
                prefix_file=qdi0_prefix_file,
                eval_start=qdi0_eval_start,
                eval_end=qdi0_eval_end,
                settlement_cutoff=bundle.last_captured_session,
                pin=qdi0_pin,
                opening_wealth=10_000.0,
            )

    return {
        "engine": "fast_in_memory_v26",
        "c8": {
            "status": "ok",
            "signal_session": bundle.c8_signal_session.isoformat(),
            "eval_start": bundle.c8_eval_start.isoformat(),
            "eval_end": bundle.c8_eval_end.isoformat(),
            "payload": c8_payload,
        },
        "b5_full_2016": b5_full_result,
        "b5_full_2016_block_reason": b5_full_block_reason,
        "b5_qdi1_block_reason": b5_qdi1_block_reason,
        "b5_post_split": b5_post_split_result,
        "b5_post_split_10k_sensitivity": b5_post_split_10k,
    }


def main(argv: list[str] | None = None) -> int:
    """Capture/load Alpaca SIP bars and issuer actions, reconcile Massive, and replay C8 + B5."""
    parser = build_parser()
    args = parser.parse_args(argv)

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if start > end:
        parser.error("--start must not follow --end")
    if (
        not math.isfinite(args.spy_eligible_fraction)
        or not 0.0 <= args.spy_eligible_fraction <= 1.0
    ):
        parser.error("--spy-eligible-fraction must be between 0.0 and 1.0")
    if args.opening_wealth is not None and (
        not math.isfinite(args.opening_wealth) or args.opening_wealth <= 0.0
    ):
        parser.error("--opening-wealth must be a positive finite number")

    work_dir = hist.validate_safe_historical_path(
        args.work_dir if args.work_dir.is_absolute() else ROOT / args.work_dir
    )
    out_path = hist.validate_safe_historical_path(
        args.out if args.out.is_absolute() else ROOT / args.out
    )
    cache_dir = work_dir / "raw_cache"

    env_file = _resolve_read_path(args.env_file) if args.env_file is not None else None
    bars, bars_from_cache = load_or_fetch_alpaca_bars(
        ALPACA_SYMBOLS,
        start,
        end,
        cache_dir=cache_dir,
        env_file=env_file,
        refresh_cache=args.refresh_cache,
    )

    ssga_path = _resolve_read_path(args.ssga_workbook)
    dividends, splits, issuer_meta = load_issuer_actions(
        start=start,
        end=end,
        ssga_workbook_path=ssga_path if ssga_path.is_file() else None,
        cache_dir=cache_dir,
        refresh_cache=args.refresh_cache,
        spy_eligible_fraction=args.spy_eligible_fraction,
    )

    overlap_checks: dict[str, Any] = {}
    for label, ledger_arg in (
        ("massive_b5_pilot", args.massive_b5_ledger),
        ("massive_c8_pilot", args.massive_c8_ledger),
    ):
        ledger_path = _resolve_read_path(ledger_arg)
        if (ledger_path / "observations.jsonl").is_file():
            overlap_checks[label] = reconcile_alpaca_vs_massive_overlap(bars, ledger_path)
        else:
            overlap_checks[label] = {
                "status": "skipped_missing_ledger",
                "massive_ledger": str(ledger_path),
            }

    bundle = prepare_alpaca_ledgers(
        work_dir,
        bars=bars,
        dividends=dividends,
        splits=splits,
        spy_eligible_fraction=args.spy_eligible_fraction,
    )
    if args.engine == "fast":
        replay = run_alpaca_fast_replay(
            bundle,
            bars=bars,
            ssga_workbook_path=ssga_path if ssga_path.is_file() else None,
            cache_dir=cache_dir,
            refresh_cache=args.refresh_cache,
            opening_wealth=args.opening_wealth,
            try_full_b5=not args.skip_full_b5,
        )
    else:
        replay = run_alpaca_replay(
            bundle,
            opening_wealth=args.opening_wealth,
            try_full_b5=not args.skip_full_b5,
        )

    payload: dict[str, Any] = {
        "study": "b5-c8-historical-backtests",
        "dataset": "alpaca_sip_raw_2016_2026",
        "seen_dates_disclosure": (
            "Historical diagnostic on seen dates (2016-2026), not prospective forward proof."
        ),
        "fill_convention": "raw_open_close_with_issuer_actions",
        "capture": {
            "symbols": list(ALPACA_SYMBOLS),
            "requested_start": start.isoformat(),
            "requested_end": end.isoformat(),
            "first_captured_session": bundle.first_session.isoformat(),
            "last_captured_session": bundle.last_captured_session.isoformat(),
            "bar_counts": {sym: len(bars[sym]) for sym in ALPACA_SYMBOLS},
            "bars_from_cache": bars_from_cache,
            "issuer_actions": issuer_meta,
        },
        "overlap_vs_massive": overlap_checks,
        "ledgers": {
            "c8_pin": bundle.c8_pin,
            "b5_full_pin": bundle.b5_full_pin,
            "b5_post_split_pin": bundle.b5_post_split_pin,
        },
        "replay": _compact_replay_for_summary(replay),
        "provenance": binding(ROOT),
    }
    write_json(out_path, payload, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
