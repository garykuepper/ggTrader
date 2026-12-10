"""Verify, capture, and dry-run Option A (Massive Basic + State Street) inputs for B5."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dotenv import dotenv_values

from ggTrader.lab.etf_capture import (
    CaptureError,
    _verified_blob,
    capture_raw,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS
from ggTrader.lab.etf_provider_contract import (
    massive_agg_session_date,
    parse_ssga_distributions_xlsx,
    raw_massive_prices,
)
from ggTrader.lab.massive_c8_client import (
    MassiveBasicClient,
    _dividend_mismatches,
    _sessions,
    _split_mismatches,
    capture_option_a_window,
    fetch_ssga_workbook,
    reconcile_option_a_window,
    verify_option_a_window,
)
from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

import b5_volatility_overlay  # noqa: E402
from volatility_signal import (  # noqa: E402
    AMENDED_DECISION_TIME,
    EASTERN,
    FALLBACK_DECISION_TIME,
    MIN_ESTIMATES,
    RETURN_COUNT,
    FrozenCalibrationPrefix,
    build_frozen_prefix,
    nyse_close_time,
    nyse_sessions_between,
)

Row = dict[str, Any]
REQUIRED_PREFIX_CLOSES = RETURN_COUNT + MIN_ESTIMATES
_ENV_KEY = "MASSIVE_API_KEY"
_SYMBOLS = tuple(_B5_ISSUERS)
_HIST_PRICE_TIME = time(20, 15)
_ACTION_RECORD_KINDS = {"action_coverage", "payable", "distribution", "split"}


def _canonical(payload: Row) -> bytes:
    """Serialize capture rows with deterministic formatting for digest replay."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def _date(value: str) -> date:
    """Parse an ISO calendar date for CLI arguments."""
    return date.fromisoformat(value)


def _eastern_stamp(day: date, clock: time) -> datetime:
    """Build an aware America/New_York timestamp for one trading day and clock."""
    return datetime.combine(day, clock, EASTERN)


def _latest_nyse_session_on_or_before(start: date, requested_end: date) -> date:
    """Return the newest NYSE trading day within [start, requested_end]."""
    sessions = nyse_sessions_between(start, requested_end)
    if not sessions:
        raise CaptureError(f"no NYSE trading sessions in {start}..{requested_end}")
    return sessions[-1]


def _default_pin_path(root: Path) -> Path:
    """Derive a default sidecar pin path outside tracked repository directories."""
    return root.parent / f"{root.name}-latest.json"


def _read_pin_payload(path: Path) -> Row:
    """Load an external Option A pin payload from disk."""
    payload = json.loads(path.read_bytes())
    return payload["ledger_pin"] if "ledger_pin" in payload else payload


def _read_secret(env_file: Path) -> str:
    """Load Massive credentials explicitly on operator CLI runs."""
    api_key = os.environ.get(_ENV_KEY) or dotenv_values(env_file).get(_ENV_KEY)
    if not api_key or not isinstance(api_key, str) or not api_key.strip():
        raise CaptureError(f"{_ENV_KEY} is required in {env_file} or environment")
    return api_key.strip()


def _redact_secrets(payload: Any, secrets: Sequence[str]) -> Any:
    """Strip any secret token substrings recursively before writing JSON reports."""
    active = [secret for secret in secrets if secret]
    if isinstance(payload, dict):
        return {key: _redact_secrets(value, active) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_redact_secrets(item, active) for item in payload]
    if isinstance(payload, str):
        text = payload
        for secret in active:
            text = re.sub(re.escape(secret), "[REDACTED]", text)
        return text
    return payload


def _refuse_tracked_prefix_path(path: Path) -> None:
    """Keep Massive-derived daily return series out of tracked repository directories."""
    resolved = path.resolve()
    repo_root = ROOT.resolve()
    try:
        rel = resolved.relative_to(repo_root)
    except ValueError:
        return
    if (
        not rel.parts
        or rel.parts[0] != "data"
        or len(rel.parts) < 2
        or rel.parts[1] != "b5_option_a"
    ):
        raise CaptureError(
            "frozen SPY return prefix contains vendor-derived series and must be written "
            "under data/b5_option_a/ or outside the repository"
        )


def _fetch_b5_inputs(
    client: MassiveBasicClient,
    start: date,
    price_end: date,
    action_end: date,
    *,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch Massive bars, dividends, splits, and a single State Street workbook."""
    bars = {ticker: client.fetch_daily_bars(ticker, start, price_end) for ticker in _SYMBOLS}
    dividends = {
        ticker: client.fetch_dividends(ticker, ex_date_gte=start, ex_date_lte=action_end)
        for ticker in _SYMBOLS
    }
    splits = {ticker: client.fetch_splits(ticker) for ticker in _SYMBOLS}
    wb_bytes = (
        fetch_ssga_workbook() if urlopen_fn is None else fetch_ssga_workbook(urlopen_fn=urlopen_fn)
    )
    ssga = {
        ticker: parse_ssga_distributions_xlsx(wb_bytes, symbol=ticker, start=start, end=action_end)
        for ticker in _SYMBOLS
    }
    return {"bars": bars, "dividends": dividends, "splits": splits, "ssga": ssga}


def _reconcile_b5(inputs: dict[str, Any], start: date, price_end: date, action_end: date) -> Row:
    """Reconcile raw prices through price_end and corporate actions through action_end."""
    report = reconcile_option_a_window(
        start=start,
        end=price_end,
        bars_by_ticker=inputs["bars"],
        dividends_by_ticker=inputs["dividends"],
        splits_by_ticker=inputs["splits"],
        issuer_distributions=inputs["ssga"],
        issuer_splits_by_ticker={ticker: () for ticker in _SYMBOLS},
        issuers=_B5_ISSUERS,
        strict=True,
    )
    if action_end > price_end:
        action_sessions = _sessions(start, action_end)
        extra_split_misses = {
            ticker: misses
            for ticker in _SYMBOLS
            if (
                misses := _split_mismatches(
                    inputs["splits"][ticker], {}, action_sessions, start, action_end
                )
            )
        }
        extra_div_misses = {
            ticker: misses
            for ticker in _SYMBOLS
            if (
                misses := _dividend_mismatches(
                    inputs["dividends"][ticker],
                    inputs["ssga"][ticker],
                    {},
                    action_sessions,
                    start,
                    action_end,
                )
            )
        }
        if extra_split_misses or extra_div_misses:
            raise CaptureError(
                f"Option A morning action reconciliation failed across {start}..{action_end}"
            )
        report["action_end"] = action_end.isoformat()
        report["action_calendar_days"] = len(action_sessions)
    return report


def _capture_b5(
    root: Path,
    start: date,
    requested_end: date,
    client: MassiveBasicClient,
    expected_pin: Row | None,
    *,
    phase: str = "full",
    allow_pending_today: bool = False,
    urlopen_fn: Callable[..., Any] | None = None,
) -> tuple[Row, Row, datetime, bool]:
    """Capture verified B5 SPY/BIL prices and actions with phase-aware cutoffs."""
    if phase not in ("full", "morning", "evening"):
        raise CaptureError(f"unsupported B5 capture phase: {phase}")
    sessions = nyse_sessions_between(start, requested_end)
    if not sessions:
        raise CaptureError(f"no NYSE sessions in {start}..{requested_end}")
    target_end = sessions[-1]

    if phase == "morning":
        if len(sessions) < 2:
            raise CaptureError(
                "morning capture requires at least one prior NYSE session for prices"
            )
        price_end = sessions[-2]
        action_end = target_end
        pending_today = True
    else:
        price_end = target_end
        action_end = target_end
        pending_today = False

    inputs = _fetch_b5_inputs(client, start, price_end, action_end, urlopen_fn=urlopen_fn)
    if phase == "evening" and allow_pending_today and len(sessions) >= 2:
        bar_check = reconcile_option_a_window(
            start=start,
            end=price_end,
            bars_by_ticker=inputs["bars"],
            dividends_by_ticker=inputs["dividends"],
            splits_by_ticker=inputs["splits"],
            issuer_distributions=inputs["ssga"],
            issuer_splits_by_ticker={ticker: () for ticker in _SYMBOLS},
            issuers=_B5_ISSUERS,
            strict=False,
        )
        missing_today = any(
            bar_check["missing_days"][ticker] == [target_end.isoformat()] for ticker in _SYMBOLS
        )
        non_today_errors = (
            any(bar_check["extra_days"].values())
            or any(bar_check["price_errors"].values())
            or any(bar_check["split_mismatches"].values())
            or any(bar_check["dividend_mismatches"].values())
            or any(
                days and days != [target_end.isoformat()]
                for days in bar_check["missing_days"].values()
            )
        )
        if missing_today and not non_today_errors:
            price_end = sessions[-2]
            inputs["bars"] = {
                ticker: [
                    row
                    for row in inputs["bars"][ticker]
                    if massive_agg_session_date(row) <= price_end
                ]
                for ticker in _SYMBOLS
            }
            pending_today = True

    reconciliation = _reconcile_b5(inputs, start, price_end, action_end)
    observed_at = datetime.now(timezone.utc)
    capture = capture_option_a_window(
        root,
        start=start,
        end=price_end,
        action_end=action_end if action_end != price_end else None,
        bars_by_ticker=inputs["bars"],
        dividends_by_ticker=inputs["dividends"],
        splits_by_ticker=inputs["splits"],
        observed_at=observed_at,
        expected_pin=expected_pin,
        issuer_distributions=inputs["ssga"],
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    return capture["ledger_pin"], reconciliation, observed_at, pending_today


def _copy_ledger(source: Path, dest: Path, records: list[Row]) -> None:
    """Clone raw verified blobs before re-clocking a temporary pilot replay copy."""
    for row in records:
        capture_raw(
            dest,
            instrument=row["instrument"],
            record_kind=row["record_kind"],
            source=row["source"],
            source_id=row["source_id"],
            observed_at=datetime.fromisoformat(row["observed_at_utc"]),
            raw=_verified_blob(source, row),
        )


def _historical_market_ledger(
    source: Path, dest: Path, expected_pin: Row, records: list[Row]
) -> tuple[Row, int]:
    """Re-clock historical downloaded data to B5's morning-action / evening-price schedule."""
    _copy_ledger(source, dest, records)
    ex_dates = {
        (row["instrument"], row["source_id"]): date.fromisoformat(
            json.loads(_verified_blob(dest, row))["ex_dividend_date"]
        )
        for row in records
        if row["record_kind"] == "distribution"
    }
    rebased = 0
    replay_records = []
    previous = "0" * 64
    with (dest / "observations.jsonl").open("wb") as stream:
        for row in records:
            kind = row["record_kind"]
            day = None
            target_time = _HIST_PRICE_TIME
            if kind == "price":
                day = date.fromisoformat(row["source_id"])
            elif kind == "action_coverage":
                day = date.fromisoformat(row["source_id"].rsplit(":", 1)[-1])
                target_time = FALLBACK_DECISION_TIME
            elif kind == "payable":
                payable_id = json.loads(_verified_blob(dest, row)).get("event_id", row["source_id"])
                day = ex_dates.get((row["instrument"], payable_id))
                target_time = FALLBACK_DECISION_TIME
            elif kind in {"distribution", "split"}:
                day = date.fromisoformat(json.loads(_verified_blob(dest, row))["effective_date"])
                target_time = FALLBACK_DECISION_TIME

            record = {key: value for key, value in row.items() if key != "record_sha256"}
            record["previous_record_sha256"] = previous
            if day is not None and record["published_at_utc"] is None:
                clock = max(
                    _eastern_stamp(day, nyse_close_time(day)),
                    _eastern_stamp(day, target_time),
                )
                if kind in _ACTION_RECORD_KINDS:
                    clock = _eastern_stamp(day, FALLBACK_DECISION_TIME)
                replay_clock = clock.astimezone(timezone.utc)
                if datetime.fromisoformat(record["observed_at_utc"]) > replay_clock:
                    record["observed_at_utc"] = replay_clock.isoformat()
                    rebased += 1
            previous = hashlib.sha256(_canonical(record)).hexdigest()
            record["record_sha256"] = previous
            stream.write(_canonical(record) + b"\n")
            replay_records.append(record)
    pin = ledger_pin(replay_records)
    verify_ledger(dest, expected_pin=pin)
    if rebased == 0 and pin != expected_pin:
        raise CaptureError("unchanged historical observation times must preserve the capture pin")
    return pin, rebased


def _market_sessions(records: list[Row]) -> tuple[date, ...]:
    """Return sorted NYSE trading dates present with both SPY and BIL raw prices."""
    by_symbol: dict[str, set[date]] = {ticker: set() for ticker in _SYMBOLS}
    for row in records:
        if row["record_kind"] == "price" and row["instrument"] in by_symbol:
            by_symbol[row["instrument"]].add(date.fromisoformat(row["source_id"]))
    common = sorted(by_symbol["SPY"] & by_symbol["BIL"])
    if not common:
        raise CaptureError("ledger contains no verified SPY/BIL price sessions")
    expected = nyse_sessions_between(common[0], common[-1])
    if tuple(common) != expected:
        raise CaptureError("verified SPY/BIL price sessions contain NYSE calendar gaps")
    return expected


def build_frozen_prefix_from_ledger(
    ledger_root: Path,
    pin: Row,
    *,
    prefix_end: date | None = None,
    trailing: bool = False,
) -> FrozenCalibrationPrefix:
    """Build and verify a 273-close SPY calibration prefix from a pinned Option A ledger."""
    records = verify_ledger(ledger_root, expected_pin=pin)
    sessions = _market_sessions(records)
    if len(sessions) < REQUIRED_PREFIX_CLOSES:
        raise CaptureError(
            f"frozen calibration prefix requires {REQUIRED_PREFIX_CLOSES} sessions, "
            f"found {len(sessions)}"
        )
    if prefix_end is not None:
        if prefix_end not in sessions:
            raise CaptureError(f"requested prefix_end {prefix_end} is not in verified ledger")
        end_idx = sessions.index(prefix_end)
    elif trailing:
        end_idx = len(sessions) - 1
    else:
        end_idx = REQUIRED_PREFIX_CLOSES - 1
    if end_idx < REQUIRED_PREFIX_CLOSES - 1:
        raise CaptureError(
            f"prefix_end {sessions[end_idx]} leaves fewer than {REQUIRED_PREFIX_CLOSES} sessions"
        )
    window = sessions[end_idx - REQUIRED_PREFIX_CLOSES + 1 : end_idx + 1]
    window_set = set(window)

    spy_prices: dict[date, float] = {}
    spy_divs: dict[date, Decimal] = {}
    spy_splits: dict[date, Decimal] = {}
    for row in records:
        if row["instrument"] != "SPY":
            continue
        if row["record_kind"] == "price":
            day = date.fromisoformat(row["source_id"])
            if day in window_set:
                payload = json.loads(_verified_blob(ledger_root, row))
                _, close = raw_massive_prices(payload, session_date=day)
                spy_prices[day] = close
        elif row["record_kind"] == "distribution":
            payload = json.loads(_verified_blob(ledger_root, row))
            ex_day = date.fromisoformat(payload["ex_dividend_date"])
            if ex_day in window_set:
                spy_divs[ex_day] = spy_divs.get(ex_day, Decimal(0)) + Decimal(
                    str(payload["cash_amount"])
                )
        elif row["record_kind"] == "split":
            payload = json.loads(_verified_blob(ledger_root, row))
            ex_day = date.fromisoformat(payload["execution_date"])
            if ex_day in window_set:
                ratio = Decimal(str(payload["split_to"])) / Decimal(str(payload["split_from"]))
                spy_splits[ex_day] = spy_splits.get(ex_day, Decimal(1)) * ratio

    returns: list[float] = []
    for prior_day, day in zip(window, window[1:]):
        prior_close = Decimal(str(spy_prices[prior_day]))
        close = Decimal(str(spy_prices[day]))
        ratio = spy_splits.get(day, Decimal(1))
        dividend = spy_divs.get(day, Decimal(0))
        returns.append(float((close * ratio + dividend) / prior_close - Decimal(1)))
    return build_frozen_prefix(window, returns)


def _clean_window(root: Path, records: list[Row], start: date, end: date) -> tuple[date, date]:
    """Select the newest distribution- and split-free subwindow inside [start, end]."""
    action_dates: set[date] = set()
    for row in records:
        if row["record_kind"] in {"distribution", "split"}:
            payload = json.loads(_verified_blob(root, row))
            stamp = payload.get("ex_dividend_date") or payload.get("execution_date")
            if stamp:
                action_dates.add(date.fromisoformat(stamp))
    days = nyse_sessions_between(start, end)
    clean: list[date] = []
    for day in reversed(days):
        if day in action_dates:
            if clean:
                break
        else:
            clean.append(day)
    if not clean:
        raise CaptureError("no distribution-free B5 smoke window in the requested dates")
    return clean[-1], clean[0]


def _summarize_study_result(result: Row) -> Row:
    """Extract quote-free summary metrics and ledger pins from run_study output."""
    return {
        "pair": result["pair"],
        "manifest_version": result["manifest_version"],
        "opening_wealth": result["opening_wealth"],
        "eval_start": result["eval_start"],
        "eval_end": result["eval_end"],
        "settlement_cutoff": result["settlement_cutoff"],
        "input_provenance": result["input_provenance"],
        "arms": {
            arm: {
                "scoring_mark": details["scoring_mark"],
                "settled_terminal_cash": details["settled_terminal_cash"],
                "settlement_day": details["settlement_day"],
                "unpaid_tax": details["unpaid_tax"],
                "metrics": details["metrics"],
            }
            for arm, details in result["arms"].items()
        },
    }


def _cli_replay(
    work: Path,
    source: Path,
    pin: Row,
    options: argparse.Namespace,
) -> tuple[Row, Row, int]:
    """Build prefixes, validate post-prefix sessions, and run a clean B5 smoke replay."""
    records = verify_ledger(source, expected_pin=pin)
    sessions = _market_sessions(records)
    source_pin = pin
    rebased = 0
    if options.mode == "capture-and-dry-run" or options.historical_market_clock:
        clock_ledger = work / "historical-market-ledger"
        pin, rebased = _historical_market_ledger(source, clock_ledger, source_pin, records)
        source = clock_ledger
        records = verify_ledger(source, expected_pin=pin)

    pilot_prefix = build_frozen_prefix_from_ledger(source, pin, trailing=False)
    trailing_prefix = build_frozen_prefix_from_ledger(source, pin, trailing=True)
    if options.frozen_prefix_out is not None:
        _refuse_tracked_prefix_path(options.frozen_prefix_out)
        write_json(
            options.frozen_prefix_out,
            {
                "sessions": [day.isoformat() for day in trailing_prefix.sessions],
                "returns": list(trailing_prefix.returns),
                "sha256": trailing_prefix.sha256,
            },
            strict=True,
        )

    first_after_prefix = (
        sessions[sessions.index(pilot_prefix.sessions[-1]) + 1]
        if len(sessions) > REQUIRED_PREFIX_CLOSES
        else None
    )
    if first_after_prefix is None:
        raise CaptureError(
            "smoke dry-run requires at least one scored session after the 273-close prefix"
        )
    eval_start = options.dry_run_start or first_after_prefix
    eval_end = options.dry_run_end or sessions[-1]
    clean_start, clean_end = _clean_window(source, records, eval_start, eval_end)
    settlement_cutoff = _eastern_stamp(clean_end, AMENDED_DECISION_TIME).isoformat()
    raw_result = b5_volatility_overlay.run_study(
        work / "clean",
        clean_start.isoformat(),
        clean_end.isoformat(),
        settlement_cutoff,
        ledger_root=source,
        pin=pin,
        frozen_prefix=pilot_prefix,
        opening_wealth=options.opening_wealth,
    )
    prefix_probe = {
        "required_closes": REQUIRED_PREFIX_CLOSES,
        "pilot_prefix": {
            "first_session": pilot_prefix.sessions[0].isoformat(),
            "last_session": pilot_prefix.sessions[-1].isoformat(),
            "close_count": len(pilot_prefix.sessions),
            "return_count": len(pilot_prefix.returns),
            "sha256": pilot_prefix.sha256,
        },
        "trailing_baseline_prefix": {
            "first_session": trailing_prefix.sessions[0].isoformat(),
            "last_session": trailing_prefix.sessions[-1].isoformat(),
            "close_count": len(trailing_prefix.sessions),
            "return_count": len(trailing_prefix.returns),
            "sha256": trailing_prefix.sha256,
        },
        "post_prefix_scored_sessions_available": len(sessions) - REQUIRED_PREFIX_CLOSES,
    }
    return _summarize_study_result(raw_result), prefix_probe, rebased


def build_parser() -> argparse.ArgumentParser:
    """Define the explicit verify, capture, and dry-run modes for B5 Option A."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("verify", "capture", "dry-run", "capture-and-dry-run"),
        required=True,
        help="verify providers, capture ledger rows, replay a clean smoke window, or both",
    )
    parser.add_argument(
        "--phase",
        choices=("full", "morning", "evening"),
        default="full",
        help="capture phase: full baseline, morning actions+fallback prices, or evening bars",
    )
    parser.add_argument("--start", type=_date, help="first NYSE session to verify or capture")
    parser.add_argument("--end", type=_date, help="last NYSE session to verify or capture")
    parser.add_argument(
        "--end-today",
        action="store_true",
        help="use the current America/New_York date as --end",
    )
    parser.add_argument(
        "--allow-pending-today",
        action="store_true",
        help="in evening phase, allow today's bar to remain pending for morning 09:00 ET fallback",
    )
    parser.add_argument("--ledger-root", type=Path, help="local Option A capture directory")
    parser.add_argument("--ledger-pin", type=Path, help="expected external pin JSON file")
    parser.add_argument("--dry-run-start", type=_date, help="override clean smoke window start")
    parser.add_argument("--dry-run-end", type=_date, help="override clean smoke window end")
    parser.add_argument(
        "--opening-wealth",
        type=float,
        default=10000.0,
        help="opening cash per arm in dry-run mode (default 10000.0)",
    )
    parser.add_argument(
        "--historical-market-clock",
        action="store_true",
        help="re-clock historical captured rows inside a temporary copy for dry-run",
    )
    parser.add_argument(
        "--frozen-prefix-out",
        type=Path,
        help="optional gitignored JSON path to write the trailing 273-close SPY prefix",
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="env file with key")
    parser.add_argument(
        "--out",
        type=Path,
        default=study_dir(__file__) / "_b5_volatility_overlay_option_a_pilot.json",
        help="summary JSON destination",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the requested Option A-B5 command without printing credentials."""
    options = build_parser().parse_args(argv)
    if options.end_today:
        if options.end is not None:
            raise CaptureError("pass either --end or --end-today, not both")
        options.end = datetime.now(EASTERN).date()

    need_network = options.mode != "dry-run"
    if need_network and (options.start is None or options.end is None):
        raise CaptureError(f"--mode {options.mode} requires --start and --end/--end-today")
    if (
        options.mode in ("capture", "dry-run", "capture-and-dry-run")
        and options.ledger_root is None
    ):
        raise CaptureError(f"--mode {options.mode} requires --ledger-root")

    secret = ""
    reconciliation = None
    observed_at = datetime.now(timezone.utc)
    pending_today = False

    if options.mode == "verify":
        secret = _read_secret(options.env_file)
        effective_end = _latest_nyse_session_on_or_before(options.start, options.end)
        client = MassiveBasicClient(secret)
        reconciliation = verify_option_a_window(
            client, start=options.start, end=effective_end, issuers=_B5_ISSUERS
        )
        pin = None
    else:
        pin_file = options.ledger_pin
        if pin_file is None and options.ledger_root is not None:
            candidate = _default_pin_path(options.ledger_root)
            if candidate.exists():
                pin_file = candidate
        expected_pin = _read_pin_payload(pin_file) if pin_file is not None else None

        if options.mode in ("capture", "capture-and-dry-run"):
            secret = _read_secret(options.env_file)
            client = MassiveBasicClient(secret)
            pin, reconciliation, observed_at, pending_today = _capture_b5(
                options.ledger_root,
                options.start,
                options.end,
                client,
                expected_pin,
                phase=options.phase,
                allow_pending_today=options.allow_pending_today,
            )
            pin_source = "captured"
        else:
            if expected_pin is None:
                raise CaptureError(
                    "--mode dry-run requires --ledger-pin or an existing sidecar pin"
                )
            pin = expected_pin
            pin_source = "external_pin"

    live_clean_window = None
    prefix_probe = None
    rebased = 0
    if options.mode in ("dry-run", "capture-and-dry-run"):
        with TemporaryDirectory(prefix="ggt-b5-pilot-") as work:
            live_clean_window, prefix_probe, rebased = _cli_replay(
                Path(work), options.ledger_root, pin, options
            )

    summary = _redact_secrets(
        {
            "study": "b5-volatility-overlay",
            "kind": "option_a_pilot",
            "ledger_pin": pin,
            "reconciliation": reconciliation,
            "calibration_prefix_probe": prefix_probe,
            "live_clean_window": live_clean_window,
            "provenance": {
                **binding(ROOT),
                "mode": options.mode,
                "phase": options.phase,
                "price_pending_today": pending_today,
                "pin_source": pin_source if options.mode != "verify" else None,
                "observed_at": observed_at.isoformat(),
                "historical_market_records_reclocked": rebased,
            },
        },
        [secret],
    )
    write_json(options.out, summary, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
