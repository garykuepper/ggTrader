"""Verify, capture, and dry-run Option A (Massive Basic + State Street) inputs for B5."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dotenv import dotenv_values

from ggTrader.lab.etf_capture import (
    CaptureError,
    _read_action_coverage_from_records,
    _select_revision_from_records,
    _verified_blob,
    _verify_ledger,
    capture_raw,
    decision_available_at,
    ledger_pin,
    require_as_of,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS
from ggTrader.lab.etf_provider_contract import (
    massive_agg_session_date,
    normalize_massive_distribution,
    normalize_massive_split,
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
_HIST_PRICE_HOUR = 20
_HIST_PRICE_MINUTE = 15
_UNAUTOMATED_GATES = [
    "brokerage_cash_receipts",
    "state_street_ici_tax_classifications",
]


def _tracked_pilot_json() -> Path:
    """Return the checked-in Option A-B5 pilot summary file path."""
    return study_dir(__file__) / "_b5_volatility_overlay_option_a_pilot.json"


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
    """Load and validate an external Option A pin payload from disk."""
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise CaptureError(f"invalid external pin JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise CaptureError("invalid external pin payload")
    pin = payload["ledger_pin"] if "ledger_pin" in payload else payload
    if (
        not isinstance(pin, dict)
        or set(pin.keys()) != {"record_count", "final_record_sha256"}
        or type(pin.get("record_count")) is not int
        or pin["record_count"] < 0
        or not isinstance(pin.get("final_record_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", pin["final_record_sha256"])
    ):
        raise CaptureError("invalid external pin payload")
    return pin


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


def _git_checkout_root(path: Path) -> Path | None:
    """Locate the enclosing Git checkout root when path lives inside a repository or worktree."""
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _require_untracked_b5_path(path: Path, label: str) -> None:
    """Keep vendor-derived raw ledgers and return prefixes out of tracked directories."""
    resolved = path.resolve()
    checkout = _git_checkout_root(resolved)
    if checkout is None:
        return
    rel = resolved.relative_to(checkout)
    if len(rel.parts) >= 2 and rel.parts[0] == "data" and rel.parts[1] == "b5_option_a":
        return
    raise CaptureError(
        f"{label} contains vendor-derived market data and must live under "
        "data/b5_option_a/ or outside any git checkout"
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
    return {
        "bars": bars,
        "dividends": dividends,
        "splits": splits,
        "ssga": ssga,
        "ssga_bytes": wb_bytes,
        "ssga_workbook_sha256": hashlib.sha256(wb_bytes).hexdigest(),
    }


def _save_ssga_snapshot(root: Path, wb_bytes: bytes, sha256: str) -> None:
    """Retain the exact fetched State Street workbook bytes before touching the ledger."""
    issuer_dir = root / "issuer"
    issuer_dir.mkdir(parents=True, exist_ok=True)
    target = issuer_dir / f"ssga-{sha256[:12]}.xlsx"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
            raise CaptureError("existing SSGA workbook snapshot hash mismatch")
        return
    tmp = issuer_dir / f".ssga-{sha256[:12]}.tmp"
    tmp.write_bytes(wb_bytes)
    tmp.replace(target)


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
    report["ssga_workbook_sha256"] = inputs["ssga_workbook_sha256"]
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
    _save_ssga_snapshot(root, inputs["ssga_bytes"], inputs["ssga_workbook_sha256"])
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


def _recover_interrupted_pin(ledger_root: Path, expected_pin: Row) -> Row:
    """Verify and adopt an appended head strictly extending a pre-crash expected pin."""
    records = _verify_ledger(ledger_root)
    count = expected_pin.get("record_count")
    digest = expected_pin.get("final_record_sha256")
    if (
        type(count) is not int
        or count < 0
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise CaptureError("expected pin payload is invalid for recovery")
    if len(records) <= count:
        raise CaptureError("cannot recover pin: ledger has not advanced beyond expected_pin")
    if count == 0:
        if digest != ledger_pin([])["final_record_sha256"]:
            raise CaptureError("cannot recover pin: invalid zero-record prefix digest")
    elif records[count - 1]["record_sha256"] != digest:
        raise CaptureError("cannot recover pin: expected_pin is not a valid ledger prefix")
    return ledger_pin(records)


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


def _reclock_target(
    kind: str, row: Row, dest: Path, ex_dates: dict[tuple[str, str], date]
) -> tuple[date | None, time]:
    """Choose historical pilot simulation session and base Eastern clock per record kind."""
    hist_price = time(_HIST_PRICE_HOUR, _HIST_PRICE_MINUTE)
    if kind == "price":
        return date.fromisoformat(row["source_id"]), hist_price
    if kind == "action_coverage":
        return date.fromisoformat(row["source_id"].rsplit(":", 1)[-1]), FALLBACK_DECISION_TIME
    if kind == "payable":
        payable_id = json.loads(_verified_blob(dest, row)).get("event_id", row["source_id"])
        return ex_dates.get((row["instrument"], payable_id)), FALLBACK_DECISION_TIME
    if kind in {"distribution", "split"}:
        return (
            date.fromisoformat(json.loads(_verified_blob(dest, row))["effective_date"]),
            FALLBACK_DECISION_TIME,
        )
    return None, hist_price


def _historical_market_ledger(
    source: Path, dest: Path, expected_pin: Row, records: list[Row]
) -> tuple[Row, int]:
    """Re-clock historical rows while keeping revised records ordered and distinct."""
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
    rev_counts: dict[tuple[str, str, str, str], int] = {}
    last_reclock: dict[tuple[str, str, str, str], datetime] = {}
    with (dest / "observations.jsonl").open("wb") as stream:
        for row in records:
            kind = row["record_kind"]
            key = (row["instrument"], kind, row["source"], row["source_id"])
            rev_idx = rev_counts.get(key, 0)
            rev_counts[key] = rev_idx + 1
            day, base_time = _reclock_target(kind, row, dest, ex_dates)
            record = {key_name: val for key_name, val in row.items() if key_name != "record_sha256"}
            record["previous_record_sha256"] = previous
            if day is not None and record["published_at_utc"] is None:
                existing_obs = datetime.fromisoformat(record["observed_at_utc"])
                if rev_idx == 0:
                    clock = _eastern_stamp(day, base_time)
                    if kind == "price":
                        clock = max(_eastern_stamp(day, nyse_close_time(day)), clock)
                    replay_clock = clock.astimezone(timezone.utc)
                    target_clock = min(existing_obs, replay_clock)
                else:
                    # Keep later revisions distinct and ineligible at the initial session cutoff.
                    late_base = AMENDED_DECISION_TIME if kind == "price" else FALLBACK_DECISION_TIME
                    clock = _eastern_stamp(day, late_base) + timedelta(minutes=rev_idx)
                    prev_reclock = last_reclock.get(key)
                    if prev_reclock is not None:
                        clock = max(
                            clock.astimezone(timezone.utc), prev_reclock + timedelta(seconds=1)
                        )
                    replay_clock = clock.astimezone(timezone.utc)
                    target_clock = max(existing_obs, replay_clock)
                last_reclock[key] = target_clock
                if existing_obs != target_clock:
                    record["observed_at_utc"] = target_clock.isoformat()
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


def _market_sessions(records: list[Row], *, cutoff: datetime) -> tuple[date, ...]:
    """Return sorted NYSE trading dates with SPY and BIL prices eligible at cutoff."""
    by_symbol: dict[str, set[date]] = {ticker: set() for ticker in _SYMBOLS}
    for row in records:
        if (
            row["record_kind"] == "price"
            and row["instrument"] in by_symbol
            and decision_available_at(row, prospective=True) <= cutoff
        ):
            by_symbol[row["instrument"]].add(date.fromisoformat(row["source_id"]))
    common = sorted(by_symbol["SPY"] & by_symbol["BIL"])
    if not common:
        raise CaptureError("ledger contains no verified SPY/BIL price sessions")
    expected = nyse_sessions_between(common[0], common[-1])
    if tuple(common) != expected:
        raise CaptureError("verified SPY/BIL price sessions contain NYSE calendar gaps")
    return expected


def _spy_session_actions(
    ledger_root: Path,
    records: list[Row],
    by_sha: Mapping[str, Row],
    day: date,
    cutoff: datetime,
) -> tuple[Decimal, Decimal]:
    """Verify full pair action coverage at cutoff and return SPY split ratio and dividend."""
    coverage = _read_action_coverage_from_records(
        ledger_root,
        records,
        requested_start=day,
        requested_end=day,
        cutoff=cutoff,
        prefer_first=True,
        instruments=_SYMBOLS,
        prospective=True,
    )
    ratio = Decimal(1)
    dividend = Decimal(0)
    seen: set[tuple[str, str]] = set()
    for stream in coverage.streams:
        if stream.coverage["instrument"] != "SPY":
            continue
        for identity in stream.actions:
            record = by_sha[identity["record_sha256"]]
            require_as_of(record, cutoff, prospective=True)
            payload = json.loads(_verified_blob(ledger_root, record))
            ident = payload.get("event_id", record["source_id"])
            if (stream.stream, ident) in seen:
                raise CaptureError(f"duplicate {stream.stream} event ID in prefix: {ident}")
            seen.add((stream.stream, ident))
            if stream.stream == "split":
                ratio *= Decimal(str(normalize_massive_split(payload).ratio))
            else:
                dividend += Decimal(str(normalize_massive_distribution(payload).per_share))
    return ratio, dividend


def build_frozen_prefix_from_ledger(
    ledger_root: Path,
    pin: Row,
    *,
    as_of: datetime | None = None,
    prefix_end: date | None = None,
    trailing: bool = False,
) -> FrozenCalibrationPrefix:
    """Build and verify a 273-close SPY calibration prefix under causal cutoff and coverage."""
    if as_of is not None and as_of.utcoffset() is None:
        raise CaptureError("as_of freeze cutoff timestamp requires a timezone offset")
    cutoff = (datetime.now(timezone.utc) if as_of is None else as_of).astimezone(timezone.utc)
    records = verify_ledger(ledger_root, expected_pin=pin)
    sessions = _market_sessions(records, cutoff=cutoff)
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
    by_sha = {row["record_sha256"]: row for row in records}

    spy_closes: dict[date, Decimal] = {}
    ratios: dict[date, Decimal] = {}
    dividends: dict[date, Decimal] = {}
    for index, day in enumerate(window):
        close_utc = _eastern_stamp(day, nyse_close_time(day)).astimezone(timezone.utc)
        for ticker in _SYMBOLS:
            revision = _select_revision_from_records(
                records,
                instrument=ticker,
                source="massive",
                source_id=day.isoformat(),
                record_kind="price",
                cutoff=cutoff,
                prospective=True,
            )
            if decision_available_at(revision, prospective=True) < close_utc:
                raise CaptureError(f"{ticker} price evidence precedes the close on {day}")
            if ticker == "SPY":
                payload = json.loads(_verified_blob(ledger_root, revision))
                _, close = raw_massive_prices(payload, session_date=day)
                spy_closes[day] = Decimal(str(close))
        ratio, dividend = _spy_session_actions(ledger_root, records, by_sha, day, cutoff)
        if index > 0:
            ratios[day] = ratio
            dividends[day] = dividend

    returns = [
        float((spy_closes[day] * ratios[day] + dividends[day]) / spy_closes[prior] - Decimal(1))
        for prior, day in zip(window, window[1:])
    ]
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


def _summarize_study_result(result: Row, *, clock_mode: str) -> Row:
    """Extract quote-free summary metrics and ledger pins from run_study output."""
    return {
        "pair": result["pair"],
        "manifest_version": result["manifest_version"],
        "opening_wealth": result["opening_wealth"],
        "eval_start": result["eval_start"],
        "eval_end": result["eval_end"],
        "settlement_cutoff": result["settlement_cutoff"],
        "input_provenance": {**result["input_provenance"], "clock_mode": clock_mode},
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
    *,
    as_of: datetime,
) -> tuple[Row, Row, int, str]:
    """Build prefixes, validate post-prefix sessions, and run a clean B5 smoke replay."""
    records = verify_ledger(source, expected_pin=pin)
    source_pin = pin
    rebased = 0
    if options.historical_market_clock:
        clock_ledger = work / "historical-market-ledger"
        pin, rebased = _historical_market_ledger(source, clock_ledger, source_pin, records)
        source = clock_ledger
        records = verify_ledger(source, expected_pin=pin)
        clock_mode = "reclocked_historical_pilot"
    else:
        clock_mode = "live_captured_clocks"

    sessions = _market_sessions(records, cutoff=as_of)
    pilot_prefix = build_frozen_prefix_from_ledger(source, pin, as_of=as_of, trailing=False)
    trailing_prefix = build_frozen_prefix_from_ledger(source, pin, as_of=as_of, trailing=True)
    if options.frozen_prefix_out is not None:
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
        "as_of": as_of.isoformat(),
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
    return (
        _summarize_study_result(raw_result, clock_mode=clock_mode),
        prefix_probe,
        rebased,
        clock_mode,
    )


def _resolve_out_path(options: argparse.Namespace) -> Path:
    """Protect tracked pilot artifacts from non-pilot capture or verify overwrites."""
    tracked_pilot = _tracked_pilot_json()
    if options.out is not None:
        if options.out.resolve() == tracked_pilot.resolve() and options.mode in (
            "capture",
            "verify",
        ):
            raise CaptureError(
                "refusing to overwrite tracked Option A pilot summary from "
                f"--mode {options.mode}; pass a local --out path"
            )
        return options.out
    if options.mode == "capture-and-dry-run":
        return tracked_pilot
    if options.ledger_root is not None:
        return options.ledger_root.parent / f"{options.ledger_root.name}-{options.mode}.json"
    return ROOT / "data" / "b5_option_a" / f"b5-option-a-{options.mode}.json"


def _inside_dir(candidate: Path, directory: Path) -> bool:
    """Return whether resolved candidate path equals or sits inside directory."""
    resolved = candidate.resolve()
    parent = directory.resolve()
    return resolved == parent or parent in resolved.parents


def _resolve_pin_file(options: argparse.Namespace, out_path: Path) -> tuple[Path, Row | None]:
    """Validate pin path existence and non-collision before touching an existing ledger."""
    ledger_exists = (options.ledger_root / "observations.jsonl").exists()
    pin_file = options.ledger_pin or _default_pin_path(options.ledger_root)
    if out_path.resolve() == pin_file.resolve():
        raise CaptureError("--out must differ from the sidecar pin path")
    if _inside_dir(out_path, options.ledger_root):
        raise CaptureError("--out must not live inside --ledger-root")
    if options.frozen_prefix_out is not None:
        if options.frozen_prefix_out.resolve() in (pin_file.resolve(), out_path.resolve()):
            raise CaptureError(
                "--frozen-prefix-out must differ from --out and the sidecar pin path"
            )
        if _inside_dir(options.frozen_prefix_out, options.ledger_root):
            raise CaptureError("--frozen-prefix-out must not live inside --ledger-root")
    if options.ledger_pin is not None and not pin_file.exists():
        raise CaptureError(f"explicit --ledger-pin does not exist: {pin_file}")
    if ledger_exists and not pin_file.exists():
        raise CaptureError(
            "existing ledger requires an existing pin file; pass --ledger-pin or restore sidecar"
        )
    if not ledger_exists and pin_file.exists():
        raise CaptureError(f"pin file already exists for uninitialized ledger: {pin_file}")
    expected_pin = _read_pin_payload(pin_file) if pin_file.exists() else None
    if expected_pin is not None and options.recover_interrupted_pin:
        expected_pin = _recover_interrupted_pin(options.ledger_root, expected_pin)
    return pin_file, expected_pin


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
    parser.add_argument(
        "--recover-interrupted-pin",
        action="store_true",
        help="adopt a strictly extending ledger head after an append-before-pin-write crash",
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
        default=None,
        help="summary JSON destination (defaults outside git for capture/dry-run/verify)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the requested Option A-B5 command without printing credentials."""
    options = build_parser().parse_args(argv)
    if options.end_today:
        if options.end is not None:
            raise CaptureError("pass either --end or --end-today, not both")
        options.end = datetime.now(EASTERN).date()

    if options.historical_market_clock and options.phase != "full":
        raise CaptureError("--historical-market-clock is restricted to --phase full")
    if options.mode != "dry-run" and (options.start is None or options.end is None):
        raise CaptureError(f"--mode {options.mode} requires --start and --end/--end-today")
    if options.mode in ("capture", "dry-run", "capture-and-dry-run"):
        if options.ledger_root is None:
            raise CaptureError(f"--mode {options.mode} requires --ledger-root")
        _require_untracked_b5_path(options.ledger_root, "--ledger-root")
    if options.frozen_prefix_out is not None:
        _require_untracked_b5_path(options.frozen_prefix_out, "--frozen-prefix-out")
    out_path = _resolve_out_path(options)
    if options.ledger_root is not None:
        if _inside_dir(out_path, options.ledger_root):
            raise CaptureError("--out must not live inside --ledger-root")
        pin_candidate = options.ledger_pin or _default_pin_path(options.ledger_root)
        if out_path.resolve() == pin_candidate.resolve():
            raise CaptureError("--out must differ from the sidecar pin path")
        if options.frozen_prefix_out is not None and _inside_dir(
            options.frozen_prefix_out, options.ledger_root
        ):
            raise CaptureError("--frozen-prefix-out must not live inside --ledger-root")

    secret = ""
    reconciliation = None
    observed_at = datetime.now(timezone.utc)
    pending_today = False
    pin_source = None

    if options.mode == "verify":
        secret = _read_secret(options.env_file)
        effective_end = _latest_nyse_session_on_or_before(options.start, options.end)
        client = MassiveBasicClient(secret)
        reconciliation = verify_option_a_window(
            client, start=options.start, end=effective_end, issuers=_B5_ISSUERS
        )
        pin = None
    else:
        pin_file, expected_pin = _resolve_pin_file(options, out_path)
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
            write_json(
                pin_file,
                {"ledger_pin": pin, "updated_at": observed_at.isoformat()},
                strict=True,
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
    clock_mode = None
    if options.mode in ("dry-run", "capture-and-dry-run"):
        with TemporaryDirectory(prefix="ggt-b5-pilot-") as work:
            live_clean_window, prefix_probe, rebased, clock_mode = _cli_replay(
                Path(work), options.ledger_root, pin, options, as_of=observed_at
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
                "clock_mode": clock_mode,
                "price_pending_today": pending_today,
                "pin_source": pin_source,
                "observed_at": observed_at.isoformat(),
                "historical_market_records_reclocked": rebased,
                "unautomated_settlement_gates": _UNAUTOMATED_GATES,
            },
        },
        [secret],
    )
    write_json(out_path, summary, strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
