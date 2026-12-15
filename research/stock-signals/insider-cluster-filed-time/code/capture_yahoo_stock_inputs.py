"""Capture the registered insider study's Yahoo quotes and actions without retries."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urljoin, urlsplit

import pandas as pd

from ggTrader.utils.binding import binding
from ggTrader.utils.io import atomic_write_bytes, atomic_write_text, write_json
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)
START = "2014-12-01"
LAST = "2025-06-30"
END_EXCLUSIVE = "2025-07-01"
COVERAGE_SHA = "b55d151657d12ee13d0090b5c1fbc19fe9162f81030906b3e85a7bc655bff7af"
GAP_BASELINE_SHA = "8f61db5205936d06dabfae89053094053588604c8efe573c7b4b3fef6f2edfa8"
ACCESS_STATUS = frozenset({401, 403, 407, 429, 451, 999})
REQUEST_INTERVAL = 2.0
REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
MAX_REDIRECTS = 5
ACTION_COLUMNS = ("Dividends", "Stock Splits")


class ProviderSignal(BaseException):
    """Carry a sanitized provider outcome past yfinance's exception retry paths."""

    def __init__(
        self, status: str, host: str, http_status: int | None = None, *, stage: str = ""
    ) -> None:
        """Identify the issuing host without retaining URLs, headers or credentials."""
        super().__init__(status)
        self.details = {
            "status": status,
            "host": host,
            "http_status": http_status,
            "observed_utc": datetime.now(UTC).isoformat(),
        }
        if stage:
            self.details["stage"] = stage


class CaptureTransport:
    """Observe yfinance's native session and enforce the research capture limits."""

    def __init__(self, request: Callable[..., Any], folder: Path | None = None) -> None:
        self._request = request
        self.next_request = 0.0
        self.http_statuses: Counter[int] = Counter()
        self.folder = folder
        self.raw_files: dict[str, dict[str, Any]] = {}

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        """Check every response before yfinance can run its recovery logic."""
        follow = kwargs.pop("allow_redirects", True)
        for _ in range(MAX_REDIRECTS + 1):
            endpoint = urlsplit(url)
            host = endpoint.hostname or ""
            if method.upper() != "GET" or (
                endpoint.scheme != "https"
                or not host.endswith(".yahoo.com")
                or host.startswith(("consent.", "login.", "guce.", "captcha."))
            ):
                raise ProviderSignal("access_block", host)
            delay = self.next_request - monotonic()
            if delay > 0:
                sleep(delay)
            self.next_request = monotonic() + REQUEST_INTERVAL
            try:
                response = self._request(method, url, allow_redirects=False, **kwargs)
            except OSError as exc:
                raise ProviderSignal(type(exc).__name__, host) from None
            status = response.status_code
            self.http_statuses[status] += 1
            if status not in REDIRECT_STATUS or not follow or "Location" not in response.headers:
                return self._inspect(url, response)
            url = urljoin(response.url or url, response.headers["Location"])
            kwargs.pop("params", None)
        raise ProviderSignal("redirect_limit", host, status)

    def _inspect(self, url: str, response: Any) -> Any:
        endpoint = urlsplit(url)
        host = endpoint.hostname or ""
        status = response.status_code
        chart = endpoint.path.startswith("/v8/finance/chart/")
        stage = "session_token" if endpoint.path.endswith("/getcrumb") else ""
        if status in ACCESS_STATUS:
            raise ProviderSignal("access_block", host, status, stage=stage)
        # The bootstrap host can return an empty 404 response with an anonymous cookie.
        if status == 404 and host == "fc.yahoo.com" and response.cookies:
            return response
        if status >= 400:
            outcome = "not_found" if status == 404 and chart else "http_error"
            raise ProviderSignal(outcome, host, status, stage=stage)
        if "finance.yahoo.com" in host:
            content_type = response.headers.get("Content-Type", "").lower()
            body_start = response.content[:512].lower()
            if (
                "text/html" in content_type
                or "captcha" in content_type
                or body_start.startswith(b"too many requests")
                or b"verify you are human" in body_start
            ):
                raise ProviderSignal("access_block", host, status, stage=stage)
        if self.folder is not None and chart:
            params = parse_qs(urlsplit(response.url or url).query)
            if {"period1", "period2"} <= params.keys():
                # Store only dated chart payloads. Setup responses may carry session credentials.
                symbol = endpoint.path.rsplit("/", 1)[-1]
                raw_path = self.folder / f"{symbol}-chart.json"
                if not raw_path.exists():
                    atomic_write_bytes(raw_path, response.content)
                self.raw_files[symbol] = file_record(raw_path)
        return response


class MemoryCache:
    """Keep the library's anonymous session state in memory and out of existing caches."""

    def __init__(self, *, cookies: bool = False) -> None:
        """Select yfinance's cookie or timezone lookup convention."""
        self.cookies = cookies
        self.values: dict[str, Any] = {}

    def lookup(self, key: str) -> Any:
        """Read only values obtained by this public session."""
        value = self.values.get(key)
        return {"cookie": value} if self.cookies and value is not None else value

    def store(self, key: str, value: Any) -> None:
        """Retain an anonymous cookie or timezone without opening a file."""
        self.values[key] = value


def select_symbols(path: Path) -> tuple[list[str], dict[str, Any], int]:
    """Read and verify the pinned 146-entry coverage population."""
    proof = file_record(path)
    if proof["sha256"] != COVERAGE_SHA:
        raise ValueError("Coverage source fingerprint differs")
    coverage = json.loads(path.read_text(encoding="utf-8"))
    admitted = [row for row in coverage["events"] if row["disposition"] == "admitted"]
    if len(admitted) != 146:
        raise ValueError("The registered direct Yahoo check needs exactly 146 possible entries")
    return sorted({row["symbol"] for row in admitted}), proof, len(admitted)


def select_price_gaps(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select only missing Yahoo quotes with both independent CRSP closes."""
    proof = file_record(path)
    if proof["sha256"] != GAP_BASELINE_SHA:
        raise ValueError("Stock price gap baseline fingerprint differs")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    return [
        row
        for row in baseline["events"]
        if row["exclusion_reason"] == "yahoo_exact_open_missing" and row["both_linked_closes"]
    ], proof


def capture(
    folder: Path,
    manifest: dict[str, Any],
    fetch: Callable[[str], pd.DataFrame],
    statuses: Counter[int],
    raw_files: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Checkpoint every ticker and terminate the batch on a provider stop signal."""
    path = folder / "MANIFEST.json"
    for symbol in manifest["symbols"]:
        if symbol in manifest["records"]:
            continue
        try:
            frame = fetch(symbol)
        except ProviderSignal as exc:
            manifest["records"][symbol] = exc.details
            if exc.details["status"] != "not_found":
                manifest["status"] = "provider_stopped"
                manifest["stop"] = {"symbol": symbol, **exc.details}
        except Exception as exc:
            manifest["records"][symbol] = {"status": "ticker_error", "error": type(exc).__name__}
        else:
            if frame.empty:
                manifest["records"][symbol] = {"status": "empty"}
            else:
                target = folder / (symbol + ".csv")
                atomic_write_text(target, frame.to_csv(index_label="session"))
                manifest["records"][symbol] = {
                    "status": "captured",
                    "rows": len(frame),
                    "file": file_record(target),
                }
        if raw_files and symbol in raw_files:
            manifest["records"][symbol]["raw_response"] = raw_files[symbol]
        manifest["http_statuses"] = dict(sorted(statuses.items()))
        write_json(path, manifest)
        if manifest["status"] == "provider_stopped":
            return
    manifest["status"] = "completed"
    write_json(path, manifest)


def build_parser() -> argparse.ArgumentParser:
    """Require an explicit dated directory for the source capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new dated source directory")
    parser.add_argument(
        "--gap-baseline", type=Path, help="pinned price verification JSON for a targeted capture"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Fetch daily quotes and their embedded dividend and split actions once per ticker."""
    args = build_parser().parse_args(argv)
    import yfinance as yf  # noqa: PLC0415 - avoid provider initialization on --help
    from yfinance._http import new_session  # noqa: PLC0415

    symbols, coverage, entries = select_symbols(study_dir(__file__) / "_event_coverage.json")
    gap_baseline = None
    if args.gap_baseline is not None:
        gaps, gap_baseline = select_price_gaps(args.gap_baseline)
        symbols = sorted({row["symbol"] for row in gaps})
    folder = args.out
    folder.mkdir(exist_ok=True)
    path = folder / "MANIFEST.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["status"] != "capturing" or manifest["source_commit"] != binding(ROOT):
            raise ValueError("Capture already ended or its implementation changed")
        if manifest["symbols"] != symbols or manifest.get("gap_baseline") != gap_baseline:
            raise ValueError("Capture selection differs from the saved checkpoint")
    else:
        if any(folder.iterdir()):
            raise ValueError("A new capture needs an empty source directory")
        manifest = {
            "status": "capturing",
            "created_utc": datetime.now(UTC).isoformat(),
            "capture_start": START,
            "capture_end_inclusive": LAST,
            "protocol_dates": {"eval_start": "2015-01-02", "eval_end": "2024-12-31"},
            "coverage_record": coverage,
            "possible_entries": entries,
            "source": "Yahoo Finance via yfinance Ticker.history(auto_adjust=False, actions=True)",
            "yfinance_version": version("yfinance"),
            "source_commit": binding(ROOT),
            "symbols": symbols,
            "records": {},
            "http_statuses": {},
        }
        if gap_baseline is not None:
            manifest["gap_baseline"] = gap_baseline
        write_json(path, manifest)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    yf.config.debug.hide_exceptions = False
    yf.config.network.retries = 0
    with new_session() as session:
        session.trust_env = False
        transport = CaptureTransport(session.request, folder)
        manifest["transport"] = type(session).__module__
        write_json(path, manifest)
        _run_capture(yf, session, transport, folder, manifest)
    print(f"Yahoo stock input capture {manifest['status']}. Manifest at {path}.")
    return 0 if manifest["status"] == "completed" else 1


def _run_capture(
    yf: Any,
    session: Any,
    transport: CaptureTransport,
    folder: Path,
    manifest: dict[str, Any],
) -> None:
    """Capture through the native session with fresh anonymous caches."""
    with (
        patch.object(session, "request", transport.request),
        patch.object(yf.cache, "get_cookie_cache", return_value=MemoryCache(cookies=True)),
        patch.object(yf.cache, "get_tz_cache", return_value=MemoryCache()),
    ):

        def fetch(symbol: str) -> pd.DataFrame:
            """Read quotes and the chart response's exact dividend and split columns."""
            bars = yf.Ticker(symbol, session=session).history(
                start=START,
                end=END_EXCLUSIVE,
                interval="1d",
                auto_adjust=False,
                actions=True,
                repair=False,
                keepna=True,
                timeout=15,
            )
            if not bars.empty and not {
                "Open",
                "High",
                "Low",
                "Close",
                "Adj Close",
                *ACTION_COLUMNS,
            }.issubset(bars):
                raise ValueError("Yahoo omitted a required quote or action field")
            return bars

        statuses = transport.http_statuses
        statuses.update({int(key): value for key, value in manifest["http_statuses"].items()})
        capture(folder, manifest, fetch, statuses, transport.raw_files)


if __name__ == "__main__":
    raise SystemExit(main())
