"""Fetch, reconcile, and capture the Massive Basic and issuer inputs for C8 Option A."""

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from fcntl import LOCK_EX, flock
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO, Protocol
from urllib.error import HTTPError
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

from pandas_market_calendars import get_calendar

from ggTrader.lab.etf_capture import (
    ACTION_STREAMS,
    CaptureError,
    _utc,
    _verify_ledger,
    capture_raw,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS, _C8_ISSUERS
from ggTrader.lab.etf_provider_contract import (
    _positive_number,
    _provider_date,
    massive_agg_session_date,
    normalize_massive_distribution,
    normalize_massive_split,
    parse_proshares_sso_distributions_json,
    parse_proshares_sso_splits_csv,
    parse_ssga_distributions_xlsx,
    parse_ssga_spy_distributions_xlsx,
    raw_massive_prices,
)

_MASSIVE_ORIGIN = "https://api.massive.com"
_SSGA_WORKBOOK = (
    "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
    "spdr-etf-historical-distributions.xlsx"
)
_PROSHARES_DISTRIBUTIONS = "https://www.proshares.com/api/distributionsummary/"
_PROSHARES_SPLITS = "https://accounts.profunds.com/etfdata/etf_splits.csv"
_TIMEOUT = 30.0
_DEFAULT_USER_AGENT = "Mozilla/5.0 ggTrader-c8-option-a/1.0"
_MIN_BASIC_INTERVAL = 12.0
_RETRY_BACKOFF = 15.0
_DIVIDEND_ABS_TOLERANCE = 1e-6

Row = dict[str, Any]
TickerRows = dict[str, Sequence[Row]]
CaptureIdentity = tuple[str, str, str, str]
CaptureRows = dict[CaptureIdentity, bytes]


class _UrlOpen(Protocol):
    """Open an HTTP request as a readable context manager."""

    def __call__(self, request: Request, *, timeout: float) -> AbstractContextManager[BinaryIO]:
        """Open the supplied request with a network timeout."""
        ...


def _retry_delay(error: HTTPError) -> float:
    """Read a numeric Retry-After header with a fallback for missing or invalid values."""
    header = error.headers.get("Retry-After", "") if error.headers is not None else ""
    try:
        delay = float(header)
    except ValueError:
        return _RETRY_BACKOFF
    return delay if math.isfinite(delay) and delay >= 0 else _RETRY_BACKOFF


class MassiveBasicClient:
    """Fetch Massive pages serially within one client's Basic request budget."""

    def __init__(
        self,
        api_key: str,
        *,
        min_interval_s: float = 13.0,
        max_retries: int = 4,
        urlopen_fn: _UrlOpen = urlopen,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure request spacing, retry count and injectable HTTP and clock functions."""
        if not api_key.strip() or "\r" in api_key or "\n" in api_key:
            raise CaptureError("Massive API key is missing or invalid")
        if not math.isfinite(min_interval_s) or min_interval_s < 0 or max_retries < 0:
            raise CaptureError("invalid Massive request spacing or retry count")
        self._api_key = api_key
        self._interval = max(_MIN_BASIC_INTERVAL, min_interval_s)
        self._max_retries = max_retries
        self._urlopen = urlopen_fn
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._next_request_at = float("-inf")
        self._request_lock = Lock()

    def _fetch_page(self, url: str) -> Row:
        """Read one page, spacing all attempts and retrying only rate limits."""
        request = Request(url)
        # urllib omits unredirected headers when following a redirect.
        request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
        with self._request_lock:
            retries = 0
            while True:
                wait = self._next_request_at - self._monotonic()
                if wait > 0:
                    self._sleep(wait)
                self._next_request_at = self._monotonic() + self._interval
                try:
                    with self._urlopen(request, timeout=_TIMEOUT) as response:
                        page = json.load(response)
                except HTTPError as exc:
                    if exc.code != 429:
                        raise
                    self._next_request_at = max(
                        self._next_request_at, self._monotonic() + _retry_delay(exc)
                    )
                    exc.close()
                    if retries >= self._max_retries:
                        raise
                    retries += 1
                    continue
                except (UnicodeError, json.JSONDecodeError) as exc:
                    raise CaptureError("invalid Massive response JSON") from exc
                break

        if not isinstance(page, dict) or page.get("status", "OK") not in ("OK", "DELAYED"):
            raise CaptureError("Massive returned an invalid or unsuccessful response")
        return page

    def _rows(self, path: str, *, raw_bars: bool = False) -> list[Row]:
        """Collect result pages while keeping authentication on the Massive origin."""
        url = _MASSIVE_ORIGIN + path
        visited = set()
        rows = []
        while True:
            if url in visited:
                raise CaptureError("Massive pagination repeated a URL")
            visited.add(url)
            page = self._fetch_page(url)
            if raw_bars and page.get("adjusted") is not False:
                raise CaptureError("Massive daily aggregates must attest adjusted=false")
            # Successful empty reference responses may omit results altogether.
            results = page.get("results", [] if "status" in page else None)
            if not isinstance(results, list) or any(not isinstance(row, dict) for row in results):
                raise CaptureError("invalid Massive results")
            if raw_bars:
                if any(row.get("adjusted", False) is not False for row in results):
                    raise CaptureError("Massive daily aggregate row disagrees with adjusted=false")
                results = [{**row, "adjusted": False} for row in results]
            rows.extend(results)
            next_url = page.get("next_url")
            if next_url is None:
                return rows
            if not isinstance(next_url, str) or not next_url.strip():
                raise CaptureError("invalid Massive pagination URL")
            try:
                url = urljoin(url, next_url)
                target = urlsplit(url)
            except ValueError as exc:
                raise CaptureError("invalid Massive pagination URL") from exc
            if (
                (target.scheme, target.netloc) != ("https", "api.massive.com")
                or target.fragment
                or any(
                    key.lower() == "apikey"
                    for key, _ in parse_qsl(target.query, keep_blank_values=True)
                )
            ):
                raise CaptureError("Massive pagination URL must use the API origin without a key")

    def fetch_daily_bars(self, ticker: str, start: date, end: date) -> list[Row]:
        """Fetch split-unadjusted daily aggregates within the inclusive date range."""
        if start > end:
            raise CaptureError("Option A start date must not follow end date")
        path = f"/v2/aggs/ticker/{quote(ticker, safe='')}/range/1/day/{start}/{end}"
        return self._rows(f"{path}?adjusted=false&sort=asc&limit=5000", raw_bars=True)

    def fetch_dividends(
        self, ticker: str, *, ex_date_gte: date | None = None, ex_date_lte: date | None = None
    ) -> list[Row]:
        """Fetch nominal cash amounts and payable dates, optionally restricting ex-dates."""
        query = {"ticker": ticker, "sort": "ex_dividend_date", "order": "asc", "limit": "1000"}
        if ex_date_gte is not None:
            query["ex_dividend_date.gte"] = ex_date_gte.isoformat()
        if ex_date_lte is not None:
            query["ex_dividend_date.lte"] = ex_date_lte.isoformat()
        return self._rows(f"/v3/reference/dividends?{urlencode(query)}")

    def fetch_splits(self, ticker: str) -> list[Row]:
        """Fetch the split history available for the ticker."""
        query = urlencode(
            {"ticker": ticker, "sort": "execution_date", "order": "asc", "limit": 1000}
        )
        return self._rows(f"/v3/reference/splits?{query}")


def _fetch_public(url: str, urlopen_fn: _UrlOpen) -> bytes:
    """Fetch public issuer evidence independently of Massive authentication."""
    request = Request(url, headers={"User-Agent": _DEFAULT_USER_AGENT})
    with urlopen_fn(request, timeout=_TIMEOUT) as response:
        return response.read()


def fetch_ssga_workbook(*, urlopen_fn: _UrlOpen = urlopen) -> bytes:
    """Fetch State Street's historical ETF distributions workbook."""
    return _fetch_public(_SSGA_WORKBOOK, urlopen_fn)


def fetch_proshares_distributions(year: int, *, urlopen_fn: _UrlOpen = urlopen) -> bytes:
    """Fetch the ProShares distribution summary for SSO in one calendar year."""
    query = urlencode({"fund": "SSO", "year": year})
    return _fetch_public(f"{_PROSHARES_DISTRIBUTIONS}?{query}", urlopen_fn)


def fetch_proshares_splits(*, urlopen_fn: _UrlOpen = urlopen) -> bytes:
    """Fetch the public ProShares split history CSV."""
    return _fetch_public(_PROSHARES_SPLITS, urlopen_fn)


def _sessions(start: date, end: date) -> set[date]:
    """Return all scheduled NYSE sessions within the inclusive window."""
    if start > end:
        raise CaptureError("Option A start date must not follow end date")
    return {stamp.date() for stamp in get_calendar("NYSE").valid_days(start, end)}


def _check_prices(rows: Sequence[Row]) -> tuple[dict[date, Row], list[str]]:
    """Index raw price rows and collect invalid or duplicate observations."""
    bars: dict[date, Row] = {}
    errors = []
    for index, row in enumerate(rows):
        try:
            day = massive_agg_session_date(row)
        except CaptureError as exc:
            errors.append(f"row {index}: {exc}")
            continue
        if day in bars:
            errors.append(f"{day}: duplicate daily aggregate")
            continue
        normalized = {"session_date": day.isoformat(), "price_basis": "raw", **row}
        try:
            raw_massive_prices(normalized, session_date=day)
        except CaptureError as exc:
            errors.append(f"{day}: {exc}")
        bars[day] = normalized
    return bars, errors


def _issuer_split_ratios(rows: Sequence[Row]) -> dict[date, float]:
    """Index unique issuer splits and retain later dates for dividend adjustments."""
    ratios = {}
    for row in rows:
        day = _provider_date(row.get("execution_date"), "issuer split execution date")
        if day in ratios:
            raise CaptureError(f"duplicate ProShares split on {day}")
        ratios[day] = _positive_number(row.get("ratio"), "issuer split ratio")
    return ratios


def _split_mismatches(
    rows: Sequence[Row], issuer: dict[date, float], sessions: set[date], start: date, end: date
) -> list[Row]:
    """Compare split dates and ratios and reject duplicate or off-calendar actions."""
    massive: dict[date, list[float]] = defaultdict(list)
    for row in rows:
        day = _provider_date(row.get("execution_date"), "split execution date")
        if start <= day <= end:
            split = normalize_massive_split(row)
            massive[day].append(split.ratio)
    days = massive.keys() | {day for day in issuer if start <= day <= end}
    return [
        {"execution_date": day.isoformat(), "massive": massive.get(day), "issuer": issuer.get(day)}
        for day in sorted(days)
        if day not in sessions or massive.get(day) != [issuer.get(day)]
    ]


def _dividend_mismatches(
    rows: Sequence[Row],
    issuer_rows: Sequence[Row],
    issuer_splits: dict[date, float],
    sessions: set[date],
    start: date,
    end: date,
) -> list[Row]:
    """Compare gross cash and payable dates, allowing the issuer's later split adjustments."""
    massive: dict[date, list[tuple[float, date]]] = defaultdict(list)
    for row in rows:
        day = _provider_date(row.get("ex_dividend_date"), "ex-dividend date")
        if start <= day <= end:
            distribution = normalize_massive_distribution(row)
            massive[day].append((distribution.per_share, distribution.payable_date))

    issuer: dict[date, list[tuple[float, date]]] = defaultdict(list)
    for row in issuer_rows:
        day = _provider_date(row.get("ex_date"), "issuer ex-dividend date")
        if start <= day <= end:
            values = [row.get(field, 0) for field in ("dividend", "stcg", "ltcg")]
            if any(
                type(value) not in (float, int) or not math.isfinite(value) or value < 0
                for value in values
            ):
                raise CaptureError(f"invalid issuer distribution amount on {day}")
            amount = math.fsum(values)
            if amount:
                payable = _provider_date(row.get("pay_date"), "issuer payable date")
                issuer[day].append((amount, payable))

    mismatches = []
    for day in sorted(massive.keys() | issuer.keys()):
        vendor_terms, issuer_terms = massive.get(day, []), issuer.get(day, [])
        vendor = math.fsum(amount for amount, _ in vendor_terms)
        published = math.fsum(amount for amount, _ in issuer_terms)
        factor = math.prod(ratio for split_day, ratio in issuer_splits.items() if split_day > day)
        vendor_payable = sorted({pay.isoformat() for _, pay in vendor_terms})
        issuer_payable = sorted({pay.isoformat() for _, pay in issuer_terms})
        expected_issuer = vendor / factor if factor != 1.0 else vendor
        amount_matches = math.isclose(
            published, expected_issuer, rel_tol=0, abs_tol=_DIVIDEND_ABS_TOLERANCE
        )
        if (
            day not in sessions
            or not vendor_terms
            or not issuer_terms
            or vendor_payable != issuer_payable
            or not amount_matches
        ):
            mismatches.append(
                {
                    "ex_date": day.isoformat(),
                    "massive": vendor,
                    "issuer": published,
                    "split_factor": factor,
                    "massive_pay_dates": vendor_payable,
                    "issuer_pay_dates": issuer_payable,
                }
            )
    return mismatches


_UNSET: Any = object()


def _resolve_issuers(issuers: Mapping[str, str]) -> tuple[str, ...]:
    """Validate that an issuer mapping matches an approved ETF pair."""
    if issuers not in (_C8_ISSUERS, _B5_ISSUERS):
        raise CaptureError("Option A client requires the approved C8 or B5 issuer mapping")
    return tuple(issuers)


def _require_ticker_rows(mapping: Mapping[str, Any], tickers: tuple[str, ...], label: str) -> None:
    """Require all expected ticker keys in a caller mapping before lookup."""
    missing = [ticker for ticker in tickers if ticker not in mapping]
    if missing:
        raise CaptureError(f"missing {label} inputs for {', '.join(missing)}")


def _resolve_reconcile_inputs(  # noqa: PLR0913
    tickers: tuple[str, ...],
    issuers: Mapping[str, str],
    dividends_by_ticker: TickerRows,
    splits_by_ticker: TickerRows,
    ssga_distributions: Sequence[Row],
    proshares_distributions: Sequence[Row],
    proshares_splits: Sequence[Row],
    issuer_distributions: TickerRows | None,
    issuer_splits_by_ticker: TickerRows | None,
) -> tuple[TickerRows, dict[str, dict[date, float]]]:
    """Validate and normalize per-ticker issuer distributions and split maps."""
    if issuer_distributions is None:
        if issuers != _C8_ISSUERS or (
            ssga_distributions is _UNSET or proshares_distributions is _UNSET
        ):
            raise CaptureError("Option A reconciliation requires issuer_distributions")
        distributions_by_ticker: TickerRows = {
            "SPY": ssga_distributions,
            "SSO": proshares_distributions,
        }
    else:
        distributions_by_ticker = issuer_distributions
    _require_ticker_rows(dividends_by_ticker, tickers, "dividend")
    _require_ticker_rows(splits_by_ticker, tickers, "split")
    _require_ticker_rows(distributions_by_ticker, tickers, "issuer distribution")

    if issuer_splits_by_ticker is not None:
        splits_lookup = {
            ticker: _issuer_split_ratios(issuer_splits_by_ticker.get(ticker, ()))
            for ticker in tickers
        }
    elif issuers == _C8_ISSUERS:
        if proshares_splits is _UNSET:
            raise CaptureError("Option A C8 reconciliation requires proshares_splits")
        proshares_ratios = _issuer_split_ratios(proshares_splits)
        splits_lookup = {
            ticker: (proshares_ratios if ticker == "SSO" else {}) for ticker in tickers
        }
    else:
        splits_lookup = {ticker: {} for ticker in tickers}
    return distributions_by_ticker, splits_lookup


def reconcile_option_a_window(  # noqa: PLR0913
    *,
    start: date,
    end: date,
    bars_by_ticker: TickerRows,
    dividends_by_ticker: TickerRows,
    splits_by_ticker: TickerRows,
    ssga_distributions: Sequence[Row] = _UNSET,
    proshares_distributions: Sequence[Row] = _UNSET,
    proshares_splits: Sequence[Row] = _UNSET,
    issuer_distributions: TickerRows | None = None,
    issuer_splits_by_ticker: TickerRows | None = None,
    issuers: Mapping[str, str] = _C8_ISSUERS,
    strict: bool = True,
) -> Row:
    """Check dated raw prices and reconcile both action streams against issuer evidence."""
    tickers = _resolve_issuers(issuers)
    sessions = _sessions(start, end)
    distributions_by_ticker, splits_lookup = _resolve_reconcile_inputs(
        tickers,
        issuers,
        dividends_by_ticker,
        splits_by_ticker,
        ssga_distributions,
        proshares_distributions,
        proshares_splits,
        issuer_distributions,
        issuer_splits_by_ticker,
    )

    missing_days, extra_days, price_errors = {}, {}, {}
    split_mismatches, dividend_mismatches = {}, {}

    for ticker in tickers:
        prices, errors = _check_prices(bars_by_ticker.get(ticker, ()))
        missing_days[ticker] = sorted(day.isoformat() for day in sessions - prices.keys())
        extra_days[ticker] = sorted(day.isoformat() for day in prices.keys() - sessions)
        price_errors[ticker] = errors
        ratios = splits_lookup[ticker]
        splits = _split_mismatches(splits_by_ticker[ticker], ratios, sessions, start, end)
        dividends = _dividend_mismatches(
            dividends_by_ticker[ticker],
            distributions_by_ticker[ticker],
            ratios,
            sessions,
            start,
            end,
        )
        if splits:
            split_mismatches[ticker] = splits
        if dividends:
            dividend_mismatches[ticker] = dividends

    checks = {
        "missing_days": missing_days,
        "extra_days": extra_days,
        "price_errors": price_errors,
        "split_mismatches": split_mismatches,
        "dividend_mismatches": dividend_mismatches,
    }
    failures = [name for name, findings in checks.items() if any(findings.values())]
    if failures and strict:
        raise CaptureError(f"Option A reconciliation failed: {', '.join(failures)}")
    return {
        "ok": not failures,
        "aligned": not any((*missing_days.values(), *extra_days.values())),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "calendar_days": len(sessions),
        **checks,
    }


def verify_option_a_window(
    client: MassiveBasicClient,
    *,
    start: date,
    end: date,
    issuers: Mapping[str, str] = _C8_ISSUERS,
    strict: bool = True,
    urlopen_fn: _UrlOpen = urlopen,
) -> Row:
    """Fetch the Option A sources once and report reconciliation for the requested window."""
    tickers = _resolve_issuers(issuers)
    bars = {ticker: client.fetch_daily_bars(ticker, start, end) for ticker in tickers}
    dividends = {
        ticker: client.fetch_dividends(ticker, ex_date_gte=start, ex_date_lte=end)
        for ticker in tickers
    }
    splits = {ticker: client.fetch_splits(ticker) for ticker in tickers}
    workbook = fetch_ssga_workbook(urlopen_fn=urlopen_fn)
    if issuers == _C8_ISSUERS:
        return reconcile_option_a_window(
            start=start,
            end=end,
            bars_by_ticker=bars,
            dividends_by_ticker=dividends,
            splits_by_ticker=splits,
            ssga_distributions=parse_ssga_spy_distributions_xlsx(workbook),
            proshares_distributions=[
                row
                for year in range(start.year, end.year + 1)
                for row in parse_proshares_sso_distributions_json(
                    fetch_proshares_distributions(year, urlopen_fn=urlopen_fn)
                )
            ],
            proshares_splits=parse_proshares_sso_splits_csv(
                fetch_proshares_splits(urlopen_fn=urlopen_fn)
            ),
            issuers=issuers,
            strict=strict,
        )
    return reconcile_option_a_window(
        start=start,
        end=end,
        bars_by_ticker=bars,
        dividends_by_ticker=dividends,
        splits_by_ticker=splits,
        issuer_distributions={
            ticker: parse_ssga_distributions_xlsx(workbook, symbol=ticker, start=start, end=end)
            for ticker in tickers
        },
        issuer_splits_by_ticker={ticker: () for ticker in tickers},
        issuers=issuers,
        strict=strict,
    )


def _action_rows(
    rows: Sequence[Row], stream: str, sessions: set[date], start: date, end: date
) -> Iterator[tuple[date, str, Row]]:
    """Prepare in-window action rows with the fields required by ledger coverage."""
    field = "execution_date" if stream == "split" else "ex_dividend_date"
    for row in rows:
        day = _provider_date(row.get(field), field)
        if not start <= day <= end:
            continue
        if day not in sessions:
            raise CaptureError(f"Massive {stream} on non-session date {day}")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident or ident != ident.strip():
            raise CaptureError(f"Massive {stream} requires a stable event ID")
        if stream == "split":
            terms = {"ratio": normalize_massive_split(row).ratio}
        else:
            terms = {
                "amount": normalize_massive_distribution(row).per_share,
                "tax_character": "unknown",
            }
        yield day, ident, {**row, **terms, "effective_date": day.isoformat(), "event_id": ident}


def _store_row(batch: CaptureRows, identity: CaptureIdentity, row: Row) -> None:
    """Prepare exact bytes before appending and reject ambiguous source identities."""
    if identity in batch:
        raise CaptureError(f"duplicate capture identity: {identity}")
    try:
        batch[identity] = json.dumps(
            row, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"capture row must contain valid JSON: {identity}") from exc


def _store_payable(
    batch: CaptureRows,
    record: Row,
    distributions: dict[tuple[str, str], Row],
    *,
    issuers: Mapping[str, str] = _C8_ISSUERS,
) -> None:
    """Bind issuer payable dates to the exact Massive economic event."""
    ticker, source, source_id, row = (
        record.get(field) for field in ("instrument", "source", "source_id", "row")
    )
    if (
        ticker not in issuers
        or source != issuers[ticker]
        or not isinstance(source_id, str)
        or not source_id.strip()
        or not isinstance(row, dict)
    ):
        raise CaptureError("invalid issuer payable record")
    ident = row.get("event_id")
    if not isinstance(ident, str) or (ticker, ident) not in distributions:
        raise CaptureError("issuer payable date requires a matching Massive distribution")
    if row.get("pay_date") != distributions[ticker, ident]["pay_date"]:
        raise CaptureError("provider and issuer payable dates disagree")
    _store_row(batch, (ticker, "payable", source, source_id), row)


def _issuer_payables(
    issuer_distributions: TickerRows,
    distributions: dict[tuple[str, str], Row],
    *,
    issuers: Mapping[str, str] = _C8_ISSUERS,
) -> Iterator[Row]:
    """Select issuer payable rows by ex-date and attach Massive's event identities."""
    for (ticker, ident), action in distributions.items():
        matches = [
            row
            for row in issuer_distributions.get(ticker, ())
            if row.get("ex_date") == action["effective_date"]
        ]
        if not matches:
            continue
        if len({row.get("pay_date") for row in matches}) != 1:
            raise CaptureError("ambiguous issuer payable dates for Massive distribution")
        yield {
            "instrument": ticker,
            "source": issuers[ticker],
            "source_id": ident,
            "row": {"event_id": ident, "pay_date": matches[0].get("pay_date")},
        }


@contextmanager
def _capture_lock(root: Path) -> Iterator[None]:
    """Serialize Option A capture writers from pin verification through append."""
    root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(descriptor, LOCK_EX)
        yield
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class _CaptureScope:
    """Validated date bounds and NYSE sessions for price and action capture."""

    start: date
    action_end: date
    price_sessions: set[date]
    action_sessions: set[date]
    issuers: Mapping[str, str]


def _store_ticker(
    batch: CaptureRows,
    ticker: str,
    scope: _CaptureScope,
    *,
    bars: dict[str, Sequence[Row]],
    issuer_splits: Sequence[Row] | None,
    distributions: dict[tuple[str, str], Row],
) -> None:
    """Prepare prices, actions and complete per-session coverage for one ticker."""
    prices, errors = _check_prices(bars["price"])
    if errors:
        raise CaptureError(f"invalid {ticker} prices: {', '.join(errors)}")
    if prices.keys() != scope.price_sessions:
        raise CaptureError(f"{ticker} prices do not match the NYSE sessions")
    if (issuer_splits is not None or scope.issuers == _B5_ISSUERS) and _split_mismatches(
        bars["split"],
        _issuer_split_ratios(issuer_splits) if (ticker == "SSO" and issuer_splits) else {},
        scope.action_sessions,
        scope.start,
        scope.action_end,
    ):
        raise CaptureError(f"Massive and issuer splits disagree for {ticker}")
    for day in sorted(scope.price_sessions):
        _store_row(batch, (ticker, "price", "massive", day.isoformat()), prices[day])
    for stream in ACTION_STREAMS:
        events: dict[date, list[str]] = defaultdict(list)
        for day, ident, row in _action_rows(
            bars[stream], stream, scope.action_sessions, scope.start, scope.action_end
        ):
            _store_row(batch, (ticker, stream, "massive", ident), row)
            events[day].append(ident)
            if stream == "distribution":
                distributions[ticker, ident] = row
        for day in sorted(scope.action_sessions):
            session = day.isoformat()
            _store_row(
                batch,
                (ticker, "action_coverage", "massive", f"{stream}:{session}"),
                {
                    "stream": stream,
                    "start_date": session,
                    "end_date": session,
                    "events": sorted(events[day]),
                    "complete": True,
                },
            )


def _append_capture(
    ledger_root: Path, batch: CaptureRows, observed_at: datetime, expected_pin: Row | None
) -> tuple[Row, int]:
    """Append only changed payloads, then verify the resulting count and head."""
    with _capture_lock(ledger_root):
        records = (
            _verify_ledger(ledger_root)
            if expected_pin is None
            else verify_ledger(ledger_root, expected_pin=expected_pin)
        )
        latest = {
            (row["instrument"], row["record_kind"], row["source"], row["source_id"]): row
            for row in records
        }
        pending = []
        for identity, raw in batch.items():
            previous = latest.get(identity)
            if previous is not None:
                if previous["raw_sha256"] == hashlib.sha256(raw).hexdigest():
                    continue
                if observed_at <= datetime.fromisoformat(previous["observed_at_utc"]):
                    raise CaptureError(
                        f"changed capture row requires a later observation: {identity}"
                    )
            pending.append((identity, raw))
        for (ticker, kind, source, ident), raw in pending:
            records.append(
                capture_raw(
                    ledger_root,
                    instrument=ticker,
                    record_kind=kind,
                    source=source,
                    source_id=ident,
                    observed_at=observed_at,
                    raw=raw,
                )
            )
        pin = ledger_pin(records)
        if pending:
            verify_ledger(ledger_root, expected_pin=pin)
    return pin, len(pending)


def capture_option_a_window(  # noqa: PLR0913
    ledger_root: Path,
    *,
    start: date,
    end: date,
    action_end: date | None = None,
    bars_by_ticker: TickerRows,
    dividends_by_ticker: TickerRows,
    splits_by_ticker: TickerRows,
    observed_at: datetime,
    expected_pin: Row | None = None,
    extra_issuer_records: Sequence[Row] = (),
    issuer_distributions: TickerRows | None = None,
    issuer_splits: Sequence[Row] | None = None,
    issuers: Mapping[str, str] = _C8_ISSUERS,
) -> Row:
    """Append raw prices, actions, and dated coverage while keeping a verified ledger pin.

    The caller supplies the actual observation time and both complete Massive action streams.
    Issuer distributions may supplement payable dates and issuer splits may cross-check ratios.
    """
    tickers = _resolve_issuers(issuers)
    effective_action_end = end if action_end is None else action_end
    if effective_action_end < end:
        raise CaptureError("Option A action end date must not precede price end date")
    observed_at = _utc(observed_at)
    price_sessions = _sessions(start, end)
    action_sessions = _sessions(start, effective_action_end)
    if issuers == _B5_ISSUERS:
        if issuer_distributions is None:
            raise CaptureError("Option A B5 capture requires issuer_distributions")
        _require_ticker_rows(dividends_by_ticker, tickers, "dividend")
        _require_ticker_rows(splits_by_ticker, tickers, "split")
        _require_ticker_rows(issuer_distributions, tickers, "issuer distribution")
        for ticker in tickers:
            if _dividend_mismatches(
                dividends_by_ticker[ticker],
                issuer_distributions[ticker],
                {},
                action_sessions,
                start,
                effective_action_end,
            ):
                raise CaptureError(f"Massive and issuer dividends disagree for {ticker}")
    scope = _CaptureScope(start, effective_action_end, price_sessions, action_sessions, issuers)
    days = sorted(price_sessions)
    action_days = sorted(action_sessions)
    batch: CaptureRows = {}
    distributions = {}
    for ticker in tickers:
        if any(
            ticker not in rows for rows in (bars_by_ticker, dividends_by_ticker, splits_by_ticker)
        ):
            raise CaptureError(f"missing Massive capture inputs for {ticker}")
        _store_ticker(
            batch,
            ticker,
            scope,
            bars={
                "price": bars_by_ticker[ticker],
                "split": splits_by_ticker[ticker],
                "distribution": dividends_by_ticker[ticker],
            },
            issuer_splits=issuer_splits,
            distributions=distributions,
        )

    for record in extra_issuer_records:
        _store_payable(batch, record, distributions, issuers=issuers)
    for record in _issuer_payables(issuer_distributions or {}, distributions, issuers=issuers):
        _store_payable(batch, record, distributions, issuers=issuers)

    pin, added_count = _append_capture(ledger_root, batch, observed_at, expected_pin)
    return {
        "ledger_pin": pin,
        "record_count": pin["record_count"],
        "added_count": added_count,
        "calendar_days": len(days),
        "sessions": [day.isoformat() for day in days],
        **({"action_sessions": [day.isoformat() for day in action_days]} if action_end else {}),
    }
