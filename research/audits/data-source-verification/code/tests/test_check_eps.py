"""Check earnings-estimate file measurements."""

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest
import yfinance as yf
from check_eps import classify_date_meaning, compare_with_yfinance, profile_eps, revision_counts

pytestmark = pytest.mark.study


def test_classify_snapshot_series() -> None:
    """Frequent repeated dates satisfy the series rule."""
    frame = pd.DataFrame({"symbol": ["A"] * 20, "date": pd.date_range("2020-01-01", periods=20)})
    assert classify_date_meaning(frame) == "snapshot_series"


def test_classify_single_snapshot() -> None:
    """One date is a single snapshot."""
    frame = pd.DataFrame({"symbol": ["A", "B"], "date": ["2020-01-01"] * 2})
    assert classify_date_meaning(frame) == "single_snapshot"


def test_classify_event_dates() -> None:
    """Sparse dates do not satisfy the series rule."""
    frame = pd.DataFrame({"symbol": ["A", "A"], "date": ["2020-01-01", "2020-04-15"]})
    assert classify_date_meaning(frame) == "event_dates"


def test_revision_counts_finds_changed_estimates() -> None:
    """Count revisions only within the same symbol and period across dates."""
    frame = pd.DataFrame(
        {
            "symbol": ["A", "A", "A"],
            "date": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "current_qtr": ["Q1", "Q1", "Q2"],
            "avg_estimate_current_qtr": [1.0, 2.0, 3.0],
        }
    )
    assert revision_counts(frame)["changed_pairs"] == 1


def test_duplicate_symbol_dates_counted(tmp_path: Path) -> None:
    """Repeated symbol-date keys are counted as extra rows."""
    path = tmp_path / "data.parquet"
    pd.DataFrame({"symbol": ["A", "A"], "date": ["2020-01-01"] * 2}).to_parquet(path)
    assert profile_eps(path).duplicate_symbol_dates == 1


@pytest.mark.parametrize("failed", ["files", "metadata"])
def test_lookup_failure_creates_no_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: str
) -> None:
    """Listing or revision failure never creates a download directory."""
    import check_eps

    class Response:
        def __init__(self, value: object) -> None:
            self.value = value

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(self.value).encode()

    def open_url(request: Any, timeout: float) -> Response:
        field = "files" if "/tree/" in request.full_url else "metadata"
        if field == failed:
            raise URLError("offline")
        value = [{"path": "data/a.parquet"}] if field == "files" else {"sha": "abc"}
        return Response(value)

    monkeypatch.setattr(check_eps, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(check_eps, "REPOS", {"one": "owner/name"})
    monkeypatch.setattr(check_eps, "urlopen", open_url)
    check_eps.run_eps(tmp_path)
    result = json.loads((tmp_path / "_eps_check.json").read_text())
    assert result["datasets"]["one"][failed + "_error"] == "URLError"
    assert not [path for path in tmp_path.iterdir() if path.is_dir()]


@pytest.mark.parametrize(("count", "frequency"), [(19, "D"), (20, "32D")])
def test_classify_series_boundaries(count: int, frequency: str) -> None:
    """Both frequency thresholds must be met."""
    frame = pd.DataFrame(
        {
            "symbol": ["A"] * count,
            "date": pd.date_range("2020-01-01", periods=count, freq=frequency),
        }
    )
    assert classify_date_meaning(frame) == "event_dates"


def test_revision_counts_unchanged() -> None:
    """Repeated equal values are eligible but are not revisions."""
    frame = pd.DataFrame(
        {
            "symbol": ["A", "A"],
            "date": ["2020-01-01", "2020-01-02"],
            "current_qtr": ["Q1", "Q1"],
            "avg_estimate_current_qtr": [1.0, 1.0],
        }
    )
    assert revision_counts(frame) == {
        "symbol_period_pairs": 1,
        "pairs_with_multiple_dates": 1,
        "changed_pairs": 0,
    }


def test_yahoo_continues_after_symbol_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """One unavailable symbol does not prevent the next comparison."""

    def ticker(symbol: str) -> Any:
        if symbol == "BAD":
            raise KeyError("missing")
        return type(
            "Quote", (), {"earnings_estimate": pd.DataFrame({"avg": [2.0]}, index=["0q"])}
        )()

    monkeypatch.setattr(yf, "Ticker", ticker)
    frame = pd.DataFrame(
        {
            "symbol": ["BAD", "OK"],
            "date": ["2024-01-01"] * 2,
            "avg_estimate_current_qtr": [1.0, 1.0],
        }
    )
    result = compare_with_yfinance(frame, ["BAD", "OK"])
    assert result["attempted"] == 2 and result["ratio_min"] == 0.5
    assert result["failures"] == [{"symbol": "BAD", "error": "KeyError"}]


def test_yahoo_stops_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rate limit ends the sample without further requests."""

    def ticker(symbol: str) -> Any:
        raise HTTPError("https://example.invalid", 429, "rate limit", {}, None)

    monkeypatch.setattr(yf, "Ticker", ticker)
    frame = pd.DataFrame(
        {"symbol": ["A", "B"], "date": ["2024-01-01"] * 2, "avg_estimate_current_qtr": [1.0, 1.0]}
    )
    result = compare_with_yfinance(frame, ["A", "B"])
    assert result["attempted"] == 1 and result["rate_limited"] is True


def test_yahoo_excludes_negative_and_near_zero_denominators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report nonpositive and near-zero Yahoo values separately from the spread."""

    def ticker(symbol: str) -> Any:
        val = {"A": -2.0, "B": 0.001, "C": 2.0}[symbol]
        return type(
            "Quote", (), {"earnings_estimate": pd.DataFrame({"avg": [val]}, index=["0q"])}
        )()

    monkeypatch.setattr(yf, "Ticker", ticker)
    frame = pd.DataFrame(
        {
            "symbol": ["A", "B", "C"],
            "date": ["2024-01-01"] * 3,
            "avg_estimate_current_qtr": [1.0, 1.0, 1.0],
        }
    )
    result = compare_with_yfinance(frame, ["A", "B", "C"])
    assert result["excluded_from_spread"] == 2
    assert result["ratio_min"] == result["ratio_max"] == 0.5


@pytest.mark.parametrize("status", [401, 403, 429])
def test_blocked_revision_does_not_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """A blocked revision lookup stops the lead without a fallback download."""
    import check_eps

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return b'[{"path": "data/a.parquet"}]'

    def open_url(request: Any, timeout: float) -> Response:
        if "/tree/" in request.full_url:
            return Response()
        raise HTTPError(request.full_url, status, "blocked", {}, None)

    monkeypatch.setattr(check_eps, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(check_eps, "REPOS", {"one": "owner/name"})
    monkeypatch.setattr(check_eps, "urlopen", open_url)
    check_eps.run_eps(tmp_path)
    result = json.loads((tmp_path / "_eps_check.json").read_text())
    assert result["datasets"]["one"]["metadata_error"] == f"HTTP {status}"
    assert result["manifest"] is None
    assert not [path for path in tmp_path.iterdir() if path.is_dir()]
