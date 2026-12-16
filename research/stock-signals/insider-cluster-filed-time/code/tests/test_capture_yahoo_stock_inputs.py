"""Check capture checkpoints and provider stop behavior without any network requests."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from capture_yahoo_stock_inputs import (
    CaptureTransport,
    MemoryCache,
    ProviderSignal,
    capture,
    select_price_gaps,
)
from requests import Response

from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


def test_targeted_capture_uses_only_pinned_price_gaps(tmp_path: Path) -> None:
    """Limit the six-ticker capture to missing quotes that already have linked closes."""
    baseline = study_dir(__file__) / "_stock_price_verification.json"
    gaps, proof = select_price_gaps(baseline)
    assert len(gaps) == 10
    assert {row["symbol"] for row in gaps} == {"AES", "WMB", "XRAY", "ZBH", "ZBRA", "ZION"}
    changed = tmp_path / baseline.name
    changed.write_bytes(baseline.read_bytes() + b"\n")
    assert proof["sha256"] != sha256_file(changed)
    with pytest.raises(ValueError, match="baseline fingerprint"):
        select_price_gaps(changed)


def test_memory_cache_reuses_only_the_current_anonymous_cookie() -> None:
    """Preserve the anonymous cookie between setup calls without using a token file."""
    cache = MemoryCache(cookies=True)
    assert cache.lookup("curlCffi") is None
    cache.store("curlCffi", {"synthetic": "anonymous"})
    assert cache.lookup("curlCffi") == {"cookie": {"synthetic": "anonymous"}}
    assert MemoryCache(cookies=True).lookup("curlCffi") is None


@pytest.mark.parametrize("status", [401, 403, 429])
def test_transport_stops_on_first_access_error(status: int) -> None:
    """Raise the provider stop before the client can retry session setup."""
    url = "https://query1.finance.yahoo.com/v1/test/getcrumb"
    attempts = []

    def fake_request(method: str, target: str, **kwargs: Any) -> Response:
        """Return one access failure from a mocked native client."""
        attempts.append((method, target))
        assert kwargs["allow_redirects"] is False
        response = Response()
        response.status_code = status
        return response

    with pytest.raises(ProviderSignal) as caught:
        CaptureTransport(fake_request).request("GET", url)
    assert attempts == [("GET", url)]
    assert caught.value.details["http_status"] == status
    assert caught.value.details["stage"] == "session_token"
    assert (
        datetime.fromisoformat(caught.value.details["observed_utc"]).utcoffset().total_seconds()
        == 0
    )


def test_native_yfinance_stops_before_chart_after_session_429(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise the real yfinance setup flow with a synthetic cookie and refusal."""
    import yfinance as yf
    from capture_yahoo_stock_inputs import _run_capture
    from yfinance._http import cookie_jar, new_session

    attempts = []

    def fake_request(_session: Any, method: str, url: str, **kwargs: Any) -> Response:
        """Replay the cookie bootstrap followed by a session-token refusal."""
        attempts.append(url)
        assert method == "GET"
        response = Response()
        response._content = b""
        if url == "https://fc.yahoo.com":
            response.status_code = 404
            response.cookies.set("A3", "offline", domain=".yahoo.com", expires=2000000000)
            cookie_jar(_session).set_cookie(next(iter(response.cookies)))
        elif url == "https://query1.finance.yahoo.com/v1/test/getcrumb":
            response.status_code = 429
        else:
            pytest.fail("yfinance sent a request after the refusal")
        return response

    monkeypatch.setattr("capture_yahoo_stock_inputs.REQUEST_INTERVAL", 0)
    monkeypatch.setattr("yfinance.data.SingletonMeta._instances", {})
    manifest: dict[str, Any] = {
        "status": "capturing",
        "symbols": ["AAP", "SPY"],
        "records": {},
        "http_statuses": {},
    }
    with new_session() as session:
        monkeypatch.setattr(type(session), "request", fake_request)
        transport = CaptureTransport(session.request, tmp_path)
        _run_capture(yf, session, transport, tmp_path, manifest)
    assert attempts == [
        "https://fc.yahoo.com",
        "https://query1.finance.yahoo.com/v1/test/getcrumb",
    ]
    assert manifest["status"] == "provider_stopped"
    assert manifest["stop"]["symbol"] == "AAP"
    assert manifest["stop"]["http_status"] == 429
    assert manifest["stop"]["stage"] == "session_token"
    assert "SPY" not in manifest["records"]


def test_native_transport_stops_before_following_a_consent_redirect() -> None:
    """Prevent native redirect following from reaching Yahoo's consent page."""
    url = "https://fc.yahoo.com"
    attempts = []

    def fake_request(_method: str, target: str, **kwargs: Any) -> Response:
        attempts.append(target)
        assert kwargs["allow_redirects"] is False
        response = Response()
        response.status_code = 302
        response.headers["Location"] = "https://consent.yahoo.com/"
        return response

    with pytest.raises(ProviderSignal) as caught:
        CaptureTransport(fake_request).request("GET", url)
    assert attempts == [url]
    assert caught.value.details["host"] == "consent.yahoo.com"


def test_capture_preserves_prior_rows_then_stops(tmp_path: Path) -> None:
    """Checkpoint a captured CSV and a missing ticker before a provider-wide stop."""
    manifest: dict[str, Any] = {
        "status": "capturing",
        "symbols": ["AAA", "BBB", "CCC", "DDD"],
        "records": {},
    }

    def fetch(symbol: str) -> pd.DataFrame:
        """Provide one price row, an absent ticker and then a blocked request."""
        if symbol == "BBB":
            raise ProviderSignal("not_found", "query2.finance.yahoo.com", 404)
        if symbol == "CCC":
            raise ProviderSignal("access_block", "query2.finance.yahoo.com", 429)
        if symbol == "DDD":
            pytest.fail("Capture continued after the provider block")
        return pd.DataFrame({"Open": [4.0]}, index=["2020-01-02"])

    payload = b'{"chart":{"result":[{"symbol":"AAA"}]}}'

    def fake_request(_method: str, url: str, **_: Any) -> Response:
        """Return a dated chart response to the same archival path used in capture."""
        response = Response()
        response.status_code = 200
        response._content = payload
        response.url = url
        return response

    transport = CaptureTransport(fake_request, tmp_path)
    transport.request(
        "GET", "https://query2.finance.yahoo.com/v8/finance/chart/AAA?period1=1&period2=2"
    )
    capture(tmp_path, manifest, fetch, Counter({200: 1, 404: 1, 429: 1}), transport.raw_files)
    recorded = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert recorded["status"] == "provider_stopped"
    assert recorded["records"]["AAA"]["file"]["sha256"] == sha256_file(tmp_path / "AAA.csv")
    saved = tmp_path / "AAA-chart.json"
    assert saved.read_bytes() == payload
    assert recorded["records"]["AAA"]["raw_response"]["sha256"] == sha256_file(saved)
    assert recorded["records"]["BBB"]["status"] == "not_found"
    assert recorded["stop"]["symbol"] == "CCC"
    assert "DDD" not in recorded["records"]
