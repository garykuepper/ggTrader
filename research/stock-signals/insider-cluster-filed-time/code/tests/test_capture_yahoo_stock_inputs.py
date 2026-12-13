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
    USER_AGENT,
    MemoryCache,
    ProviderSignal,
    PublicSession,
    capture,
)
from requests import PreparedRequest, Response, Session

from ggTrader.utils.manifest import sha256_file

pytestmark = pytest.mark.study


def test_memory_cache_reuses_only_the_current_anonymous_cookie() -> None:
    """Preserve the anonymous cookie between setup calls without using a token file."""
    cache = MemoryCache(cookies=True)
    assert cache.lookup("curlCffi") is None
    cache.store("curlCffi", {"synthetic": "anonymous"})
    assert cache.lookup("curlCffi") == {"cookie": {"synthetic": "anonymous"}}
    assert MemoryCache(cookies=True).lookup("curlCffi") is None


@pytest.mark.parametrize("status", [401, 403, 429])
def test_session_stops_on_first_access_error(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """Raise the provider stop before the caller can retry or switch credentials."""
    attempts = []

    def fake_send(_session: Session, request: PreparedRequest, **_: Any) -> Response:
        """Return one access failure from a mocked HTTP transport."""
        attempts.append(request)
        response = Response()
        response.status_code = status
        return response

    monkeypatch.setattr(Session, "send", fake_send)
    with PublicSession() as session, pytest.raises(ProviderSignal) as caught:
        session.get("https://query2.finance.yahoo.com/v8/finance/chart/ABC")
    assert len(attempts) == 1
    assert attempts[0].headers["User-Agent"] == USER_AGENT
    assert caught.value.details["http_status"] == status
    assert (
        datetime.fromisoformat(caught.value.details["observed_utc"]).utcoffset().total_seconds()
        == 0
    )


def test_capture_preserves_prior_rows_then_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    def fake_send(_session: Session, _request: PreparedRequest, **_: Any) -> Response:
        """Return a dated chart response to the same archival path used in capture."""
        response = Response()
        response.status_code = 200
        response._content = payload
        return response

    monkeypatch.setattr(Session, "send", fake_send)
    with PublicSession(tmp_path) as session:
        session.get("https://query2.finance.yahoo.com/v8/finance/chart/AAA?period1=1&period2=2")
        capture(tmp_path, manifest, fetch, Counter({200: 1, 404: 1, 429: 1}), session.raw_files)
    recorded = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert recorded["status"] == "provider_stopped"
    assert recorded["records"]["AAA"]["file"]["sha256"] == sha256_file(tmp_path / "AAA.csv")
    saved = tmp_path / "AAA-chart.json"
    assert saved.read_bytes() == payload
    assert recorded["records"]["AAA"]["raw_response"]["sha256"] == sha256_file(saved)
    assert recorded["records"]["BBB"]["status"] == "not_found"
    assert recorded["stop"]["symbol"] == "CCC"
    assert "DDD" not in recorded["records"]
