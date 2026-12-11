"""Exercise bounded lead retries without network access."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from download import DownloadRecord
from retry import AttemptRecord, extract_data_links, run_phase_four, run_retries
from sec_fetch import SecUserAgentMissing

pytestmark = pytest.mark.study
URLS = [f"https://example.invalid/{number}.csv" for number in range(3)]


def test_extract_data_links_resolves_relative_urls() -> None:
    html = """
      <A HREF="../reports/table.XLS?download=1&amp;source=a#data">dataset</A>
      <a href="//data.example.invalid/rates.csv">rates</a>
      <a href="//data.example.invalid/rates.csv#heading">duplicate</a>
      <a href="javascript:fake.csv">invalid</a>
      <a href="guide.htm?file=rates.csv">guide</a>
      <img src="payload.zip">
    """

    assert extract_data_links(html, "https://example.invalid/data/archive/index.html") == [
        "https://example.invalid/data/reports/table.XLS?download=1&source=a",
        "https://data.example.invalid/rates.csv",
    ]


def test_run_retries_stops_after_two_attempts() -> None:
    fetch = Mock(side_effect=lambda lead, url: AttemptRecord(lead, url, "http_error", 404, 0, ""))

    assert len(run_retries({"sample": URLS}, fetch, max_attempts=3)["sample"]) == 2
    assert [call.args[1] for call in fetch.call_args_list] == URLS[:2]


def test_run_retries_stops_early_on_success() -> None:
    fetch = Mock(side_effect=lambda lead, url: AttemptRecord(lead, url, "retrieved", 200, 1, "x"))

    assert len(run_retries({"sample": URLS}, fetch)["sample"]) == 1
    fetch.assert_called_once_with("sample", URLS[0])


@pytest.mark.parametrize("status", [401, 403, 429])
def test_blocked_lead_not_retried(status: int) -> None:
    fetch = Mock(
        side_effect=lambda lead, url: AttemptRecord(lead, url, "http_error", status, 0, "")
    )

    assert all(len(records) == 1 for records in run_retries({"a": URLS, "b": URLS}, fetch).values())
    assert fetch.call_count == 2


def test_phase_four_preserves_source_failures_and_sec_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import retry

    def fake_download(url: str, dest: Path, *, source_id: str, timeout: float) -> DownloadRecord:
        assert "sec.gov" not in url
        if source_id == "fraser-h15":
            assert timeout == 120.0
        if source_id == "eia-natgas" and dest.suffix == ".html":
            body = b'<a href="xls/NG_PRI_FUT_S1_D.xls">Data</a>'
            dest.write_bytes(body)
            return DownloadRecord(
                source_id,
                url,
                str(dest),
                "fixture",
                len(body),
                len(body),
                200,
                "text/html",
                True,
                None,
            )
        return DownloadRecord(
            source_id, url, str(dest), "", 0, None, 429, "text/html", False, "blocked:HTTP 429"
        )

    sec = Mock(side_effect=SecUserAgentMissing("private details must never enter evidence"))
    monkeypatch.setattr(retry, "DOWNLOAD_ROOT", tmp_path)
    monkeypatch.setattr(retry, "download_file", fake_download)
    monkeypatch.setattr(retry, "download_sec_file", sec)

    payload = json.loads(run_phase_four(tmp_path / "study").read_text())

    assert set(payload["leads"]) == {
        "eia-natgas",
        "eia-heating-oil",
        "bis-cbpol",
        "fraser-h15",
        "marketparquet",
        "finra-reg-sho",
        "osbap-bond-panel",
        "sffed-usmpd",
        "turtletrader-futures",
        "sec-edgar-logs",
        "sec-nport",
    }
    gas = payload["leads"]["eia-natgas"]
    assert len(gas["attempts"]) == 2
    assert gas["attempts"][-1]["url"].endswith("/xls/NG_PRI_FUT_S1_D.xls")
    assert gas["outcome"] == "blocked"
    assert sec.call_count == 2
    assert "private details" not in json.dumps(payload)
    assert payload["leads"]["sec-nport"]["outcome"] == "blocked"
