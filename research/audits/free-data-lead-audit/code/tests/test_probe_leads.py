"""Tests for the free-data lead download and schema probes."""

import gzip
import io
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from matplotlib.figure import Figure

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

import probe_leads as pl  # noqa: E402

pytestmark = pytest.mark.study


def test_looks_like_html_rejects_html_error_pages() -> None:
    assert pl.looks_like_html(b"<!DOCTYPE html><html><body>Login</body></html>") is True
    assert pl.looks_like_html(b"date,symbol,close\n2026-01-02,AAPL,200\n") is False


def test_probe_http_sample_bounds_read_and_rejects_html() -> None:
    lead = pl.LeadSpec("marketparquet", "equity", "http", "https://example.invalid/data.csv", "")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.headers = {"Content-Length": "100"}
    resp.read.return_value = b"<html><body>Sign in</body></html>"
    with patch("probe_leads.urllib.request.urlopen", return_value=resp):
        res = pl.probe_http_sample(lead, max_bytes=1024)
    resp.read.assert_called_once_with(1024)
    assert res.downloadable is False
    assert res.verdict == "Blocked / Missing Needed Fields"


@pytest.mark.parametrize(
    "status,html,verdict",
    [
        (200, b"<html><title>Data guide</title><a>Sign in</a></html>", pl.UNVERIFIED),
        (206, b"<html><title>Data guide</title></html>", pl.UNVERIFIED),
        (200, b"<html><title>Access denied</title></html>", pl.BLOCKED),
        (200, b"<html><h1>CAPTCHA required</h1></html>", pl.BLOCKED),
        (403, b"", pl.BLOCKED),
    ],
)
def test_http_html_landing_pages_and_access_blocks(status: int, html: bytes, verdict: str) -> None:
    lead = pl.LeadSpec("data", "macro", "http", "https://example.invalid/data.csv", "")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = status
        response.headers = {"Content-Range": f"bytes 0-{len(html) - 1}/{len(html)}"}
        response.read.return_value = html
        result = pl.probe_http_sample(lead)
    assert not result.downloadable
    assert result.status == f"HTTP {status}"
    assert result.verdict == verdict
    if verdict == pl.UNVERIFIED:
        assert result.error == pl.HTML_RESPONSE


def test_probe_http_sample_extracts_csv_columns() -> None:
    lead = pl.LeadSpec("vix3m", "macro", "http", "https://example.invalid/vix3m.csv", "")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.headers = {"Content-Length": "64"}
    resp.read.return_value = b"DATE,OPEN,HIGH,LOW,CLOSE\n2020-01-02,15.1,15.4,14.9,15.2\n"
    with patch("probe_leads.urllib.request.urlopen", return_value=resp):
        res = pl.probe_http_sample(lead, max_bytes=1024)
    assert res.downloadable is True
    assert res.columns == ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]


def test_probe_kaggle_lead_flags_held_meliodaz_files() -> None:
    lead = pl.LeadSpec("meliodaz-daily", "equity", "kaggle", "meliodaz/daily-crsp-df", "")
    csv_out = "name,size,creationDate\ncrsp_1968_2024_daily_cleaned.parquet,575866343,2025-06-01\n"
    with patch("probe_leads.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = pl.probe_kaggle_lead(lead, held_files={"crsp_1968_2024_daily_cleaned.parquet"})
    assert "download" not in mock_run.call_args.args[0]
    assert "already held" in res.size_info.lower()


@pytest.mark.parametrize(
    "name,size", [("data.parquet", 100), ("data.csv", 0), ("data.csv", 1048576)]
)
def test_kaggle_listing_without_eligible_csv_is_not_blocked(name: str, size: int) -> None:
    lead = pl.LeadSpec("listing", "equity", "kaggle", "owner/data", "")
    listing = CompletedProcess([], 0, f"name,size\n{name},{size}\n", "")
    with patch("probe_leads.subprocess.run", return_value=listing) as run:
        result = pl.probe_kaggle_lead(lead)
    run.assert_called_once()
    assert not result.downloadable
    assert result.status == "Listed, not sampled"
    assert result.verdict == "Listed / Not Sampled"
    assert name in result.size_info


def test_probe_all_leads_loads_held_schema_file(tmp_path: Path) -> None:
    schemas = tmp_path / "parquet_schemas.json"
    schemas.write_text('{"/held/crsp/daily.csv": ["date", "permno"]}', encoding="utf-8")
    lead = pl.LeadSpec("held", "equity", "kaggle", "owner/data", "")
    listing = CompletedProcess([], 0, "name,size\nremote/daily.csv,128\n", "")
    with patch("probe_leads.subprocess.run", return_value=listing) as run:
        [result] = pl.probe_all_leads((lead,), held_crsp_schemas_path=schemas)
    run.assert_called_once()
    assert "remote/daily.csv (128 bytes) — already held" in result.size_info
    assert result.verdict == "Listed / Not Sampled"


def test_probe_all_leads_isolates_a_parser_exception() -> None:
    first = pl.LeadSpec("first", "equity", "http", "https://example.invalid/data.parquet", "")
    second = pl.LeadSpec("second", "equity", "http", "https://example.invalid/data.csv", "")
    exception = ImportError("parser unavailable")
    with (
        patch("pyarrow.parquet.ParquetFile", side_effect=exception),
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {}
        response.read.side_effect = [b"PAR1\x00\x00\x00\x00PAR1", b"date,close\n2026-01-02,10\n"]
        failed, succeeded = pl.probe_all_leads((first, second))
    assert failed.lead_id == first.lead_id
    assert not failed.downloadable
    assert failed.status == "Probe error"
    assert failed.error == repr(exception)
    assert failed.verdict == "Unverified / Missing Needed Fields"
    assert succeeded.lead_id == second.lead_id
    assert succeeded.columns == ["date", "close"]


def test_huggingface_requests_one_bounded_file_sample() -> None:
    lead = pl.LeadSpec("eps", "equity", "huggingface", "owner/earnings", "")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        listing, sample = MagicMock(), MagicMock()
        for response in (listing, sample):
            response.__enter__.return_value = response
            response.status = 200
            response.headers = {}
        listing.read.return_value = (
            b'[{"type":"file","path":"README.md","size":12},'
            b'{"type":"file","path":"data/first file.parquet","size":1000}]'
        )
        sample.read.return_value = b"PAR1\x00\x01"
        urlopen.side_effect = [listing, sample]
        result = pl.probe_huggingface_lead(lead)
    listing.read.assert_called_once_with(524_288)
    sample.read.assert_called_once_with(524_288)
    assert (
        urlopen.call_args_list[0]
        .args[0]
        .full_url.endswith("/api/datasets/owner/earnings/tree/main?recursive=true")
    )
    request = urlopen.call_args_list[1].args[0]
    assert request.full_url.endswith("/owner/earnings/resolve/main/data/first%20file.parquet")
    assert request.get_header("Range") == "bytes=0-524287"
    assert result.downloadable
    assert result.size_info == (
        "data/first file.parquet (1,000 bytes listed); "
        "6 bytes sampled; Parquet signature; footer not in sample"
    )
    assert result.columns == []


def test_huggingface_missing_file_preserves_listed_size() -> None:
    lead = pl.LeadSpec("eps", "equity", "huggingface", "owner/earnings", "")
    listing = b'[{"type":"file","path":"data/train.parquet","size":1000}]'
    with patch("probe_leads._read_sample") as read:
        read.side_effect = [
            pl._Sample("HTTP 200", listing, ""),
            pl._Sample("HTTP 404", b"", "", error="Not Found"),
        ]
        result = pl.probe_huggingface_lead(lead)
    assert not result.downloadable
    assert result.size_info == "data/train.parquet (1,000 bytes listed)"


def test_gzip_sample_reports_wikimedia_rows_and_fields() -> None:
    lead = pl.LeadSpec(
        "wikimedia-pageviews",
        "etf-attention",
        "http",
        "https://example.invalid/pageviews-20261102-120000.gz",
        "",
    )
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-63/200"}
        response.read.return_value = gzip.compress(b"en Apple 27 0\nen Pear 6 0\n")
        result = pl.probe_http_sample(lead, max_bytes=64)
    assert result.columns == ["project", "page_title", "views", "response_bytes"]
    assert result.sample_rows == 2
    assert result.date_span == "2026-11-02"
    assert "200 bytes" in result.size_info


def test_http_429_stops_before_reading_or_retrying() -> None:
    lead = pl.LeadSpec("csv", "macro", "http", "https://example.invalid/data.csv", "")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 429
        result = pl.probe_http_sample(lead)
    urlopen.assert_called_once()
    response.read.assert_not_called()
    assert result.downloadable is False
    assert result.status == "HTTP 429"


def test_kaggle_small_csv_uses_local_cli_and_keeps_metadata() -> None:
    lead = pl.LeadSpec("small", "equity", "kaggle", "owner/data", "")
    metadata = "name,size\nlarge.csv,1048577\nnested/small A.csv,128\n"
    destination = None

    def kaggle(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        nonlocal destination
        if args[2] == "files":
            return CompletedProcess(args, 0, metadata, "")
        destination = Path(args[-1])
        assert args[:-1] == [
            "kaggle",
            "datasets",
            "download",
            "owner/data",
            "-f",
            "nested/small A.csv",
            "--unzip",
            "-p",
        ]
        nested = destination / "nested"
        nested.mkdir()
        (nested / "small%20A.csv").write_bytes(b"date,close\n2025-04-02,10\n2025-04-01,11\n")
        return CompletedProcess(args, 0, "", "")

    with (
        patch("probe_leads.subprocess.run", side_effect=kaggle),
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        result = pl.probe_kaggle_lead(lead)
    urlopen.assert_not_called()
    assert destination is not None and not destination.exists()
    assert result.downloadable
    assert result.columns == ["date", "close"]
    assert result.date_span == "2025-04-01 to 2025-04-02"
    assert "large.csv" in result.size_info


@pytest.mark.parametrize(
    "stderr,expected_status,expected_verdict",
    [
        ("403 Client Error: Forbidden", "HTTP 403", "Blocked / Missing Needed Fields"),
        ("<html>Sign in</html>", "Kaggle download failed", "Blocked / Missing Needed Fields"),
        ("Unexpected error", "Kaggle download failed", "Unverified / Missing Needed Fields"),
    ],
)
def test_kaggle_download_failure_reports_access_blocks_without_cli_output(
    stderr: str, expected_status: str, expected_verdict: str
) -> None:
    lead = pl.LeadSpec("small", "equity", "kaggle", "owner/data", "")
    listing = CompletedProcess([], 0, "name,size\nsmall.csv,128\n", "")
    failure = CompletedProcess([], 1, "", f"{stderr}\nexample-sensitive-value")
    with (
        patch("probe_leads.subprocess.run", side_effect=[listing, failure]) as run,
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        result = pl.probe_kaggle_lead(lead)
    assert not result.downloadable
    assert result.status == expected_status
    assert result.verdict == expected_verdict
    assert "example-sensitive-value" not in repr(result)
    urlopen.assert_not_called()
    assert not Path(run.call_args.args[0][-1]).exists()


def test_kaggle_reads_only_the_remaining_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    lead = pl.LeadSpec("small", "equity", "kaggle", "owner/data", "")
    metadata = "name,size\nsmall.csv,32\n"
    prefix = b"date,close\n2025-04-02,10\n"
    monkeypatch.setattr(pl, "MAX_LEAD_BYTES", len(metadata) + 32)

    def kaggle(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        if args[2] == "files":
            return CompletedProcess(args, 0, metadata, "")
        (Path(args[-1]) / "small.csv").write_bytes(prefix + b"2025-01-02,30\n")
        return CompletedProcess(args, 0, "", "")

    with (
        patch("probe_leads.subprocess.run", side_effect=kaggle),
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        result = pl.probe_kaggle_lead(lead)
    urlopen.assert_not_called()
    assert result.sample_rows == 1
    assert result.date_span == "2025-04-02"
    assert "32 bytes sampled" in result.size_info


def test_kaggle_rejects_an_html_file_downloaded_as_csv() -> None:
    lead = pl.LeadSpec("small", "equity", "kaggle", "owner/data", "")

    def kaggle(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        if args[2] == "files":
            return CompletedProcess(args, 0, "name,size\nsmall.csv,128\n", "")
        (Path(args[-1]) / "small.csv").write_bytes(b"<!doctype html><html>Sign in</html>")
        return CompletedProcess(args, 0, "", "")

    with (
        patch("probe_leads.subprocess.run", side_effect=kaggle),
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        response = urlopen.return_value.__enter__.return_value
        response.status = 404
        result = pl.probe_kaggle_lead(lead)
    assert not result.downloadable
    assert result.error is not None and "HTML" in result.error
    assert result.verdict == "Blocked / Missing Needed Fields"


def test_kaggle_listing_http_error_is_recorded_without_cli_output() -> None:
    lead = pl.LeadSpec("blocked", "equity", "kaggle", "owner/data", "")
    failure = CompletedProcess([], 1, "", "HTTP 429: example-sensitive-value")
    with patch("probe_leads.subprocess.run", return_value=failure) as run:
        result = pl.probe_kaggle_lead(lead)
    run.assert_called_once()
    assert not result.downloadable
    assert result.status == "HTTP 429"
    assert result.verdict == "Blocked / Missing Needed Fields"
    assert "example-sensitive-value" not in repr(result)


def test_http_sample_reads_parquet_footer_schema() -> None:
    lead = pl.LeadSpec("parquet", "equity", "http", "https://example.invalid/data.parquet", "")
    raw = io.BytesIO()
    pq.write_table(pa.table({"permno": [12345], "close": [10.0]}), raw)
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {}
        response.read.return_value = raw.getvalue()
        result = pl.probe_http_sample(lead)
    assert result.downloadable
    assert result.columns == ["permno", "close"]
    assert "Parquet footer inspected" in result.size_info


def test_http_sample_reports_pdf_first_page_text() -> None:
    lead = pl.LeadSpec("paper", "equity", "http", "https://example.invalid/paper.pdf", "")
    raw = io.BytesIO()
    figure = Figure()
    figure.text(0.1, 0.8, "First page of the paper")
    figure.savefig(raw, format="pdf")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {}
        response.read.return_value = raw.getvalue()
        result = pl.probe_http_sample(lead)
    assert result.downloadable
    assert "PDF first-page text available" in result.size_info


def test_extract_csv_header_reads_pipe_delimited_columns() -> None:
    header = pl.extract_csv_header(b"date | symbol | close\n2026-01-02|AAPL|200\n")
    assert header == ["date", "symbol", "close"]


@pytest.mark.parametrize("header", ["date", "yyyymm"])
def test_sample_dates_accepts_yyyymm_month_labels(header: str) -> None:
    assert pl._sample_dates([header], [["202612"], ["192607"], ["202613"]]) == (
        "1926-07-01 to 2026-12-01"
    )


def test_nfci_sample_verifies_case_insensitive_fields_and_week_labels() -> None:
    leads = {lead.lead_id: lead for lead in pl.DEFAULT_LEADS}
    assert len(pl.DEFAULT_LEADS) == len(leads) == 25
    assert "eia-heating-oil" in leads
    raw = b"Friday_of_Week,NFCI,ANFCI\n2026-01-02,-0.5,-0.4\n"
    sample = pl._Sample("HTTP 200", raw, f"{len(raw)} bytes sampled")
    result = pl._inspect_sample(leads["chicagofed-nfci"], sample)
    assert result.verdict == pl.HAS_FIELDS
    assert result.date_span == "2026-01-02"


def test_http_sample_rejects_gzip_wrapped_login_page() -> None:
    lead = pl.LeadSpec("csv", "macro", "http", "https://example.invalid/data.csv.gz", "")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {"Content-Type": "application/gzip"}
        response.read.return_value = gzip.compress(b"<!doctype html><html>Sign in</html>")
        result = pl.probe_http_sample(lead)
    assert result.downloadable is False
    assert result.verdict == "Blocked / Missing Needed Fields"


@pytest.mark.parametrize("status", [302, 307])
def test_http_redirect_keeps_sample_headers_and_discards_old_host(status: int) -> None:
    lead = pl.LeadSpec("csv", "macro", "http", "https://old.example/data.csv", "")
    redirect_body = MagicMock()
    target = "https://new.example/file.csv"
    redirect = HTTPError(lead.target, status, "Redirect", {"Location": target}, redirect_body)

    def redirect_first(request: Request, timeout: float) -> MagicMock:
        if request.full_url == lead.target:
            request.add_unredirected_header("Host", "old.example")
            raise redirect
        return response

    with patch("probe_leads.build_opener") as build:
        opener = build.return_value
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.headers = {}
        response.read.return_value = b"date,close\n2026-01-02,10\n"
        opener.open.side_effect = redirect_first
        result = pl.probe_http_sample(lead, max_bytes=128)
    redirect_body.read.assert_not_called()
    redirect_body.close.assert_called_once()
    request = opener.open.call_args.args[0]
    assert request.full_url == target
    assert request.get_header("Range") == "bytes=0-127"
    assert request.get_header("User-agent") == "ggTrader research data availability audit"
    assert request.get_header("Accept-encoding") == "identity"
    assert all(key.lower() != "host" for key in request.headers)
    assert all(key.lower() != "host" for key, _ in request.header_items())
    assert result.columns == ["date", "close"]


def test_complete_zip_lists_members_and_samples_csv() -> None:
    lead = pl.LeadSpec("zip", "macro", "http", "https://example.invalid/data.zip", "")
    raw = io.BytesIO()
    with ZipFile(raw, "w") as archive:
        archive.writestr("README.txt", "Example dataset")
        archive.writestr("data.csv", "date,close\n2026-01-02,10\n")
    with patch("probe_leads.urllib.request.urlopen") as urlopen:
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {}
        response.read.return_value = raw.getvalue()
        result = pl.probe_http_sample(lead)
    assert result.sample_rows == 1
    assert result.columns == ["date", "close"]
    assert "ZIP members (2): README.txt, data.csv" in result.size_info
