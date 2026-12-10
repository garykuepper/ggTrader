"""Tests for the free-data lead download and schema probes."""

import gzip
import io
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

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


def test_probe_kaggle_lead_flags_held_meliodaz_files(tmp_path: Path) -> None:
    lead = pl.LeadSpec("meliodaz-daily", "equity", "kaggle", "meliodaz/daily-crsp-df", "")
    csv_out = "name,size,creationDate\ncrsp_1968_2024_daily_cleaned.parquet,575866343,2025-06-01\n"
    with patch("probe_leads.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = pl.probe_kaggle_lead(lead, held_files={"crsp_1968_2024_daily_cleaned.parquet"})
    assert "download" not in mock_run.call_args.args[0]
    assert "already held" in res.size_info.lower()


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
    assert "Parquet" in result.size_info
    assert result.columns == []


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


def test_kaggle_small_csv_uses_bounded_http_and_keeps_metadata() -> None:
    lead = pl.LeadSpec("small", "equity", "kaggle", "owner/data", "")
    with (
        patch("probe_leads.subprocess.run") as run,
        patch("probe_leads.urllib.request.urlopen") as urlopen,
    ):
        run.return_value.returncode = 0
        run.return_value.stdout = "name,size\nlarge.csv,1048577\nsmall A.csv,128\n"
        run.return_value.stderr = ""
        response = urlopen.return_value.__enter__.return_value
        response.status = 200
        response.headers = {}
        response.read.return_value = b"date,close\n2025-04-02,10\n2025-04-01,11\n"
        result = pl.probe_kaggle_lead(lead)
    request = urlopen.call_args.args[0]
    assert request.full_url.endswith("/owner/data/small%20A.csv")
    assert response.read.call_args.args[0] <= 1_048_576 - len(run.return_value.stdout)
    assert result.date_span == "2025-04-01 to 2025-04-02"
    assert "large.csv" in result.size_info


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


def test_http_redirect_preserves_range_and_leaves_redirect_body_unread() -> None:
    lead = pl.LeadSpec("csv", "macro", "http", "https://example.invalid/data.csv", "")
    redirect_body = MagicMock()
    redirect = HTTPError(lead.target, 302, "Found", {"Location": "/file.csv"}, redirect_body)
    with patch("probe_leads.build_opener") as build:
        opener = build.return_value
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.headers = {}
        response.read.return_value = b"date,close\n2026-01-02,10\n"
        opener.open.side_effect = [redirect, response]
        result = pl.probe_http_sample(lead, max_bytes=128)
    redirect_body.read.assert_not_called()
    redirect_body.close.assert_called_once()
    request = opener.open.call_args.args[0]
    assert request.full_url.endswith("/file.csv")
    assert request.get_header("Range") == "bytes=0-127"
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
