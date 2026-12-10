"""Exercise download, finalization, and manifest behavior without HTTP."""

import json
from datetime import date
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.request import Request
from urllib.response import addinfourl

import pytest
from download import download_file, new_download_dir, write_manifest

pytestmark = pytest.mark.study
URL = "https://example.invalid/data.csv"


def response(status: int, body: bytes = b"", **headers: str) -> addinfourl:
    """Build an in-memory HTTP response with the given status and headers."""
    return addinfourl(BytesIO(body), headers, URL, status)


def test_download_records_sha256_and_complete(tmp_path: Path) -> None:
    dest = tmp_path / "data.csv"
    opener = Mock(return_value=response(200, b"abc", **{"Content-Length": "3"}))

    record = download_file(URL, dest, source_id="source", opener=opener)

    assert record.complete
    assert record.error is None
    assert record.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert record.bytes == record.expected_bytes == 3
    assert dest.read_bytes() == b"abc"
    assert not dest.with_suffix(".csv.part").exists()


def test_download_short_body_marked_incomplete(tmp_path: Path) -> None:
    dest = tmp_path / "data.csv"
    opener = Mock(return_value=response(200, b"12345", **{"Content-Length": "10"}))

    record = download_file(URL, dest, source_id="source", opener=opener)

    assert not record.complete
    assert record.error == "short_read"
    assert record.sha256 == ""
    assert record.bytes == 5
    assert record.expected_bytes == 10
    assert not dest.exists()
    assert not dest.with_suffix(".csv.part").exists()


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_html_body_rejected_for_data_dest(tmp_path: Path, suffix: str) -> None:
    dest = tmp_path / f"data{suffix}"
    opener = Mock(return_value=response(200, b"<!doctype html><html>Sign in</html>"))

    record = download_file(URL, dest, source_id="source", opener=opener)

    assert not record.complete
    assert record.error == "html_not_data"
    assert not dest.exists()
    assert not dest.with_suffix(f"{suffix}.part").exists()


@pytest.mark.parametrize("status", [401, 403, 429])
def test_blocked_status_not_retried(tmp_path: Path, status: int) -> None:
    opener = Mock(return_value=response(status))

    record = download_file(URL, tmp_path / "data.csv", source_id="source", opener=opener)

    assert not record.complete
    assert record.http_status == status
    assert record.error == f"blocked:HTTP {status}"
    opener.assert_called_once()


def test_existing_dest_not_overwritten(tmp_path: Path) -> None:
    dest = tmp_path / "data.csv"
    dest.write_bytes(b"existing")
    opener = Mock()

    with pytest.raises(FileExistsError):
        download_file(URL, dest, source_id="source", opener=opener)

    opener.assert_not_called()
    assert dest.read_bytes() == b"existing"


def test_redirect_followed_per_hop_headers(tmp_path: Path) -> None:
    target = "https://another.invalid/data.csv"
    opener = Mock(side_effect=[response(302, Location=target), response(200, b"abc")])
    headers_for = Mock(side_effect=lambda url: {"X-Hop": url})

    record = download_file(
        URL, tmp_path / "data.csv", source_id="source", opener=opener, headers_for=headers_for
    )

    assert record.complete
    assert [call.args[0] for call in headers_for.call_args_list] == [URL, target]
    requests = [call.args[0] for call in opener.call_args_list]
    assert [(req.full_url, req.get_header("X-hop")) for req in requests] == [
        (URL, URL),
        (target, target),
    ]


def test_redirect_limit_stops_before_next_request(tmp_path: Path) -> None:
    opener = Mock(return_value=response(302, Location="/another.csv"))

    record = download_file(
        URL, tmp_path / "data.csv", source_id="source", opener=opener, max_redirects=0
    )

    assert not record.complete
    assert record.http_status == 302
    opener.assert_called_once()


def test_concurrent_destination_is_preserved(tmp_path: Path) -> None:
    dest = tmp_path / "data.csv"

    def opener(request: Request, timeout: float) -> addinfourl:
        dest.write_bytes(b"existing")
        return response(200, b"abc")

    with pytest.raises(FileExistsError):
        download_file(URL, dest, source_id="source", opener=opener)

    assert dest.read_bytes() == b"existing"
    assert not dest.with_suffix(".csv.part").exists()


def test_manifest_has_no_headers(tmp_path: Path) -> None:
    opener = Mock(return_value=response(200, b"abc"))
    record = download_file(URL, tmp_path / "data.csv", source_id="source", opener=opener)

    manifest = write_manifest(tmp_path, [record])

    assert manifest == tmp_path / "MANIFEST.json"
    (row,) = json.loads(manifest.read_text())
    assert row.keys() == {
        "source_id",
        "url",
        "path",
        "sha256",
        "bytes",
        "expected_bytes",
        "http_status",
        "content_type",
        "complete",
        "error",
    }


def test_new_download_dir_is_fresh(tmp_path: Path) -> None:
    today = date(2026, 12, 10)

    directory = new_download_dir(tmp_path, "audit", today)

    assert directory == tmp_path / "audit-2026-12-10"
    assert directory.is_dir()
    with pytest.raises(FileExistsError):
        new_download_dir(tmp_path, "audit", today)


def test_non_sec_user_agent_is_neutral_on_every_hop(tmp_path: Path) -> None:
    """A custom identification value must never reach a non-SEC host."""
    target = "https://another.invalid/data.csv"
    opener = Mock(side_effect=[response(302, Location=target), response(200, b"abc")])

    record = download_file(
        URL,
        tmp_path / "data.csv",
        source_id="source",
        opener=opener,
        headers_for=lambda url: {"user-agent": "private-contact"},
    )

    assert record.complete
    assert [call.args[0].get_header("User-agent") for call in opener.call_args_list] == [
        "ggTrader-data-audit/1.0",
        "ggTrader-data-audit/1.0",
    ]
