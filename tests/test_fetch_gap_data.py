"""Tests for safe destinations and manifest updates without network access."""

import json

import pytest

from scripts.fetch_gap_data import destination, download, record_file, verify_existing


class Response:
    """Small streaming HTTP response for downloader tests."""

    status_code = 200

    def __init__(self, body, headers):
        self.body = body
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.body


def test_download_without_length(monkeypatch, tmp_path):
    """Unknown lengths still permit a complete download."""

    def get(url, *, headers, **kwargs):
        assert headers["Accept-Encoding"] == "identity"
        return Response(b"hello", {})

    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", get)
    path = tmp_path / "file"
    download(path, "https://example.test/file", {})
    assert path.read_bytes() == b"hello"


def test_download_rejects_html_sec_zip(monkeypatch, tmp_path):
    """An HTML error page is never promoted as an SEC archive."""
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(b"<html>", {})
    )
    path = tmp_path / "file.zip"
    with pytest.raises(ValueError, match="Invalid SEC zip"):
        download(path, "https://www.sec.gov/file.zip", {})
    assert not path.exists()
    assert not (tmp_path / "file.zip.part").exists()


def test_destination_rejects_paths_outside_folder(tmp_path):
    """A remote filename may not escape its download folder."""
    with pytest.raises(ValueError):
        destination(tmp_path, "../outside")


def test_manifest_records_and_verifies_file_without_overwriting(tmp_path):
    """A completed file is reusable only if its recorded hash still agrees."""
    f = destination(tmp_path, "file.txt")
    f.write_bytes(b"hello")
    record_file(f, "https://example.test/file")
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest["files"][0]["size"] == 5
    assert verify_existing(f, "https://example.test/file")
    f.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        verify_existing(f, "https://example.test/file")


def test_untracked_file_is_never_overwritten(tmp_path):
    """An unrelated existing destination must stop the downloader."""
    f = destination(tmp_path, "file.txt")
    f.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        verify_existing(f, "https://example.test/file")
