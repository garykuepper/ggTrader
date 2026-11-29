"""Tests for safe destinations and manifest updates without network access."""

import io
import json
import zipfile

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


def test_resume_and_changed_total(monkeypatch, tmp_path):
    """Resume only when the response confirms the original total."""
    path = tmp_path / "file"
    part = tmp_path / "file.part"
    meta = tmp_path / "file.part.json"
    url = "https://example.test/file"
    part.write_bytes(b"hel")
    meta.write_text(json.dumps({"url": url, "validator": '"tag"', "total": 5}))
    response = Response(b"lo", {"Content-Range": "bytes 3-4/6"})
    response.status_code = 206
    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match="total changed"):
        download(path, url, {})
    response.headers["Content-Range"] = "bytes 3-4/5"
    download(path, url, {})
    assert path.read_bytes() == b"hello"


def test_range_ignored(monkeypatch, tmp_path):
    """Do not append a full response to an existing partial file."""
    url = "https://example.test/file"
    (tmp_path / "file.part").write_bytes(b"hel")
    (tmp_path / "file.part.json").write_text(
        json.dumps({"url": url, "validator": '"tag"', "total": 5})
    )
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(b"hello", {})
    )
    with pytest.raises(RuntimeError, match="safely resume"):
        download(tmp_path / "file", url, {})


@pytest.mark.parametrize(
    "headers,expected,error",
    [
        ({"Content-Length": "5"}, 4, "Content-Length"),
        ({"Content-Encoding": "gzip"}, None, "encoding"),
    ],
)
def test_reject_bad_headers(monkeypatch, tmp_path, headers, expected, error):
    """Reject wrong sizes and encoded representations before writing."""
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(b"hello", headers)
    )
    with pytest.raises(RuntimeError, match=error):
        download(tmp_path / "file", "https://example.test/file", {}, expected)


def test_weak_etag_not_saved(monkeypatch, tmp_path):
    """A weak ETag cannot validate an interrupted range download."""
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get",
        lambda *a, **kw: Response(b"x", {"Content-Length": "2", "ETag": 'W/"x"'}),
    )
    with pytest.raises(RuntimeError, match="Incomplete"):
        download(tmp_path / "file", "https://example.test/file", {})
    assert json.loads((tmp_path / "file.part.json").read_text())["validator"] is None


def test_unsafe_zip(monkeypatch, tmp_path):
    """Reject archive path traversal without extracting anything."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../escape", "bad")
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(buffer.getvalue(), {})
    )
    with pytest.raises(ValueError, match="Unsafe"):
        download(tmp_path / "file.zip", "https://www.sec.gov/file.zip", {})


def test_publisher_checksum_mismatch(monkeypatch, tmp_path):
    """Reject data that does not match the published checksum."""
    from scripts.fetch_gap_data import SPREAD_URL

    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(b"wrong", {})
    )
    with pytest.raises(ValueError, match="checksum"):
        download(tmp_path / "file", SPREAD_URL, {})


def test_main_contact_and_headers(monkeypatch, tmp_path):
    """Only SEC requests receive the contact; invalid contacts stop the job."""
    import scripts.fetch_gap_data as script

    contact = tmp_path / "contact"
    monkeypatch.setattr(script, "CONTACT", contact)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script.os.path, "ismount", lambda path: True)
    monkeypatch.setattr(script.time, "sleep", lambda delay: None)
    monkeypatch.setattr("sys.argv", ["fetch_gap_data.py"])
    calls = []
    monkeypatch.setattr(
        script, "download", lambda path, url, headers, *args: calls.append((url, headers))
    )
    contact.write_text("first\nsecond")
    with pytest.raises(ValueError, match="one nonempty line"):
        script.main()
    assert not calls
    contact.write_text("Research person research@example.test")
    script.main()
    assert len(calls) == 20
    assert all(
        ("User-Agent" in headers) == url.startswith("https://www.sec.gov/")
        for url, headers in calls
    )


def test_retries_temporary_errors(monkeypatch, tmp_path):
    """Temporary server errors are retried at most three times."""
    responses = [Response(b"", {}), Response(b"", {}), Response(b"ok", {})]
    responses[0].status_code = 429
    responses[1].status_code = 503
    for response in responses:
        response.close = lambda: None
    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", lambda *a, **kw: responses.pop(0))
    monkeypatch.setattr("scripts.fetch_gap_data.time.sleep", lambda delay: None)
    download(tmp_path / "file", "https://example.test/file", {})
    assert not responses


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
