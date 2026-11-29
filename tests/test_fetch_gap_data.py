"""Tests for safe destinations and manifest updates without network access."""

import io
import json
import zipfile

import pytest
import requests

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
    """Replace an old partial file when the server sends the whole file."""
    url = "https://example.test/file"
    (tmp_path / "file.part").write_bytes(b"hel")
    (tmp_path / "file.part.json").write_text(
        json.dumps({"url": url, "validator": '"tag"', "total": 5})
    )
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(b"hello", {})
    )
    download(tmp_path / "file", url, {})
    assert (tmp_path / "file").read_bytes() == b"hello"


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
    assert not (tmp_path / "file.part").exists()


@pytest.mark.parametrize(
    "contents,metadata",
    [
        (b"", None),
        (b"", "bad"),
        (b"x", "bad"),
        (b"x", "[]"),
        (b"x", '{"url":"https://example.test/file","validator":42,"total":5}'),
        (b"x", '{"url":"wrong"}'),
        (b"x", '{"url":"https://example.test/file","validator":"W/weak","total":5}'),
        (b"hello", '{"url":"https://example.test/file","validator":"tag","total":2}'),
    ],
)
def test_unusable_partial_restarts(monkeypatch, tmp_path, contents, metadata):
    """Unusable partial data is removed before a fresh request."""
    (tmp_path / "file.part").write_bytes(contents)
    if metadata is not None:
        (tmp_path / "file.part.json").write_text(metadata)

    def get(url, *, headers, **kwargs):
        assert "Range" not in headers
        return Response(b"new", {})

    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", get)
    download(tmp_path / "file", "https://example.test/file", {})
    assert (tmp_path / "file").read_bytes() == b"new"
    assert not (tmp_path / "file.part.json").exists()


def test_complete_part_needs_no_request(monkeypatch, tmp_path):
    """A complete partial file is promoted without contacting the server."""
    (tmp_path / "file.part").write_bytes(b"hello")
    (tmp_path / "file.part.json").write_text(
        json.dumps({"url": "https://example.test/file", "total": 5})
    )

    def fail(*args, **kwargs):
        raise AssertionError("unexpected request")

    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", fail)
    download(tmp_path / "file", "https://example.test/file", {})
    assert (tmp_path / "file").read_bytes() == b"hello"


@pytest.mark.parametrize(
    "status,content_range,error",
    [(416, "", "Range rejected"), (206, "bytes 2-4/5", "safely resume")],
)
def test_bad_range_response(monkeypatch, tmp_path, status, content_range, error):
    """A rejected or incorrectly positioned range cannot be appended."""
    (tmp_path / "file.part").write_bytes(b"hel")
    (tmp_path / "file.part.json").write_text(
        json.dumps({"url": "https://example.test/file", "validator": "tag", "total": 5})
    )
    response = Response(b"lo", {"Content-Range": content_range})
    response.status_code = status
    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match=error):
        download(tmp_path / "file", "https://example.test/file", {})
    if status == 416:
        assert not (tmp_path / "file.part").exists()
        assert not (tmp_path / "file.part.json").exists()


@pytest.mark.parametrize("name", [None, "C:foo"])
def test_empty_or_drive_zip_rejected(monkeypatch, tmp_path, name):
    """Empty archives and drive-relative paths are unsafe."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        if name:
            archive.writestr(name, "x")
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(data.getvalue(), {})
    )
    with pytest.raises(ValueError):
        download(tmp_path / "file", "https://www.sec.gov/file", {})


def test_corrupt_central_directory_cleared(monkeypatch, tmp_path):
    """A ZIP with an intact end record but corrupt directory is removed."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("x", "x")
    body = data.getvalue().replace(b"PK\x01\x02", b"BAD!")
    assert zipfile.is_zipfile(io.BytesIO(body))
    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(body, {}))
    with pytest.raises(ValueError, match="Corrupt"):
        download(tmp_path / "file", "https://www.sec.gov/file", {})
    assert not (tmp_path / "file.part").exists()
    assert not (tmp_path / "file.part.json").exists()


def test_weak_etag_not_saved(monkeypatch, tmp_path):
    """A weak ETag cannot validate an interrupted range download."""
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get",
        lambda *a, **kw: Response(b"x", {"Content-Length": "2", "ETag": 'W/"x"'}),
    )
    with pytest.raises(RuntimeError, match="Incomplete"):
        download(tmp_path / "file", "https://example.test/file", {})
    assert json.loads((tmp_path / "file.part.json").read_text())["validator"] is None


def test_weak_etag_uses_last_modified(monkeypatch, tmp_path):
    """A date validator replaces a weak ETag on an interrupted download."""
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get",
        lambda *a, **kw: Response(
            b"x",
            {
                "Content-Length": "2",
                "ETag": 'W/"x"',
                "Last-Modified": "Wed, 21 Oct 2015 07:28:00 GMT",
            },
        ),
    )
    with pytest.raises(RuntimeError, match="Incomplete"):
        download(tmp_path / "file", "https://example.test/file", {})
    assert (
        json.loads((tmp_path / "file.part.json").read_text())["validator"]
        == "Wed, 21 Oct 2015 07:28:00 GMT"
    )


def test_bad_restart_length_preserves_partial(monkeypatch, tmp_path):
    """A bad full response cannot destroy a valid partial file."""
    part = tmp_path / "file.part"
    meta = tmp_path / "file.part.json"
    part.write_bytes(b"hel")
    original = json.dumps({"url": "https://example.test/file", "validator": "tag", "total": 5})
    meta.write_text(original)
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get",
        lambda *a, **kw: Response(b"bad", {"Content-Length": "3"}),
    )
    with pytest.raises(RuntimeError, match="Content-Length"):
        download(tmp_path / "file", "https://example.test/file", {}, 5)
    assert part.read_bytes() == b"hel"
    assert meta.read_text() == original


def test_unsupported_zip_clears_partial(monkeypatch, tmp_path):
    """An unsupported compression method is handled as an invalid ZIP."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("file", "data")
    monkeypatch.setattr(
        "scripts.fetch_gap_data.requests.get", lambda *a, **kw: Response(data.getvalue(), {})
    )

    def fail(self):
        raise NotImplementedError("unsupported compression")

    monkeypatch.setattr(zipfile.ZipFile, "testzip", fail)
    with pytest.raises(ValueError, match="Corrupt"):
        download(tmp_path / "file", "https://www.sec.gov/file", {})
    assert not (tmp_path / "file.part").exists()
    assert not (tmp_path / "file.part.json").exists()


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


def test_retry_after_and_exhaustion(monkeypatch, tmp_path):
    """Network errors and server errors share a bounded retry budget."""
    calls = []
    delays = []
    response = Response(b"", {"Retry-After": "100"})
    response.status_code = 503
    response.close = lambda: None

    def raise_status():
        raise requests.HTTPError("server error")

    response.raise_for_status = raise_status

    def get(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.Timeout("timeout")
        return response

    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", get)
    monkeypatch.setattr("scripts.fetch_gap_data.time.sleep", delays.append)
    with pytest.raises(requests.HTTPError):
        download(tmp_path / "file", "https://example.test/file", {})
    assert len(calls) == 3
    assert delays == [1, 60]


@pytest.mark.parametrize("retry_after", ["-2", "nan", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_retry_after_never_shortens_backoff(monkeypatch, tmp_path, retry_after):
    """An invalid or past retry time cannot shorten the normal wait."""
    responses = [Response(b"", {"Retry-After": retry_after}), Response(b"ok", {})]
    responses[0].status_code = 429
    responses[0].close = lambda: None
    delays = []
    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", lambda *a, **kw: responses.pop(0))
    monkeypatch.setattr("scripts.fetch_gap_data.time.sleep", delays.append)
    download(tmp_path / "file", "https://example.test/file", {})
    assert delays == [1]


def test_mount_check(monkeypatch):
    """Do not create output when the destination is not mounted."""
    import scripts.fetch_gap_data as script

    monkeypatch.setattr("sys.argv", ["fetch_gap_data.py"])
    monkeypatch.setattr(script.os.path, "ismount", lambda path: False)
    with pytest.raises(RuntimeError, match="not mounted"):
        script.main()


def test_sec_redirect_is_not_followed(monkeypatch, tmp_path):
    """A redirect cannot forward the SEC contact to another host."""
    response = Response(b"", {"Location": "https://other.test/"})
    response.status_code = 302

    def get(url, *, headers, **kwargs):
        assert kwargs["allow_redirects"] is False
        return response

    monkeypatch.setattr("scripts.fetch_gap_data.requests.get", get)
    with pytest.raises(RuntimeError, match="redirect"):
        download(tmp_path / "file", "https://www.sec.gov/file", {"User-Agent": "contact"})


def test_main_continues_after_quarter_failure(monkeypatch, tmp_path, capsys):
    """One bad quarter does not prevent subsequent SEC requests."""
    import scripts.fetch_gap_data as script

    contact = "Private contact private@example.test"
    contact_file = tmp_path / "contact"
    contact_file.write_text(contact)
    monkeypatch.setattr(script, "CONTACT", contact_file)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script.os.path, "ismount", lambda path: True)
    monkeypatch.setattr(script.time, "sleep", lambda delay: None)
    monkeypatch.setattr("sys.argv", ["fetch_gap_data.py"])
    calls = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("master.idx", "ok")

    def get(url, *, headers, **kwargs):
        calls.append(url)
        if url.startswith("https://www.sec.gov/"):
            assert kwargs["allow_redirects"] is False
            return Response(b"bad" if len(calls) == 3 else buffer.getvalue(), {})
        return Response(b"academic", {})

    monkeypatch.setattr(script.requests, "get", get)
    monkeypatch.setattr(script, "CHECKSUMS", {})
    # Override only the academic downloads' expected sizes; exercise real SEC downloads.
    original = script.download

    def download_without_academic_sizes(path, url, headers, expected_size=None):
        return original(
            path,
            url,
            headers,
            None if not url.startswith("https://www.sec.gov/") else expected_size,
        )

    monkeypatch.setattr(script, "download", download_without_academic_sizes)
    with pytest.raises(SystemExit, match="Failed downloads") as failure:
        script.main()
    assert len(calls) == 20
    sec = tmp_path / "sec-index"
    assert not (sec / "1994-Q3-master.zip.part").exists()
    assert not (sec / "1994-Q3-master.zip.part.json").exists()
    assert len(list(sec.glob("*.zip"))) == 17
    captured = capsys.readouterr()
    assert contact not in captured.out + captured.err + str(failure.value)


def test_big_file_failure_does_not_skip_other_items(monkeypatch, tmp_path, capsys):
    """An academic download failure leaves later files and SEC quarters runnable."""
    import scripts.fetch_gap_data as script

    contact = "secret contact example@test.invalid"
    contact_file = tmp_path / "contact"
    contact_file.write_text(contact)
    monkeypatch.setattr(script, "CONTACT", contact_file)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script.os.path, "ismount", lambda path: True)
    monkeypatch.setattr(script.time, "sleep", lambda delay: None)
    monkeypatch.setattr("sys.argv", ["fetch_gap_data.py"])
    monkeypatch.setattr(script, "CHECKSUMS", {})
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("master.idx", "ok")
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if url == script.SPREAD_URL:
            raise ValueError(f"bad academic file {contact}")
        if url == script.PREDICTORS_URL:
            return Response(b"bad size", {"Content-Length": "8"})
        return Response(data.getvalue(), {})

    monkeypatch.setattr(script.requests, "get", get)
    with pytest.raises(SystemExit) as failure:
        script.main()
    assert len(calls) == 20
    assert len(list((tmp_path / "sec-index").glob("*.zip"))) == 18
    assert "ValueError" in str(failure.value)
    captured = capsys.readouterr()
    assert contact not in str(failure.value) + captured.out + captured.err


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
