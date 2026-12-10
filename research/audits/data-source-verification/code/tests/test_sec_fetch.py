"""Check where SEC request identification goes and what records retain."""

from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import HTTPSHandler, Request
from urllib.response import addinfourl

import pytest
from download import NEUTRAL_USER_AGENT, write_manifest
from sec_fetch import SecUserAgentMissing, download_sec_file, load_contact_line, sec_headers_for

pytestmark = pytest.mark.study
URL = "https://www.sec.gov/data.csv"


def test_contact_sent_only_to_sec_hosts() -> None:
    headers_for = sec_headers_for("c")

    assert headers_for("https://www.sec.gov/x") == {"User-Agent": "c"}
    assert headers_for("https://sec.gov/x") == {"User-Agent": "c"}
    assert headers_for("https://example.com/x") == {}
    assert headers_for("https://sec.gov.evil.com/x") == {}
    assert headers_for("https://www.sec.gov@example.com/x") == {}
    assert headers_for("http://www.sec.gov/x") == {}


def test_redirect_off_sec_drops_contact(tmp_path: Path) -> None:
    contact = tmp_path / "sec_contact"
    contact.write_text("test-contact\n")
    target = "https://example.invalid/data.csv"
    headers = Message()
    headers["Location"] = target
    redirect = HTTPError(URL, 302, "Found", headers, BytesIO())
    opener = Mock(side_effect=[redirect, addinfourl(BytesIO(b"abc"), {}, target, 200)])

    record = download_sec_file(
        URL, tmp_path / "data.csv", source_id="sec", contact_path=contact, opener=opener
    )

    assert record.complete
    first_request, second_request = [call.args[0] for call in opener.call_args_list]
    assert first_request.get_header("User-agent") == "test-contact"
    assert second_request.full_url == target
    assert second_request.get_header("User-agent") == NEUTRAL_USER_AGENT


def test_default_opener_rebuilds_headers_after_sec_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contact = tmp_path / "sec_contact"
    contact.write_text("test-contact\n")
    target = "https://example.invalid/data.csv"
    requests: list[Request] = []
    headers = Message()
    headers["Location"] = target

    def open_https(handler: HTTPSHandler, request: Request) -> addinfourl:
        requests.append(request)
        if request.full_url == URL:
            redirect = addinfourl(BytesIO(), headers, URL, 302)
            redirect.msg = "Found"
            return redirect
        response = addinfourl(BytesIO(b"abc"), Message(), target, 200)
        response.msg = "OK"
        return response

    monkeypatch.setattr(HTTPSHandler, "https_open", open_https)

    record = download_sec_file(URL, tmp_path / "data.csv", source_id="sec", contact_path=contact)

    assert record.complete
    assert [request.full_url for request in requests] == [URL, target]
    assert [(request.get_method(), request.data, request.timeout) for request in requests] == [
        ("GET", None, 60.0),
        ("GET", None, 60.0),
    ]
    assert [request.get_header("User-agent") for request in requests] == [
        "test-contact",
        NEUTRAL_USER_AGENT,
    ]


def test_contact_absent_from_record_manifest_and_errors(tmp_path: Path) -> None:
    contact = tmp_path / "sec_contact"
    contact.write_text("secret-line")
    headers = Message()
    headers["Content-Type"] = "text/secret-line"
    opener = Mock(
        side_effect=[
            HTTPError(URL, 403, "secret-line", headers, BytesIO()),
            TimeoutError("secret-line"),
            FileExistsError("secret-line"),
            HTTPError(URL, 401, "secret-line", None, BytesIO()),
        ]
    )

    records = [
        download_sec_file(
            URL,
            tmp_path / f"data-{index}.csv",
            source_id="sec",
            contact_path=contact,
            opener=opener,
        )
        for index in range(4)
    ]
    manifest = write_manifest(tmp_path, records)

    assert [record.error for record in records] == [
        "blocked:HTTP 403",
        "TimeoutError",
        "FileExistsError",
        "blocked:HTTP 401",
    ]
    assert all("secret-line" not in repr(record) for record in records)
    assert "secret-line" not in manifest.read_text()


@pytest.mark.parametrize("contents", [None, "", " \n"])
def test_missing_contact_file_raises_without_contents(tmp_path: Path, contents: str | None) -> None:
    contact = tmp_path / "sec_contact"
    if contents is not None:
        contact.write_text(contents)

    with pytest.raises(SecUserAgentMissing) as error:
        load_contact_line(contact)

    assert contact.name in str(error.value)
    assert str(contact) not in str(error.value)
