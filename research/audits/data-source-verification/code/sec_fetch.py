"""Identify requests to SEC hosts using a contact line read at request time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from download import DownloadRecord, Opener, download_file

DEFAULT_CONTACT_PATH: Path = Path.home() / ".config" / "ggtrader" / "sec_contact"


class SecUserAgentMissing(RuntimeError):
    """The SEC contact file could not supply a single contact line."""


def load_contact_line(path: Path = DEFAULT_CONTACT_PATH) -> str:
    """Read the contact line or raise an error that identifies only the file name."""
    try:
        contact_line = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        contact_line = ""
    if not contact_line or "\n" in contact_line:
        raise SecUserAgentMissing(f"Missing or invalid SEC contact line in {path.name}")
    return contact_line


def sec_headers_for(contact_line: str) -> Callable[[str], dict[str, str]]:
    """Return a per-hop header builder scoped to HTTPS on SEC domains."""

    def headers_for(url: str) -> dict[str, str]:
        target = urlsplit(url)
        host = target.hostname or ""
        if target.scheme == "https" and (host == "sec.gov" or host.endswith(".sec.gov")):
            return {"User-Agent": contact_line}
        return {}

    return headers_for


def download_sec_file(
    url: str,
    dest: Path,
    *,
    source_id: str,
    contact_path: Path = DEFAULT_CONTACT_PATH,
    opener: Opener | None = None,
) -> DownloadRecord:
    """Download with SEC identification limited to approved request hosts."""
    contact_line = load_contact_line(contact_path)
    record = download_file(
        url, dest, source_id=source_id, headers_for=sec_headers_for(contact_line), opener=opener
    )
    # A server can echo request data in its response headers.
    if contact_line.lower() in record.content_type:
        return replace(record, content_type="")
    return record
