"""Stream audit downloads into a fresh directory and record their results."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from http.client import HTTPResponse
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ggTrader.utils.io import write_json

Opener = Callable[[Request, float], Any]

NEUTRAL_USER_AGENT = "ggTrader-data-audit/1.0"
BLOCKED_STATUSES = {401, 403, 429}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}
DATA_SUFFIXES = {".csv", ".gz", ".json", ".parquet", ".pdf", ".tsv", ".xls", ".xlsx", ".zip"}
CHUNK_BYTES = 1024 * 1024
HTML_PREFIX_BYTES = 4096
HTML_START = re.compile(rb"<(?:!doctype\s+html\b|html\b)", re.IGNORECASE)


@dataclass(frozen=True)
class DownloadRecord:
    """Result of one download attempt, with a digest for completed files."""

    source_id: str
    url: str
    path: str
    sha256: str
    bytes: int
    expected_bytes: int | None
    http_status: int | None
    content_type: str
    complete: bool
    error: str | None


class _NoRedirect(HTTPRedirectHandler):
    """Leave redirects to the caller so headers can be rebuilt for each hop."""

    def redirect_request(
        self, req: Request, fp: HTTPResponse, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        """Prevent urllib from forwarding the request and its headers."""
        return None


def new_download_dir(root: Path, slug: str, today: date) -> Path:
    """Create the dated directory and fail if it already exists."""
    directory = root / f"{slug}-{today.isoformat()}"
    directory.mkdir()
    return directory


def _open_hop(
    url: str,
    timeout: float,
    opener: Opener,
    headers_for: Callable[[str], Mapping[str, str]] | None,
) -> Any:
    """Open one HTTP hop and treat urllib's status errors as responses."""
    headers = dict(headers_for(url)) if headers_for is not None else {}
    target = urlsplit(url)
    host = target.hostname or ""
    if target.scheme != "https" or (host != "sec.gov" and not host.endswith(".sec.gov")):
        headers = {name: value for name, value in headers.items() if name.lower() != "user-agent"}
        headers["User-Agent"] = NEUTRAL_USER_AGENT
    request = Request(url, headers=headers)
    try:
        return opener(request, timeout)
    except HTTPError as response:
        return response


def download_file(
    url: str,
    dest: Path,
    *,
    source_id: str,
    headers_for: Callable[[str], Mapping[str, str]] | None = None,
    timeout: float = 60.0,
    opener: Opener | None = None,
    max_redirects: int = 5,
) -> DownloadRecord:
    """Download and hash a complete HTTP response without replacing an existing file."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)

    part = dest.with_name(dest.name + ".part")
    is_data = dest.suffix.lower() in DATA_SUFFIXES
    owns_part = False
    publishing = False
    digest = hashlib.sha256()
    prefix = bytearray()
    byte_count = 0
    expected_bytes = None
    status = None
    content_type = ""
    error = None
    hop_url = url
    try:
        with part.open("xb") as output:
            owns_part = True
            if opener is None:
                http = build_opener(_NoRedirect())
                http.addheaders = []

                def open_request(request: Request, timeout: float) -> Any:
                    return http.open(request, timeout=timeout)

                opener = open_request
            for _ in range(max_redirects + 1):
                if urlsplit(hop_url).scheme not in {"http", "https"}:
                    error = "invalid_url_scheme"
                    break
                with _open_hop(hop_url, timeout, opener, headers_for) as response:
                    status = int(response.status)
                    headers = {
                        name.lower(): value for name, value in (response.headers or {}).items()
                    }
                    content_type = headers.get("content-type", "").partition(";")[0].strip().lower()

                    if status in REDIRECT_STATUSES:
                        location = headers.get("location")
                        if not location:
                            error = "redirect_without_location"
                            break
                        hop_url = urljoin(hop_url, location)
                        continue
                    if status in BLOCKED_STATUSES:
                        error = f"blocked:HTTP {status}"
                        break
                    if status != 200:
                        error = f"HTTP {status}"
                        break

                    length = headers.get("content-length")
                    expected_bytes = int(length) if length is not None else None
                    if is_data and content_type == "text/html":
                        error = "html_not_data"
                        break

                    while chunk := response.read(CHUNK_BYTES):
                        byte_count += len(chunk)
                        if is_data and len(prefix) < HTML_PREFIX_BYTES:
                            prefix.extend(chunk[: HTML_PREFIX_BYTES - len(prefix)])
                            if HTML_START.match(prefix.removeprefix(b"\xef\xbb\xbf").lstrip()):
                                error = "html_not_data"
                                break
                        output.write(chunk)
                        digest.update(chunk)
                    if (
                        error is None
                        and expected_bytes is not None
                        and byte_count != expected_bytes
                    ):
                        error = "short_read" if byte_count < expected_bytes else "length_mismatch"
                    break
            else:
                error = "too_many_redirects"

        if error is None:
            # Publish atomically without overwriting a destination created during the download.
            publishing = True
            dest.hardlink_to(part)
    except Exception as exc:
        if isinstance(exc, FileExistsError) and (not owns_part or publishing):
            raise
        error = type(exc).__name__
    finally:
        if owns_part:
            part.unlink(missing_ok=True)

    complete = error is None
    return DownloadRecord(
        source_id=source_id,
        url=url,
        path=str(dest),
        sha256=digest.hexdigest() if complete else "",
        bytes=byte_count,
        expected_bytes=expected_bytes,
        http_status=status,
        content_type=content_type,
        complete=complete,
        error=error,
    )


def write_manifest(dest_dir: Path, records: Sequence[DownloadRecord]) -> Path:
    """Write one JSON row per attempt from the record fields."""
    return write_json(
        dest_dir / "MANIFEST.json", [asdict(record) for record in records], strict=True
    )
