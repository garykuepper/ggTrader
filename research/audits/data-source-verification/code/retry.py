"""Retry and profile the eleven unverified or blocked data leads."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import logging
import posixpath
import re
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urldefrag, urljoin, urlsplit
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import fromstring
from xlrd import XLRDError

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import sha256_file
from ggTrader.utils.study import bootstrap, study_dir
from ggTrader.utils.xlsx_min import MAX_PART_BYTES, read_first_sheet

bootstrap(__file__)

from download import (
    BLOCKED_STATUSES,
    DownloadRecord,
    download_file,
    new_download_dir,
    write_manifest,
)
from runmeta import RunMeta
from sec_fetch import SecUserAgentMissing, download_sec_file
from table_profile import TableProfile, profile_csv, profile_parquet

DOWNLOAD_ROOT = Path("/media/thesix/ggTrader-data")
LOG = logging.getLogger(__name__)
DOWNLOAD_SLUG = "data-source-verification-phase4"
RESULT_NAME = "_phase4_retries.json"
MAX_ATTEMPTS = 2
ACCESS_STATUSES = BLOCKED_STATUSES | {402, 451}
DATA_SUFFIXES = {".csv", ".xls", ".xlsx", ".zip", ".json", ".parquet", ".gz"}
EIA_FUTURES_LABELS = {
    "eia-natgas": "Natural Gas Futures Contract 1",
    "eia-heating-oil": "New York Harbor No. 2 Heating Oil Future Contract 1",
}
USMPD_SHEETS = {"Statements", "Press Conferences", "Monetary Events", "Minutes"}
SPREADSHEET_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
ACCESS_PAGE = re.compile(
    r"<(?:title|h1)\b[^>]*>\s*(?:access denied|forbidden|sign in|log in|login|"
    r"payment required|too many requests|just a moment|attention required|"
    r"verify (?:that )?you are human|captcha)\b"
    r"|\bid=[\"'](?:challenge-form|captcha-form)[\"']",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AttemptRecord:
    """Summarize one landing or data request and its measured response."""

    lead_id: str
    url: str
    outcome: str
    http_status: int | None
    bytes: int
    sha256: str
    reason: str = ""


@dataclass(frozen=True)
class Lead:
    """Identify the exact publisher file to select, independent of page link order."""

    landing: str
    file_pattern: str = ""
    file_host: str = ""
    fallback: str = ""
    no_file_reason: str = "The landing page exposes no matching public data file."
    timeout: float = 60.0
    sec: bool = False


def _lead_plans() -> dict[str, Lead]:
    """Return the publisher file selection rules in audit order."""
    return {
        "eia-natgas": Lead(
            "https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm",
            r"NG_PRI_FUT_S1_D\.xls",
            "www.eia.gov",
            "https://www.eia.gov/dnav/ng/xls/NG_PRI_FUT_S1_D.xls",
        ),
        "eia-heating-oil": Lead(
            "https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm",
            r"PET_PRI_FUT_S1_D\.xls",
            "www.eia.gov",
            "https://www.eia.gov/dnav/pet/xls/PET_PRI_FUT_S1_D.xls",
        ),
        "bis-cbpol": Lead(
            "https://data.bis.org/bulkdownload",
            r"WS_CBPOL_csv_flat\.zip",
            "data.bis.org",
            "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip",
        ),
        "fraser-h15": Lead(
            "https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86",
            no_file_reason="FRASER indexes individual releases and links to FRED and the Board. "
            "The title page offers no bulk H.15 rate-observation file.",
            timeout=120.0,
        ),
        "marketparquet": Lead(
            "https://marketparquet.com/guides/free-historical-stock-data",
            r"\d{4}-\d{2}-\d{2}\.parquet",
            "marketparquet.com",
            "https://marketparquet.com/api/data/download/stock_daily/2026-12-10.parquet",
        ),
        "finra-reg-sho": Lead(
            "https://www.finra.org/filing-reporting/adf-regulation-sho-pilot-program",
            no_file_reason="FINRA says the January 2005 through August 2007 pilot files "
            "are available by email request. The page has no public download.",
        ),
        "osbap-bond-panel": Lead(
            "https://openbondassetpricing.com/data/",
            r"osbap_main_data_\d{4}\.zip",
            "github.com",
            "https://github.com/Alexander-M-Dickerson/osbap-site/releases/download/"
            "data-2026/osbap_main_data_2026.zip",
            timeout=120.0,
        ),
        "sffed-usmpd": Lead(
            "https://www.frbsf.org/research-and-insights/data-and-indicators/"
            "us-monetary-policy-event-study-database/",
            r"USMPD\.xlsx",
            "www.frbsf.org",
            "https://www.frbsf.org/wp-content/uploads/USMPD.xlsx?2026-12-10=",
        ),
        "turtletrader-futures": Lead(
            "https://www.turtletrader.com/hpd/",
            r"ho\.zip",
            "www.turtletrader.com",
            "https://www.turtletrader.com/cddata/ho.zip",
        ),
        "sec-edgar-logs": Lead(
            "https://www.sec.gov/data-research/sec-markets-data/edgar-log-file-data-sets",
            r"log\d{8}\.zip",
            "www.sec.gov",
            "https://www.sec.gov/dera/data/Public-EDGAR-log-file-data/2016/Qtr2/log20160630.zip",
            sec=True,
        ),
        "sec-nport": Lead(
            "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets",
            r"\d{4}q[1-4]_nport\.zip",
            "www.sec.gov",
            sec=True,
        ),
    }


class _DataLinks(HTMLParser):
    """Collect public HTTP(S) file URLs from anchors without running page scripts."""

    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.links: dict[str, None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Resolve and retain direct file anchors in source order."""
        href = dict(attrs).get("href") if tag == "a" else None
        if not href:
            return
        try:
            url = urldefrag(urljoin(self.base_url, href.strip())).url
            target = urlsplit(url)
            if (
                target.scheme in {"http", "https"}
                and target.hostname
                and not target.username
                and Path(target.path).suffix.lower() in DATA_SUFFIXES
            ):
                self.links[url] = None
        except ValueError:
            # Malformed anchors are not download candidates.
            return


def extract_data_links(html: str, base_url: str) -> list[str]:
    """Resolve distinct file anchors, including links with a download query."""
    parser = _DataLinks(base_url)
    parser.feed(html)
    parser.close()
    return list(parser.links)


def _terminal(attempt: AttemptRecord) -> bool:
    """Stop after a usable file or an access restriction."""
    return attempt.http_status in ACCESS_STATUSES or attempt.outcome in {"retrieved", "blocked"}


def run_retries(
    plans: Mapping[str, Sequence[str]],
    fetch: Callable[[str, str], AttemptRecord],
    *,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, list[AttemptRecord]]:
    """Try at most two candidates per lead, stopping at the first terminal result."""
    results: dict[str, list[AttemptRecord]] = {}
    for lead_id, urls in plans.items():
        attempts = results[lead_id] = []
        for url in islice(urls, min(MAX_ATTEMPTS, max(0, max_attempts))):
            attempt = fetch(lead_id, url)
            attempts.append(attempt)
            if _terminal(attempt):
                break
    return results


def _data_url(lead: Lead, html: str) -> str:
    """Use the publisher's matching direct link or the preverified publisher URL."""
    matches = []
    for url in extract_data_links(html, lead.landing):
        target = urlsplit(url)
        if (
            target.scheme == "https"
            and target.netloc == lead.file_host
            and re.fullmatch(lead.file_pattern, Path(target.path).name, re.IGNORECASE)
        ):
            if lead.sec:
                # Keep only the SEC dataset path, never page query or fragment data.
                if not re.fullmatch(r"/[A-Za-z0-9_./-]+", target.path):
                    continue
                url = f"https://{lead.file_host}{target.path}"
            matches.append(url)
    return max(matches, default=lead.fallback)


def _download_attempt(download: DownloadRecord) -> AttemptRecord:
    """Translate helper failures without incorporating response bodies or exception messages."""
    status = download.http_status
    if status in ACCESS_STATUSES:
        outcome, reason = "blocked", f"HTTP {status} stopped further attempts for this lead."
    elif download.complete and download.bytes:
        outcome, reason = "downloaded", ""
    elif download.complete:
        outcome, reason = "empty", "The server returned an empty response."
    else:
        error = download.error or "unknown"
        outcome, reason = {
            "TimeoutError": ("timeout", "The HTTP request exceeded the socket time limit."),
            "URLError": ("connection_error", "The HTTP client could not open the connection."),
            "html_not_data": ("html_not_data", "The file endpoint returned an HTML page."),
            "short_read": ("incomplete", "The body was shorter than its declared byte count."),
            "length_mismatch": ("incomplete", "The body exceeded its declared byte count."),
            "too_many_redirects": ("redirect_error", "The redirect limit was reached."),
            "SecUserAgentMissing": ("blocked", "The SEC request identity was unavailable locally."),
        }.get(error, ("http_error" if error.startswith("HTTP ") else "download_error", error))
    return AttemptRecord(
        download.source_id, download.url, outcome, status, download.bytes, download.sha256, reason
    )


def _fetch(lead_id: str, lead: Lead, url: str, path: Path) -> DownloadRecord:
    """Apply the SEC helper only to the two SEC leads."""
    if lead.sec:
        try:
            return download_sec_file(url, path, source_id=lead_id)
        except SecUserAgentMissing:
            return DownloadRecord(
                source_id=lead_id,
                url=url,
                path="",
                sha256="",
                bytes=0,
                expected_bytes=None,
                http_status=None,
                content_type="",
                complete=False,
                error="SecUserAgentMissing",
            )
    return download_file(url, path, source_id=lead_id, timeout=lead.timeout)


def _csv_profile(path: Path) -> TableProfile:
    """Use a recognized calendar column when the publisher supplies one."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.readline()
        delimiter = "|" if "|" in sample else "\t" if "\t" in sample else ","
        columns = next(csv.reader([sample], delimiter=delimiter), [])
    day = next(
        (
            name
            for name in columns
            if name.partition(":")[0].strip().casefold() in {"date", "time_period", "report_date"}
        ),
        None,
    )
    return profile_csv(path, date_column=day, delimiter=delimiter)


def _workbook_rows(path: Path, lead_id: str) -> Iterable[list[object]]:
    """Read the EIA futures sheet selected by its contract column."""
    import xlrd

    book = xlrd.open_workbook(path, on_demand=True)
    try:
        expected_label = EIA_FUTURES_LABELS[lead_id]
        for name in book.sheet_names():
            if not name.startswith("Data"):
                continue
            sheet = book.sheet_by_name(name)
            heading = next(
                (
                    i
                    for i in range(sheet.nrows)
                    if str(sheet.cell_value(i, 0)).strip().lower() == "date"
                ),
                None,
            )
            if heading is None:
                continue
            columns = sheet.row_values(heading)
            if not any(str(column).startswith(expected_label) for column in columns):
                continue
            yield columns
            for index in range(heading + 1, sheet.nrows):
                row = sheet.row_values(index)
                if sheet.cell_type(index, 0) == xlrd.XL_CELL_DATE:
                    row[0] = xlrd.xldate_as_datetime(row[0], book.datemode).date().isoformat()
                yield row
            return
        raise ValueError("workbook has no matching futures worksheet")
    finally:
        book.release_resources()


def _xlsx_profiles(path: Path, scratch: Path) -> dict[str, TableProfile]:
    """Profile all four event sheets, using the shared single-sheet reader for each."""

    def read_part(book: ZipFile, name: str) -> bytes:
        if book.getinfo(name).file_size > MAX_PART_BYTES:
            raise ValueError("workbook part exceeds the spreadsheet reader limit")
        return book.read(name)

    profiles = {}
    with ZipFile(path) as book:
        labels = fromstring(read_part(book, "xl/workbook.xml"))
        relations = fromstring(read_part(book, "xl/_rels/workbook.xml.rels"))
        targets = {link.attrib["Id"]: link.attrib["Target"] for link in relations}
        for sheet in labels.findall(".//{*}sheet"):
            name = sheet.attrib["name"]
            if name not in USMPD_SHEETS:
                continue
            target = targets[sheet.attrib[f"{SPREADSHEET_REL_NS}id"]]
            part = target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
            part = posixpath.normpath(part)
            view = io.BytesIO()
            with ZipFile(view, "w") as single:
                single.writestr("xl/worksheets/sheet1.xml", read_part(book, part))
                if "xl/sharedStrings.xml" in book.namelist():
                    single.writestr("xl/sharedStrings.xml", read_part(book, "xl/sharedStrings.xml"))
            rows = read_first_sheet(view.getvalue())
            if not rows or not rows[0] or rows[0][0] != "Date":
                raise ValueError("event sheet has no Date column")
            for row in rows[1:]:
                if row and re.fullmatch(r"\d{4,5}(?:\.\d+)?", row[0]):
                    day = datetime(1899, 12, 30) + timedelta(days=float(row[0]))
                    row[0] = day.date().isoformat()
            converted = scratch / "events.csv"
            with converted.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(rows)
            profiles[name] = _csv_profile(converted)
    if profiles.keys() != USMPD_SHEETS:
        raise ValueError("workbook lacks one or more USMPD event sheets")
    return profiles


def _parquet_profile(path: Path, lead_id: str) -> TableProfile:
    """Measure the dates of the vendor tables with established date fields."""
    return profile_parquet(
        path,
        date_column="date" if lead_id in {"marketparquet", "osbap-bond-panel"} else None,
        key_columns=("date", "symbol") if lead_id == "marketparquet" else (),
    )


def _turtle_profiles(path: Path, scratch: Path) -> dict[str, TableProfile]:
    """Combine the heating-oil contract files while preserving contract identity."""
    output = scratch / "turtle.csv"
    contracts = set()
    with ZipFile(path) as archive, output.open("w", newline="", encoding="utf-8") as formatted:
        writer = csv.writer(formatted)
        writer.writerow(
            ("contract", "date", "open", "high", "low", "close", "volume", "open_interest")
        )
        for member in archive.infolist():
            name = Path(member.filename).name
            if not re.fullmatch(r"HO\d{2}[A-Z]\.txt", name, re.IGNORECASE):
                continue
            contract = Path(name).stem.upper()
            contracts.add(contract)
            with archive.open(member) as source:
                for fields in csv.reader(io.TextIOWrapper(source, encoding="utf-8-sig")):
                    if not fields or fields[0].casefold() == "date":
                        continue
                    if len(fields) != 7:
                        raise ValueError("unexpected TurtleTrader row")
                    label = fields[0]
                    if label.isdecimal() and len(label) in {6, 8}:
                        day = datetime.strptime(label, "%Y%m%d" if len(label) == 8 else "%y%m%d")
                        label = day.date().isoformat()
                    writer.writerow([contract, label, *fields[1:]])
    return {
        f"{len(contracts)} heating-oil contract files": profile_csv(
            output, date_column="date", key_columns=("contract", "date")
        )
    }


def _nport_dates(path: Path, scratch: Path) -> dict[str, TableProfile]:
    """Measure SEC filing and report dates separately from the submitted values."""
    fields = ("FILING_DATE", "REPORT_ENDING_PERIOD", "REPORT_DATE")
    converted = scratch / "submission-dates.csv"
    with ZipFile(path) as archive, archive.open("SUBMISSION.tsv") as member:
        source = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig"), delimiter="\t")
        with converted.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for row in source:
                dates = []
                for field in fields:
                    label = row[field]
                    try:
                        label = datetime.strptime(label, "%d-%b-%Y").date().isoformat()
                    except ValueError:
                        pass
                    dates.append(label)
                writer.writerow(dates)
    return {
        f"SUBMISSION.tsv {field}": profile_csv(converted, date_column=field) for field in fields
    }


def _profiles(path: Path, lead_id: str, scratch: Path) -> dict[str, TableProfile]:
    """Profile tabular downloads while keeping the original bytes as evidence."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return {path.name: _parquet_profile(path, lead_id)}
    if suffix == ".xlsx":
        return _xlsx_profiles(path, scratch)
    if suffix == ".xls":
        converted = scratch / "worksheet.csv"
        with converted.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(_workbook_rows(path, lead_id))
        return {"futures worksheet": _csv_profile(converted)}
    if suffix == ".csv":
        return {path.name: _csv_profile(path)}
    if suffix not in {".zip", ".gz"}:
        raise ValueError("unsupported data format")
    if lead_id == "turtletrader-futures":
        return _turtle_profiles(path, scratch)

    profiles = {}
    if suffix == ".gz":
        extracted = scratch / "uncompressed.csv"
        with gzip.open(path, "rb") as source, extracted.open("wb") as target:
            shutil.copyfileobj(source, target)
        return {path.stem: _csv_profile(extracted)}

    with ZipFile(path) as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)
            if (
                member.is_dir()
                or member_path.name.startswith(".")
                or "__MACOSX" in member_path.parts
            ):
                continue
            member_suffix = member_path.suffix.lower()
            if member_suffix not in {".csv", ".tsv", ".parquet"}:
                continue
            # Use a controlled name instead of extracting an archive-supplied path.
            extracted = scratch / f"member{member_suffix}"
            with archive.open(member) as source, extracted.open("wb") as target:
                shutil.copyfileobj(source, target)
            if member_suffix == ".parquet":
                profile = _parquet_profile(extracted, lead_id)
            else:
                profile = _csv_profile(extracted)
            profiles[member.filename] = profile
    if lead_id == "sec-nport":
        profiles.update(_nport_dates(path, scratch))
    return profiles


def _profile_download(
    download: DownloadRecord, scratch: Path
) -> tuple[AttemptRecord, dict[str, TableProfile]]:
    """Measure a completed download and turn parse failures into recorded outcomes."""
    attempt = _download_attempt(download)
    if attempt.outcome != "downloaded":
        return attempt, {}
    try:
        profiles = _profiles(Path(download.path), download.source_id, scratch)
        if not any(profile.rows > 0 for profile in profiles.values()):
            raise ValueError("no table rows")
    except (
        ValueError,
        OSError,
        BadZipFile,
        XLRDError,
        csv.Error,
        KeyError,
        DefusedXmlException,
        ParseError,
    ) as error:
        return replace(
            attempt,
            outcome="profile_failed",
            reason=f"Downloaded bytes did not yield a measured table ({type(error).__name__}).",
        ), {}
    return replace(attempt, outcome="retrieved", reason="The file contains tabular data."), profiles


def _lead_result(
    attempts: Sequence[AttemptRecord], profiles: Mapping[str, TableProfile]
) -> dict[str, Any]:
    """Serialize attempts and their measured file profiles together."""
    return {
        "outcome": attempts[-1].outcome,
        "reason": attempts[-1].reason,
        "attempts": [asdict(attempt) for attempt in attempts],
        "profiles": {name: asdict(profile) for name, profile in profiles.items()},
    }


def _run_lead(
    lead_id: str, lead: Lead, directory: Path, downloads: list[DownloadRecord]
) -> dict[str, Any]:
    """Fetch a landing page and at most one publisher file, then measure it locally."""
    attempts: list[AttemptRecord] = []
    profiles: dict[str, TableProfile] = {}
    with TemporaryDirectory(dir=directory) as temporary:
        scratch = Path(temporary)
        landing_path = (scratch if lead.sec else directory) / f"{lead_id}-landing.html"
        landing = _fetch(lead_id, lead, lead.landing, landing_path)
        downloads.append(replace(landing, path="", sha256="") if lead.sec else landing)
        first = _download_attempt(downloads[-1])
        html = ""
        if first.outcome == "downloaded":
            html = landing_path.read_text(encoding="utf-8", errors="replace")
            if ACCESS_PAGE.search(html):
                first = replace(first, outcome="blocked", reason="The page shows an access prompt.")
            else:
                first = replace(first, outcome="landing_page", reason="The landing page responded.")
        attempts.append(first)

        url = "" if _terminal(first) else _data_url(lead, html)
        if url:
            name = Path(urlsplit(url).path).name
            path = directory / f"{lead_id}-{name}"
            download = _fetch(lead_id, lead, url, path)
            downloads.append(download)
            second, profiles = _profile_download(download, scratch)
            attempts.append(second)
        elif first.outcome == "landing_page":
            attempts[-1] = replace(first, outcome="no_public_file", reason=lead.no_file_reason)

    return _lead_result(attempts, profiles)


def _recover_downloads(directory: Path, lead_id: str) -> list[DownloadRecord]:
    """Recover only files published before interruption, without reissuing HTTP."""
    lead = _lead_plans()[lead_id]
    landing = directory / f"{lead_id}-landing.html"
    if lead.sec or not landing.is_file():
        raise ValueError("The interrupted lead has no recoverable landing file")
    html = landing.read_text(encoding="utf-8", errors="replace")
    url = _data_url(lead, html)
    path = directory / f"{lead_id}-{Path(urlsplit(url).path).name}"
    if not url or not path.is_file() or not path.stat().st_size or ACCESS_PAGE.search(html):
        raise ValueError("The interrupted lead has no completely published data file")
    # The download helper publishes the final filename only for complete HTTP 200 responses.
    return [
        DownloadRecord(
            lead_id,
            address,
            str(file),
            sha256_file(file),
            file.stat().st_size,
            None,
            200,
            "",
            True,
            None,
        )
        for address, file in ((lead.landing, landing), (url, path))
    ]


def _recover_checkpoint(
    state: dict[str, Any],
    downloads: list[DownloadRecord],
    checkpoint: Path,
    provenance: dict[str, Any],
) -> None:
    """Resume a stopped phase while preserving the original checkpoint and code binding."""
    if state["provenance"]["git_dirty"] or provenance["git_dirty"]:
        raise ValueError("Checkpoint recovery requires clean code provenance")
    directory = checkpoint.parent
    archive = directory / f"CHECKPOINT.{state['provenance']['git_sha']}.json"
    if not archive.exists():
        shutil.copyfile(checkpoint, archive)
    elif sha256_file(archive) != sha256_file(checkpoint):
        raise ValueError("A different checkpoint already exists for the original code binding")
    lead_id = state["active"]
    previous = state["leads"]
    initial_leads = list(previous)
    plans = _lead_plans()
    with TemporaryDirectory(dir=directory) as temporary:
        scratch = Path(temporary)
        if lead_id is not None:
            landing, data = _recover_downloads(directory, lead_id)
            attempted = replace(
                _download_attempt(landing),
                outcome="landing_page",
                reason="Recovered the published landing page after the profiling interruption.",
            )
            measured, profiles = _profile_download(data, scratch)
            previous[lead_id] = _lead_result([attempted, measured], profiles)
            downloads.extend((landing, data))

        # Verify the original bytes before replacing the first-sheet and missing-date profiles.
        for download in downloads:
            key = download.source_id
            if key not in {*EIA_FUTURES_LABELS, "bis-cbpol"} or not download.complete:
                continue
            if download.url == plans[key].landing or key not in previous:
                continue
            if sha256_file(Path(download.path)) != download.sha256:
                raise ValueError(f"The completed download for {key} has changed")
            measured, profiles = _profile_download(download, scratch)
            first = AttemptRecord(**previous[key]["attempts"][0])
            previous[key] = _lead_result([first, measured], profiles)

    state["resumed_from"] = {
        "provenance": state["provenance"],
        "checkpoint_path": str(archive),
        "checkpoint_sha256": sha256_file(archive),
        "completed_leads": initial_leads,
        "recovered_lead": lead_id,
    }
    state.update(
        active=None, provenance=provenance, downloads=[asdict(record) for record in downloads]
    )
    write_json(checkpoint, state, strict=True)


def _run(destination: Path, *, resume: bool = False, recover: bool = False) -> Path:
    """Run the phase and checkpoint completed leads outside the checkout."""
    today = date.today()
    provenance = binding(bootstrap(__file__))
    directory = (
        DOWNLOAD_ROOT / f"{DOWNLOAD_SLUG}-{today.isoformat()}"
        if resume or recover
        else new_download_dir(DOWNLOAD_ROOT, DOWNLOAD_SLUG, today)
    )
    checkpoint = directory / "CHECKPOINT.json"
    state: dict[str, Any] = {"provenance": provenance, "active": None, "leads": {}, "downloads": []}
    if resume or recover:
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if resume:
        if state["provenance"] != provenance:
            raise ValueError("Resume requires the original code binding")
        if state["active"] is not None:
            raise ValueError("A lead was interrupted. Review its files before resuming.")

    leads = state["leads"]
    downloads = [DownloadRecord(**row) for row in state["downloads"]]
    with RunMeta() as run:
        if recover:
            _recover_checkpoint(state, downloads, checkpoint, provenance)
        for lead_id, lead in _lead_plans().items():
            if lead_id in leads:
                continue
            state["active"] = lead_id
            write_json(checkpoint, state, strict=True)
            LOG.info("Checking %s", lead_id)
            leads[lead_id] = _run_lead(lead_id, lead, directory, downloads)
            LOG.info("%s: %s", lead_id, leads[lead_id]["outcome"])
            state["downloads"] = [asdict(record) for record in downloads]
            state["active"] = None
            write_json(checkpoint, state, strict=True)

        manifest = write_manifest(directory, downloads)
        manifest_hash = sha256_file(manifest)

    metadata = run.as_dict()
    metrics = {key: metadata.pop(key) for key in ("started_utc", "elapsed_s", "peak_rss_kib")}
    return write_json(
        destination / RESULT_NAME,
        {
            **metrics,
            "provenance": metadata,
            "download_directory": str(directory),
            "manifest_path": str(manifest),
            "manifest_sha256": manifest_hash,
            "max_attempts_per_lead": MAX_ATTEMPTS,
            "leads": leads,
            "resumed_from": state.get("resumed_from"),
        },
        strict=True,
    )


def run_phase_four(destination: Path) -> Path:
    """Write Phase 4 evidence to the study directory and return its JSON path."""
    return _run(destination)


def _finish_from(previous: Path, destination: Path) -> Path:
    """Profile the saved heating-oil archive and use the remaining EDGAR attempt."""
    result = json.loads(previous.read_text(encoding="utf-8"))
    directory = Path(result["download_directory"])
    manifest = Path(result["manifest_path"])
    if sha256_file(manifest) != result["manifest_sha256"]:
        raise ValueError("The prior download manifest has changed")
    downloads = [
        DownloadRecord(**record) for record in json.loads(manifest.read_text(encoding="utf-8"))
    ]
    turtle = next(
        record
        for record in downloads
        if record.source_id == "turtletrader-futures" and record.path.endswith(".zip")
    )
    old_turtle = result["leads"][turtle.source_id]
    if not turtle.complete or sha256_file(Path(turtle.path)) != turtle.sha256:
        raise ValueError("The saved TurtleTrader archive could not be verified")
    nport = next(
        record
        for record in downloads
        if record.source_id == "sec-nport" and record.complete and record.path.endswith(".zip")
    )
    if sha256_file(Path(nport.path)) != nport.sha256:
        raise ValueError("The saved Form N-PORT archive has changed")
    lead_id = "sec-edgar-logs"
    lead = _lead_plans()[lead_id]
    edgar = result["leads"][lead_id]
    if len(edgar["attempts"]) != 1 or edgar["outcome"] != "no_public_file":
        raise ValueError("The EDGAR lead has no remaining authorized attempt")

    with RunMeta() as run, TemporaryDirectory(dir=directory) as temporary:
        scratch = Path(temporary)
        measured, profiles = _profile_download(turtle, scratch)
        result["leads"][turtle.source_id] = _lead_result(
            [AttemptRecord(**old_turtle["attempts"][0]), measured], profiles
        )
        result["leads"][nport.source_id]["profiles"].update(
            {
                key: asdict(profile)
                for key, profile in _nport_dates(Path(nport.path), scratch).items()
            }
        )
        # Reserve the attempt before opening a request so a restart cannot issue it twice.
        snapshot = directory / "MANIFEST.before-final-checks.json"
        with snapshot.open("xb") as output:
            output.write(manifest.read_bytes())
        path = directory / f"{lead_id}-{Path(urlsplit(lead.fallback).path).name}"
        download = _fetch(lead_id, lead, lead.fallback, path)
        downloads.append(download)
        attempted, profiles = _profile_download(download, scratch)
        result["leads"][lead_id] = _lead_result(
            [AttemptRecord(**edgar["attempts"][0]), attempted], profiles
        )
        result["manifest_sha256"] = sha256_file(write_manifest(directory, downloads))

    result["final_checks"] = {
        **run.as_dict(),
        "previous_results_path": str(previous),
        "previous_results_sha256": sha256_file(previous),
        "previous_manifest_path": str(snapshot),
        "previous_manifest_sha256": sha256_file(snapshot),
        "offline_profiled_leads": [turtle.source_id, nport.source_id],
        "additional_attempt_lead": lead_id,
    }
    return write_json(destination / RESULT_NAME, result, strict=True)


def _build_parser() -> argparse.ArgumentParser:
    """Describe the retry and recovery modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true", help="resume a checkpoint between leads")
    modes.add_argument("--recover", action="store_true", help="recover an interrupted file offline")
    modes.add_argument("--finish-from", type=Path, help="complete the saved initial phase result")
    return parser


def main() -> int:
    """Run the phase against the public publisher pages."""
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    destination = args.destination or study_dir(__file__)
    result = (
        _finish_from(args.finish_from, destination)
        if args.finish_from
        else _run(destination, resume=args.resume, recover=args.recover)
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
