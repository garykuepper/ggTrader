"""Inspect bounded samples and file listings for prospective research data sources."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import subprocess
import tempfile
import zlib
from dataclasses import dataclass
from datetime import date, datetime
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

MAX_LEAD_BYTES = 1_048_576
HF_SAMPLE_BYTES = 524_288
DEFAULT_HELD_SCHEMAS = Path(
    "/media/thesix/ggTrader-data/market-data/crsp-kaggle/parquet_schemas.json"
)
HUGGING_FACE = "https://huggingface.co"
ACCESS_BLOCK_STATUSES = {"HTTP 401", "HTTP 403", "HTTP 429"}
BLOCKED = "Blocked / Missing Needed Fields"
HTML_RESPONSE = "HTML response. No data file was retrieved."
HTML_ACCESS_DENIED = "HTML response indicates an access block."
UNVERIFIED = "Unverified / Missing Needed Fields"
PARTIAL = "Downloadable / Partial"
HAS_FIELDS = "Downloadable + Has Needed Fields"
HTML_START = re.compile(rb"^(?:<!--.*?-->\s*)*<(?:!doctype\s+html\b|html\b|head\b|body\b)", re.S)
# Match page-level signals without mistaking a navigation link for a login wall.
HTML_ACCESS_BLOCK = re.compile(
    rb"<(?:title|h[1-6]|p|body|html)\b[^>]*>\s*(?:please\s+)?"
    rb"(?:access[\s-]+denied|captcha|verify (?:that )?you are human|"
    rb"sign[\s-]*in|log[\s-]*in|authentication required)\b"
    rb"""|<input\b[^>]*\btype\s*=\s*["']?password\b""",
    re.IGNORECASE,
)
DATA_EXTENSIONS = (".csv", ".tsv", ".csv.gz", ".tsv.gz", ".parquet", ".zip")
REQUIRED_SAMPLE_FIELDS = {
    "bis-cbpol": {"time_period", "obs_value"},
    "cboe-vix3m": {"date", "close"},
    "chicagofed-nfci": {"friday_of_week", "nfci", "anfci"},
}


@dataclass(frozen=True)
class LeadSpec:
    """Identify a remote lead and the source to probe."""

    lead_id: str
    family: str
    kind: str
    target: str
    notes: str


@dataclass
class LeadProbeResult:
    """Record what the probe actually retrieved and inspected."""

    lead_id: str
    family: str
    downloadable: bool
    status: str
    columns: list[str]
    sample_rows: int
    date_span: str
    size_info: str
    verdict: str
    error: str | None = None


DEFAULT_LEADS: tuple[LeadSpec, ...] = (
    LeadSpec(
        "marketparquet",
        "equity",
        "http",
        "https://marketparquet.com/guides/free-historical-stock-data",
        "Historical equity prices",
    ),
    LeadSpec(
        "jwigginton-sp500-eps",
        "equity",
        "huggingface",
        "jwigginton/earnings-estimate-sp500",
        "S&P 500 earnings estimates",
    ),
    LeadSpec(
        "chuyin-eps",
        "equity",
        "huggingface",
        "chuyin0321/earnings-estimate-stocks",
        "Stock earnings estimates",
    ),
    LeadSpec(
        "equitai-pit-scores",
        "equity",
        "kaggle",
        "equitai/point-in-time-us-equity-fundamental-scores",
        "Fundamental scores",
    ),
    LeadSpec(
        "finzdata-2008-delisted",
        "equity",
        "kaggle",
        "finzdata/us-stocks-2008-2009-with-delisted-companies",
        "2008–2009 delisted stocks",
    ),
    LeadSpec(
        "meliodaz-daily-crsp",
        "equity",
        "kaggle",
        "meliodaz/daily-crsp-df",
        "Check companions for volume, DLRET, and DSENAMES",
    ),
    LeadSpec(
        "meliodaz-crsp-68-24",
        "equity",
        "kaggle",
        "meliodaz/crsp-with-mkt-ret-68-24",
        "Compare against locally held CRSP files",
    ),
    LeadSpec(
        "options-dataset-hist",
        "equity",
        "github",
        "https://api.github.com/repos/anahatsingh-ui/options-dataset-hist/contents",
        "Options repository listing",
    ),
    LeadSpec(
        "dolthub-options",
        "equity",
        "http",
        "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?q=SHOW+TABLES",
        "Options table listing",
    ),
    LeadSpec(
        "finra-reg-sho",
        "equity",
        "http",
        "https://www.finra.org/filing-reporting/adf-regulation-sho-pilot-program",
        "Reg SHO pilot",
    ),
    LeadSpec(
        "osbap-bond-panel",
        "etf-bond",
        "http",
        "https://openbondassetpricing.com/",
        "Open Source Bond Asset Pricing",
    ),
    LeadSpec(
        "wikimedia-pageviews",
        "etf-attention",
        "http",
        "https://dumps.wikimedia.org/other/pageviews/2026/2026-11/pageviews-20261102-120000.gz",
        "Hourly pageviews",
    ),
    LeadSpec(
        "sec-edgar-logs",
        "etf-attention",
        "http",
        "https://www.sec.gov/data-research/sec-markets-data/edgar-log-file-data-sets",
        "EDGAR access logs",
    ),
    LeadSpec(
        "gdelt-v2",
        "etf-attention",
        "http",
        "http://data.gdeltproject.org/gdeltv2/lastupdate.txt",
        "Latest GDELT file manifest",
    ),
    LeadSpec(
        "sec-nport",
        "etf-attention",
        "http",
        "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets",
        "Fund filings",
    ),
    LeadSpec(
        "brauer-fx-etf-pdf",
        "etf-attention",
        "http",
        "https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf",
        "Paper needed for the forecast-direction check",
    ),
    LeadSpec(
        "peru-gdp-zenodo",
        "macro",
        "http",
        "https://zenodo.org/api/records?q=Peru+GDP+real-time",
        "Real-time GDP archive search",
    ),
    LeadSpec(
        "sffed-usmpd",
        "macro",
        "http",
        "https://www.frbsf.org/research-and-insights/data-and-indicators/"
        "us-monetary-policy-event-study-database/",
        "Monetary policy event study database",
    ),
    LeadSpec(
        "cboe-vix3m",
        "macro",
        "http",
        "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
        "Daily VIX3M",
    ),
    LeadSpec(
        "fraser-h15",
        "macro",
        "http",
        "https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86",
        "H.15 rate releases",
    ),
    LeadSpec(
        "chicagofed-nfci",
        "macro",
        "http",
        "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv",
        "Chicago Fed NFCI and ANFCI weekly series",
    ),
    LeadSpec(
        "bis-cbpol",
        "futures-fx",
        "http",
        "https://data.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.US?"
        "lastNObservations=5&format=csv",
        "Central bank policy rates",
    ),
    LeadSpec(
        "eia-natgas",
        "futures-fx",
        "http",
        "https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm",
        "Natural gas futures",
    ),
    LeadSpec(
        "eia-heating-oil",
        "futures-fx",
        "http",
        "https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm",
        "Crude oil and No. 2 heating oil futures",
    ),
    LeadSpec(
        "turtletrader-futures",
        "futures-fx",
        "http",
        "https://www.turtletrader.com/hpd/",
        "Historical futures prices",
    ),
)


class _NoRedirect(HTTPRedirectHandler):
    """Leave redirect bodies unread so each hop stays within the sample budget."""

    def redirect_request(
        self, req: Request, fp: HTTPResponse, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        """Leave a redirect to the caller."""
        return None


def _open_sample(request: Request, timeout: float) -> HTTPResponse:
    """Follow HTTP redirects by closing each response before requesting the next."""
    opener = build_opener(_NoRedirect())
    for hop in range(6):
        try:
            return opener.open(request, timeout=timeout)
        except HTTPError as exc:
            location = exc.headers.get("Location", "")
            target = urljoin(request.full_url, location)
            if (
                hop == 5
                or exc.code not in {301, 302, 303, 307, 308}
                or not location
                or urlsplit(target).scheme not in {"http", "https"}
            ):
                raise
            exc.close()
            request = Request(
                target, headers={k: v for k, v in request.headers.items() if k.lower() != "host"}
            )
    raise RuntimeError("Unreachable redirect loop")


# Keep the URL opener patchable while using a study-local redirect policy.
urllib = SimpleNamespace(request=SimpleNamespace(urlopen=_open_sample))


@dataclass(frozen=True)
class _Sample:
    """Hold the evidence from one bounded response."""

    status: str
    raw: bytes
    size_info: str
    truncated: bool = False
    error: str | None = None


def _read_sample(url: str, max_bytes: int, timeout: float) -> _Sample:
    """Read at most the advertised range, including when the host ignores it."""
    if not 0 < max_bytes <= MAX_LEAD_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_LEAD_BYTES}")
    if urlsplit(url).scheme not in {"http", "https"}:
        return _Sample("Invalid URL", b"", "", error="Expected an HTTP or HTTPS URL")
    request = Request(
        url,
        headers={
            "Accept-Encoding": "identity",
            "Range": f"bytes=0-{max_bytes - 1}",
            "User-Agent": "ggTrader research data availability audit",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            status = f"HTTP {resp.status}"
            if resp.status not in {200, 206}:
                return _Sample(status, b"", "", error="Host declined the sample")
            raw = resp.read(max_bytes)
            length_text = resp.headers.get("Content-Length", "")
            length = int(length_text) if length_text.isascii() and length_text.isdecimal() else 0
            content_range = resp.headers.get("Content-Range", "")
            range_match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
            if resp.status == 206 and (not range_match or range_match[1] != "0"):
                return _Sample(status, b"", "", error="Unexpected Content-Range for prefix")
            size = range_match[3] if range_match else length
            truncated = (
                len(raw) == max_bytes
                or length > max_bytes
                or bool(range_match and (size == "*" or int(size) > len(raw)))
            )
            size_info = f"{len(raw):,} bytes sampled"
            if size and size != "*":
                size_info += f" of {int(size):,} bytes"
            if truncated:
                size_info += " (bounded prefix)"
            error = None
            media_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if media_type == "text/html" or looks_like_html(raw):
                error = _html_sample_error(raw)
            elif not raw:
                error = "Empty response"
            return _Sample(status, raw, size_info, truncated, error)
    except HTTPError as exc:
        exc.close()
        return _Sample(f"HTTP {exc.code}", b"", "", error=str(exc.reason))
    except (OSError, HTTPException, ValueError) as exc:
        error = str(exc.reason) if isinstance(exc, URLError) else str(exc)
        return _Sample("HTTP request failed", b"", "", error=error)


def looks_like_html(raw: bytes) -> bool:
    """Recognize HTML documents before trying to parse dataset headers."""
    prefix = raw[:4096].removeprefix(b"\xef\xbb\xbf").lstrip().lower()
    return HTML_START.match(prefix) is not None


def _html_sample_error(raw: bytes) -> str:
    """Describe an HTML response using any access-block indicators in the sample."""
    return HTML_ACCESS_DENIED if HTML_ACCESS_BLOCK.search(raw) else HTML_RESPONSE


def _delimited_rows(raw: bytes, truncated: bool) -> list[list[str]]:
    """Read complete delimited records from a UTF-8 text prefix."""
    if truncated and not raw.endswith(b"\n"):
        raw = raw.rpartition(b"\n")[0]
    if b"\x00" in raw or looks_like_html(raw):
        return []
    try:
        lines = raw.decode("utf-8-sig", errors="replace").splitlines(keepends=True)
        for index, line in enumerate(lines):
            if line.strip():
                break
        else:
            return []
        if not re.match(r'[\w"]', line.lstrip()) or "\ufffd" in line:
            return []
        delimiter = max((",", "\t", "|"), key=line.count)
        reader = csv.reader(lines[index:], delimiter=delimiter, strict=True)
        columns = [name.strip() for name in next(reader)]
        if len(columns) < 2 or not all(columns):
            return []
    except csv.Error:
        return []
    rows = [columns]
    try:
        rows.extend(row for row in reader if len(row) == len(columns))
    except csv.Error:
        # A prefix can end inside a quoted field.
        pass
    return rows


def extract_csv_header(raw: bytes) -> list[str]:
    """Read column names from CSV, TSV, or pipe-delimited sample text."""
    rows = _delimited_rows(raw, truncated=False)
    return rows[0] if rows else []


def _sample_dates(columns: list[str], rows: list[list[str]]) -> str:
    """Describe dates observed in sampled rows, when there is a date column."""
    date_headers = {
        "date",
        "datetime",
        "friday_of_week",
        "pricedate",
        "time_period",
        "timestamp",
        "trade_date",
        "yyyymm",
    }
    index = next((i for i, col in enumerate(columns) if col.lower() in date_headers), None)
    if index is None:
        return ""
    dates: list[date] = []
    for row in rows:
        value = row[index].strip()
        try:
            if len(value) == 6 and value.isascii() and value.isdecimal():
                dates.append(date(int(value[:4]), int(value[4:]), 1))
            elif "/" in value:
                dates.append(datetime.strptime(value, "%m/%d/%Y").date())
            else:
                dates.append(date.fromisoformat(value[:10]))
        except ValueError:
            continue
    if not dates:
        return ""
    first, last = min(dates), max(dates)
    return str(first) if first == last else f"{first} to {last}"


def _inspect_payload(
    raw: bytes, truncated: bool, lead: LeadSpec
) -> tuple[list[str], int, str, str, str | None]:
    """Identify the format and return sample columns, row count, dates, and evidence."""
    if raw.startswith(b"\x1f\x8b"):
        try:
            inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw = inflater.decompress(raw, MAX_LEAD_BYTES)
            truncated = truncated or not inflater.eof
        except zlib.error as exc:
            return [], 0, "", "gzip", f"Invalid gzip sample: {exc}"
        if looks_like_html(raw):
            return [], 0, "", "gzip text", _html_sample_error(raw)
        if lead.lead_id == "wikimedia-pageviews":
            match = re.search(r"pageviews-(\d{8})-", lead.target)
            day = _sample_dates(["date"], [[match[1]]]) if match else ""
            lines = raw.split(b"\n")
            count = sum(
                len(fields) == 4 and all(value.isdigit() for value in fields[2:])
                for line in lines[:-1]
                if (fields := line.split())
            )
            columns = ["project", "page_title", "views", "response_bytes"] if count else []
            return columns, count, day if count else "", "gzip pageviews", None
        rows = _delimited_rows(raw, truncated)
        detail = "gzip text"
    elif raw.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        rows = []
        try:
            with ZipFile(io.BytesIO(raw)) as archive:
                files = [entry for entry in archive.infolist() if not entry.is_dir()]
                names = ", ".join(entry.filename for entry in files[:8])
                detail = f"ZIP members ({len(files)}): {names}"
                for entry in files:
                    if entry.file_size <= MAX_LEAD_BYTES and entry.filename.lower().endswith(
                        (".csv", ".tsv")
                    ):
                        with archive.open(entry) as member:
                            rows = _delimited_rows(member.read(MAX_LEAD_BYTES), truncated=False)
                        break
        except (BadZipFile, EOFError, RuntimeError, OSError, ValueError, zlib.error) as exc:
            detail = "ZIP prefix; member index outside sample" if truncated else "ZIP"
            return [], 0, "", detail, None if truncated else str(exc)
    elif raw.startswith(b"PAR1"):
        if not raw.endswith(b"PAR1") or len(raw) < 12:
            return [], 0, "", "Parquet signature; footer not in sample", None
        from pyarrow import ArrowInvalid
        from pyarrow.parquet import ParquetFile

        try:
            parquet = ParquetFile(io.BytesIO(raw))
        except (ArrowInvalid, OSError) as exc:
            return [], 0, "", "Parquet signature; footer unreadable", str(exc)
        return parquet.schema_arrow.names, 0, "", "Parquet footer inspected", None
    elif raw.startswith(b"%PDF-"):
        if b"%%EOF" not in raw[-1024:]:
            return [], 0, "", "PDF signature; complete PDF required for text check", None
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            pdf = PdfReader(io.BytesIO(raw))
            first_page = pdf.pages[0].extract_text().strip() if pdf.pages else ""
        except (PyPdfError, OSError, ValueError, zlib.error) as exc:
            return [], 0, "", "PDF signature; text unreadable", str(exc)
        detail = "PDF first-page text available" if first_page else "PDF has no first-page text"
        return [], 0, "", detail, None
    elif raw.lstrip().startswith((b"{", b"[")):
        if truncated:
            return [], 0, "", "JSON-like prefix; complete document not sampled", None
        try:
            json.loads(raw)
        except (ValueError, RecursionError) as exc:
            return [], 0, "", "Invalid JSON response", str(exc)
        return [], 0, "", "JSON response; data schema not inspected", None
    else:
        rows = _delimited_rows(raw, truncated)
        detail = "Delimited text" if rows else "Unstructured sample; no header verified"
    if not rows:
        return [], 0, "", detail, None
    columns, *data = rows
    return columns, len(data), _sample_dates(columns, data), detail, None


def _unavailable(lead: LeadSpec, status: str, error: str, size_info: str = "") -> LeadProbeResult:
    """Report a failed probe without inventing schema or row evidence."""
    verdict = (
        BLOCKED if status in ACCESS_BLOCK_STATUSES or error == HTML_ACCESS_DENIED else UNVERIFIED
    )
    return LeadProbeResult(
        lead.lead_id, lead.family, False, status, [], 0, "", size_info, verdict, error
    )


def probe_http_sample(
    lead: LeadSpec, max_bytes: int = 262_144, timeout: float = 20.0
) -> LeadProbeResult:
    """Inspect a bounded HTTP sample without treating HTML as downloadable data."""
    return _inspect_sample(lead, _read_sample(lead.target, max_bytes, timeout))


def _inspect_sample(lead: LeadSpec, sample: _Sample) -> LeadProbeResult:
    """Turn sampled bytes and source evidence into a lead result."""
    if sample.error is not None:
        return _unavailable(lead, sample.status, sample.error, sample.size_info)
    if looks_like_html(sample.raw):
        return _unavailable(lead, sample.status, _html_sample_error(sample.raw), sample.size_info)
    columns, row_count, dates, detail, error = _inspect_payload(sample.raw, sample.truncated, lead)
    required = REQUIRED_SAMPLE_FIELDS.get(lead.lead_id)
    verdict = (
        HAS_FIELDS
        if required and row_count and required <= {c.lower() for c in columns}
        else PARTIAL
    )
    if error in {HTML_ACCESS_DENIED, HTML_RESPONSE} or detail == "Invalid JSON response":
        return _unavailable(lead, sample.status, error or detail, sample.size_info)
    return LeadProbeResult(
        lead.lead_id,
        lead.family,
        True,
        sample.status,
        columns,
        row_count,
        dates,
        f"{sample.size_info}; {detail}",
        verdict,
        error,
    )


def probe_huggingface_lead(
    lead: LeadSpec, max_bytes: int = 524_288, timeout: float = 20.0
) -> LeadProbeResult:
    """Inspect one data file selected from a bounded Hugging Face tree listing."""
    if not 0 < max_bytes <= HF_SAMPLE_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {HF_SAMPLE_BYTES}")
    repo = quote(lead.target, safe="/")
    tree = _read_sample(
        f"{HUGGING_FACE}/api/datasets/{repo}/tree/main?recursive=true", HF_SAMPLE_BYTES, timeout
    )
    if tree.error is not None:
        return _unavailable(lead, tree.status, tree.error, tree.size_info)
    try:
        entries = json.loads(tree.raw)
    except (ValueError, RecursionError) as exc:
        return _unavailable(
            lead, tree.status, f"Tree listing could not be parsed: {exc}", tree.size_info
        )
    if not isinstance(entries, list):
        return _unavailable(lead, tree.status, "Expected an array of repository entries")
    files = [
        (entry["size"], entry["path"])
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and isinstance(entry.get("path"), str)
        and entry["path"].lower().endswith(DATA_EXTENSIONS)
        and type(entry.get("size")) is int
        and entry["size"] > 0
    ]
    if not files:
        return _unavailable(
            lead, tree.status, "No supported data file in the sampled tree listing", tree.size_info
        )
    size, path = min(files)
    target = f"{HUGGING_FACE}/datasets/{repo}/resolve/main/{quote(path, safe='/')}"
    result = probe_http_sample(
        LeadSpec(lead.lead_id, lead.family, lead.kind, target, lead.notes), max_bytes, timeout
    )
    listing = f"{path} ({size:,} bytes listed)"
    result.size_info = f"{listing}; {result.size_info}" if result.size_info else listing
    return result


def _kaggle_failure(
    lead: LeadSpec, status: str, proc: subprocess.CompletedProcess[str], size_info: str = ""
) -> LeadProbeResult:
    """Classify Kaggle CLI errors without returning its potentially sensitive output."""
    for output in (proc.stderr, proc.stdout):
        match = re.search(
            r"\bHTTP(?:Error)?[: ]+(401|403|429)\b"
            r"|\b(401|403|429) (?:Client Error|Unauthorized|Forbidden|Too Many Requests)\b",
            output,
            re.IGNORECASE,
        )
        if match:
            return _unavailable(lead, f"HTTP {match[1] or match[2]}", status, size_info)
        prefix = output[:4096].encode()
        if looks_like_html(prefix):
            return _unavailable(lead, status, _html_sample_error(prefix), size_info)
    # The CLI uses the same help text for missing local credentials and a masked HTTP 401.
    if proc.stdout.startswith("Authentication required to call the Kaggle API."):
        error = "Kaggle CLI reported an authentication problem without an HTTP status"
    else:
        error = f"Kaggle CLI exited with code {proc.returncode}" if proc.returncode else status
    return _unavailable(lead, status, error, size_info)


def _sample_kaggle_csv(lead: LeadSpec, name: str, budget: int, size_info: str) -> LeadProbeResult:
    """Download one listed CSV to a temporary directory and inspect its bounded prefix."""
    failed = "Kaggle download failed"
    try:
        with tempfile.TemporaryDirectory() as directory:
            proc = subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    lead.target,
                    "-f",
                    name,
                    "--unzip",
                    "-p",
                    directory,
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30.0,
                check=False,
            )
            if proc.returncode != 0:
                return _kaggle_failure(lead, failed, proc, size_info)
            basename = Path(name).name
            output_names = {basename, quote(basename, safe="")}
            paths = [
                path
                for path in Path(directory).rglob("*")
                if path.name in output_names and not path.is_symlink() and path.is_file()
            ]
            if len(paths) != 1:
                return _kaggle_failure(lead, "Kaggle sample file unavailable", proc, size_info)
            path = paths[0]
            truncated = path.stat().st_size > budget
            with path.open("rb") as file:
                raw = file.read(budget)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable(lead, failed, type(exc).__name__, size_info)
    size_info += f"; {len(raw):,} bytes sampled"
    if truncated:
        size_info += " (bounded prefix)"
    sample = _Sample("Kaggle CSV sampled", raw, size_info, truncated, None if raw else "Empty file")
    return _inspect_sample(lead, sample)


def probe_kaggle_lead(lead: LeadSpec, held_files: set[str] | None = None) -> LeadProbeResult:
    """List Kaggle files and sample at most one small, verified, unheld CSV."""
    try:
        proc = subprocess.run(
            ["kaggle", "datasets", "files", lead.target, "--csv"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable(lead, "Kaggle file listing failed", type(exc).__name__)
    if proc.returncode != 0:
        return _kaggle_failure(lead, "Kaggle file listing failed", proc)

    metadata_bytes = len(proc.stdout.encode()) + len(proc.stderr.encode())
    if metadata_bytes >= MAX_LEAD_BYTES:
        return _unavailable(lead, "Kaggle file listing exceeded budget", "No file requested")
    lines = proc.stdout.splitlines()
    partial = any(line.startswith("Next Page Token") for line in lines)
    listing = csv.DictReader(line for line in lines if not line.startswith("Next Page Token"))
    if not {"name", "size"} <= set(listing.fieldnames or ()):
        return _kaggle_failure(lead, "Kaggle file listing unavailable", proc)

    held = {Path(name).name for name in held_files or ()}
    names: list[str] = []
    candidates: list[tuple[int, str]] = []
    budget = MAX_LEAD_BYTES - metadata_bytes
    for row in listing:
        name, size_text = row.get("name"), row.get("size")
        if not name:
            continue
        size = int(size_text) if size_text and size_text.isdecimal() else None
        label = f"{name} ({size:,} bytes)" if size is not None else f"{name} (size unknown)"
        if Path(name).name in held:
            label += " — already held (filename match)"
        elif size is not None and 0 < size <= budget and name.lower().endswith(".csv"):
            candidates.append((size, name))
        names.append(label)

    if not names:
        return _unavailable(lead, "Kaggle file listing unavailable", "No files listed")
    size_info = "; ".join(names)
    if partial:
        size_info += "; additional file-list pages exist"
    if not candidates:
        size_info += "; no unheld CSV with a verified size within budget"
        return LeadProbeResult(
            lead.lead_id,
            lead.family,
            False,
            "Listed, not sampled",
            [],
            0,
            "",
            size_info,
            "Listed / Not Sampled",
        )
    _, name = min(candidates)
    return _sample_kaggle_csv(lead, name, budget, f"{size_info}; sample {name}")


def probe_all_leads(
    leads: tuple[LeadSpec, ...] = DEFAULT_LEADS, held_crsp_schemas_path: Path | None = None
) -> list[LeadProbeResult]:
    """Probe each lead in order and use the local CRSP manifest when it is readable."""
    path = DEFAULT_HELD_SCHEMAS if held_crsp_schemas_path is None else held_crsp_schemas_path
    held_files: set[str] = set()
    if any(lead.kind == "kaggle" for lead in leads):
        try:
            schemas = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(schemas, dict):
                raise ValueError("expected a JSON object keyed by filename")
            held_files = set(schemas)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not read held CRSP schema %s: %s", path, exc)

    results: list[LeadProbeResult] = []
    for lead in leads:
        try:
            if lead.kind in {"http", "github"}:
                result = probe_http_sample(lead)
            elif lead.kind == "huggingface":
                result = probe_huggingface_lead(lead)
            elif lead.kind == "kaggle":
                result = probe_kaggle_lead(lead, held_files)
            else:
                result = _unavailable(lead, "Unsupported lead type", lead.kind)
        except Exception as exc:
            result = _unavailable(lead, "Probe error", repr(exc))
        results.append(result)
    return results
