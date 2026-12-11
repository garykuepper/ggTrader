"""Download and profile the partial leads from the free-data audit."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from io import BytesIO, StringIO, TextIOWrapper
from math import isfinite
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from urllib.request import Request, build_opener, urlopen
from zipfile import BadZipFile, ZipFile

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import file_record, verify_frozen
from ggTrader.utils.study import bootstrap, study_dir

bootstrap(__file__)

from download import (  # noqa: E402
    BLOCKED_STATUSES,
    NEUTRAL_USER_AGENT,
    REDIRECT_STATUSES,
    DownloadRecord,
    Opener,
    _NoRedirect,
    download_file,
    new_download_dir,
    write_manifest,
)
from runmeta import RunMeta  # noqa: E402
from table_profile import iso, profile_csv, profile_parquet  # noqa: E402

LOG = logging.getLogger(__name__)
DOWNLOAD_ROOT = Path("/media/thesix/ggTrader-data")
DOWNLOAD_SLUG = "data-source-verification-phase3-daily"
RESULT_NAME = "_phase3_leads.json"
VIX_FIRST = date(2009, 9, 18)
VIX_LAST = date(2026, 12, 10)
VIX_YAHOO = (
    "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX3M"
    "?period1=1253232000&period2=1796947200&interval=1d"
)
DOLT = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?"
GITHUB = "https://api.github.com/repos/anahatsingh-ui/options-dataset-hist/contents"
GITHUB_REF = "37f6c456fe1a4775c875673fb8ef907d5cd2fd66"
ZENODO_SEARCH = "https://zenodo.org/api/records?q=Peru+GDP+real-time"
ZENODO_RECORD = "https://zenodo.org/api/records/18099975"
GDELT = "https://data.gdeltproject.org/gdeltv2/"
GDELT_DAY = date(2026, 11, 2)
GDELT_OLD = "20150218230000.export.CSV.zip"
NFCI_CUTOFF = "2026-04-24"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?"
KAGGLE_API = "https://www.kaggle.com/api/v1/datasets/download/"
KAGGLE_SIZES = {
    "sample_2018_2023_scores.csv": 2_496_323,
    "companies.csv": 1_909,
    "prices_2008_2009.csv": 2_645_852,
    "survivorship_case_results.csv": 529,
}
CRSP_REF = "meliodaz/daily-crsp-df"
CRSP_COMPANIONS = (
    "bac_monthly_data.parquet",
    "bac_monthly_ret.parquet",
    "bac_monthly_retv2.parquet",
    "crsp_daily_log_returns_features.parquet",
    "crsp_daily_log_returns_features_p2.parquet",
    "crsp_daily_log_returns_features_p2_v2.parquet",
    "crsp_daily_log_returns_features_p3.parquet",
    "crsp_daily_log_returns_features_p3_v2.parquet",
    "crsp_daily_log_returns_features_p4_v2.parquet",
    "daily_df_mkt_ret.parquet",
    "monthly_corr_vol.parquet",
)
CRSP_REQUESTED_FIELDS = {
    "vol",
    "volume",
    "trading_volume",
    "dlret",
    "dlretx",
    "delisting_return",
    "dlstcd",
    "comnam",
    "company_name",
    "name",
    "ticker",
    "cusip",
    "ncusip",
}
SKIPPED: Mapping[str, str] = {
    "meliodaz-crsp-68-24": "crsp_data_dump_daily.csv is already held (filename match).",
}
DATE_FIELDS = (
    "date",
    "friday_of_week",
    "observation_date",
    "rebalance_date",
    "last_trading_date",
    "quote_date",
    "quotedate",
    "trade_date",
    "expiration",
    "start",
)
SYMBOL_FIELDS = ("symbol", "ticker", "permno", "act_symbol", "underlying_symbol", "underlying")
OPTION_FIELDS = ("expiration", "expiry", "strike", "call_put", "option_type", "type")
KEY_EXTRAS = {"survivorship_case_results.csv": ("strategy", "rebalance", "end", "run_id")}


@dataclass(frozen=True)
class LeadPlan:
    """Describe the permanent source routes and the questions for one lead."""

    lead_id: str
    route: Literal["http", "kaggle", "hf", "zenodo"]
    targets: tuple[str, ...]
    profile_kind: Literal["csv", "parquet", "json", "pdf", "sample"]
    questions: tuple[str, ...]


def lead_plans() -> tuple[LeadPlan, ...]:
    """Build the source requests for the partial-lead audit."""
    return (
        LeadPlan(
            "cboe-vix3m",
            "http",
            (
                "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
                VIX_YAHOO,
            ),
            "csv",
            ("Gaps on Cboe index-option sessions", "Agreement with Yahoo ^VIX3M"),
        ),
        LeadPlan(
            "chicagofed-nfci",
            "http",
            (
                "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv",
                "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI,ANFCI",
                *(
                    ALFRED + urlencode({"id": s, "vintage_date": v})
                    for s in ("NFCI", "ANFCI")
                    for v in ("2011-01-01", "2011-05-25", "2026-04-29")
                ),
            ),
            "csv",
            ("Weeks after 2026-04-24", "Revisions versus FRED and early ALFRED vintages"),
        ),
        LeadPlan(
            "wikimedia-pageviews",
            "http",
            tuple(
                f"https://dumps.wikimedia.org/other/pageviews/2026/2026-{month}/"
                f"pageviews-2026{month}02-120000.gz"
                for month in ("09", "10", "11")
            ),
            "sample",
            ("Delivery lag", "HTTP and article redirects", "Separation of bot traffic"),
        ),
        LeadPlan(
            "equitai-pit-scores",
            "kaggle",
            ("equitai/point-in-time-us-equity-fundamental-scores/sample_2018_2023_scores.csv",),
            "csv",
            ("Fields and 2018–2023 coverage", "Whether values are dated by release"),
        ),
        LeadPlan(
            "finzdata-2008-delisted",
            "kaggle",
            tuple(
                f"finzdata/us-stocks-2008-2009-with-delisted-companies/{name}"
                for name in (
                    "companies.csv",
                    "prices_2008_2009.csv",
                    "survivorship_case_results.csv",
                )
            ),
            "csv",
            ("Last trading dates", "Price coverage of stocks ending trading in 2008–2009"),
        ),
        LeadPlan(
            "meliodaz-daily-crsp",
            "kaggle",
            tuple(f"{CRSP_REF}/{name}" for name in CRSP_COMPANIONS),
            "parquet",
            ("Added share volume, delisting returns, and security names"),
        ),
        LeadPlan(
            "dolthub-options",
            "http",
            (
                DOLT + urlencode({"q": "SHOW TABLES"}),
                DOLT + urlencode({"q": "SELECT * FROM option_chain LIMIT 100"}),
            ),
            "json",
            ("Table list", "Option quote fields, dates and symbols in one sample"),
        ),
        LeadPlan(
            "options-dataset-hist",
            "http",
            (
                f"{GITHUB}?ref={GITHUB_REF}",
                f"{GITHUB}/spy?ref={GITHUB_REF}",
                "https://raw.githubusercontent.com/anahatsingh-ui/options-dataset-hist/"
                f"{GITHUB_REF}/spy/options_2008.parquet",
            ),
            "sample",
            ("Table list", "Option quote fields, dates and symbols in one sample"),
        ),
        LeadPlan(
            "gdelt-v2",
            "http",
            (
                f"{GDELT}{GDELT_DAY:%Y%m%d}.export.CSV.zip",
                *(
                    f"{GDELT}{GDELT_DAY:%Y%m%d}{hour:02}{minute:02}00.export.CSV.zip"
                    for hour in range(24)
                    for minute in (0, 15, 30, 45)
                ),
                f"{GDELT}{GDELT_OLD}",
            ),
            "sample",
            ("Event fields and bytes per day", "Historical backfill reachability"),
        ),
        LeadPlan(
            "brauer-fx-etf-pdf",
            "http",
            ("https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf",),
            "pdf",
            ("Paper's forecast direction for candidate A6"),
        ),
        LeadPlan(
            "peru-gdp-zenodo",
            "zenodo",
            (
                ZENODO_SEARCH,
                ZENODO_RECORD,
                *(
                    f"https://zenodo.org/records/18099975/files/{name}?download=1"
                    for name in (
                        "README.md",
                        "peru_gdp_rtd_input.rar",
                        "peru_gdp_rtd_raw.rar",
                        "peru_gdp_rtd_output.rar",
                    )
                ),
            ),
            "sample",
            ("Publisher release dates and dates of historical vintages"),
        ),
    )


def _http_filename(url: str) -> str:
    """Give query-driven sources distinct names that identify their payload."""
    target = urlsplit(url)
    query = parse_qs(target.query)
    if url == VIX_YAHOO:
        return "yahoo-vix3m.json"
    if target.netloc == "fred.stlouisfed.org":
        return "fred-nfci-anfci.csv"
    if target.netloc == "alfred.stlouisfed.org":
        return f"alfred-{query['id'][0]}-{query['vintage_date'][0]}.csv"
    if url.startswith(DOLT):
        return "dolt-tables.json" if query["q"] == ["SHOW TABLES"] else "dolt-quotes.json"
    if url.startswith(GITHUB):
        return "github-spy.json" if target.path.endswith("/spy") else "github-tables.json"
    if url in (ZENODO_SEARCH, ZENODO_RECORD):
        return "zenodo-search.json" if url == ZENODO_SEARCH else "zenodo-18099975.json"
    return Path(target.path).name


def _kaggle_url(target: str) -> str:
    """Build the public file endpoint without a credential or signed URL."""
    return KAGGLE_API + quote(target, safe="/")


def _kaggle_download(target: str, directory: Path, source_id: str) -> DownloadRecord:
    """Use the Kaggle CLI for one named file and check its published byte count."""
    dataset, name = target.rsplit("/", 1)
    path = directory / name
    expected = KAGGLE_SIZES.get(name)
    status = None
    error = None
    actual: dict[str, Any] = {}
    LOG.info("%s: fetching %s via Kaggle", source_id, name)
    try:
        result = subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                dataset,
                "-f",
                name,
                "-p",
                str(directory),
                "--unzip",
                "--quiet",
            ],
            capture_output=True,
            check=False,
            timeout=180,
        )
        if result.returncode:
            match = re.search(rb"\b(401|403|404|429)\b", result.stderr + result.stdout)
            status = int(match[1]) if match else None
            if status in BLOCKED_STATUSES:
                error = f"blocked:HTTP {status}"
            elif status is not None:
                error = f"HTTP {status}"
            else:
                error = f"kaggle_cli_exit_{result.returncode}"
        elif not path.is_file():
            error = "kaggle_cli_produced_no_expected_file"
        else:
            actual = file_record(path)
            if expected is not None and actual["bytes"] != expected:
                error = "kaggle_catalog_byte_count_mismatch"
    except (OSError, subprocess.TimeoutExpired) as exc:
        error = type(exc).__name__
    return DownloadRecord(
        source_id,
        _kaggle_url(target),
        str(path),
        actual.get("sha256", "") if error is None else "",
        actual.get("bytes", 0),
        expected,
        status,
        "",
        error is None,
        error,
    )


def _crsp_schema(target: str) -> dict[str, Any]:
    """Read only a bounded Parquet metadata suffix to decide whether to fetch a companion."""
    from pyarrow import ArrowException
    from pyarrow.parquet import ParquetFile

    url = _kaggle_url(target)
    limit = 512 * 1024
    request = Request(url, headers={"User-Agent": NEUTRAL_USER_AGENT, "Range": f"bytes=-{limit}"})
    evidence: dict[str, Any] = {"url": url}
    try:
        with urlopen(request, timeout=25) as response:
            count_range = response.headers.get("Content-Range", "")
            evidence.update(http_status=response.status, content_range=count_range)
            content = response.read(limit + 1)
        if len(content) > limit or content[-4:] != b"PAR1":
            raise ValueError("Incomplete Parquet footer")
        footer_bytes = int.from_bytes(content[-8:-4], "little") + 8
        if footer_bytes > len(content):
            raise ValueError("Parquet footer exceeds the metadata request")
        with ParquetFile(BytesIO(b"PAR1" + content[-footer_bytes:])) as parquet:
            columns = parquet.schema_arrow.names
            evidence.update(footer_rows=parquet.metadata.num_rows, columns=columns)
        wanted = sorted(CRSP_REQUESTED_FIELDS.intersection(name.lower() for name in columns))
        evidence["requested_columns"] = wanted
        if not wanted:
            evidence["reason"] = "Footer lists no requested trade-volume, delisting or name field."
    except HTTPError as exc:
        with exc:
            message = f"HTTP {exc.code}"
            if exc.code in BLOCKED_STATUSES:
                message = f"blocked:{message}"
            evidence.update(http_status=exc.code, reason=message)
    except (OSError, HTTPException, ValueError, ArrowException) as exc:
        evidence["reason"] = f"Parquet metadata unavailable ({type(exc).__name__})."
    return evidence


def _table_fields(
    columns: Iterable[str], filename: str
) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Choose identity fields without counting replicated option dates as duplicates."""
    names = {name.strip().lower(): name for name in columns}
    day = next((names[name] for name in DATE_FIELDS if name in names), None)
    symbol = next((names[name] for name in SYMBOL_FIELDS if name in names), None)
    option_key = tuple(
        names[name] for name in OPTION_FIELDS if name in names and names[name] != day
    )
    extra = tuple(names[name] for name in KEY_EXTRAS.get(filename, ()) if name in names)
    keys = tuple(column for column in (day, symbol, *option_key, *extra) if column)
    return day, symbol, keys


def _csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a small CSV for comparisons that need its observations."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _profile_table(path: Path) -> dict[str, Any]:
    """Use the common profiler and measure the distinct identifiers when present."""
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as parquet:
            day, symbol, keys = _table_fields(parquet.schema_arrow.names, path.name)
            symbols = (
                {
                    value
                    for batch in parquet.iter_batches(columns=[symbol])
                    for value in batch[symbol].to_pylist()
                    if value is not None
                }
                if symbol
                else set()
            )
        measured = profile_parquet(path, date_column=day, key_columns=keys)
        rows_by_symbol = None
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            day, symbol, keys = _table_fields(reader.fieldnames or (), path.name)
            rows_by_symbol = (
                Counter(row[symbol] for row in reader if row.get(symbol)) if symbol else None
            )
            symbols = set(rows_by_symbol or ())
        measured = profile_csv(path, date_column=day, key_columns=keys)
    profile = {
        **asdict(measured),
        "key_columns": keys,
        "symbol_column": symbol,
        "distinct_symbols": len(symbols) if symbol else None,
    }
    if symbol and len(symbols) <= 25:
        profile["symbols"] = sorted(symbols)
    if rows_by_symbol and path.name == "sample_2018_2023_scores.csv":
        profile["rebalance_dates"] = sorted({row[day] for row in _csv_rows(path) if row.get(day)})
        profile["explicit_release_date_column"] = None
    if path.name == "options_2008.parquet":
        profile["underlying_from_repository_path"] = "SPY"
    return profile


def _json_profile(path: Path) -> dict[str, Any]:
    """Measure data and listings served by the lead APIs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "yahoo-vix3m.json":
        result = data["chart"]["result"][0]
        close = result["indicators"]["quote"][0]["close"]
        dates = [datetime.fromtimestamp(stamp, UTC).date() for stamp in result["timestamp"]]
        return {
            "rows": len(close),
            "symbol": result["meta"]["symbol"],
            "non_null_closes": sum(value is not None for value in close),
            "data_granularity": result["meta"].get("dataGranularity"),
            "date_min": iso(min(dates, default=None)),
            "date_max": iso(max(dates, default=None)),
            "duplicate_dates": len(dates) - len(set(dates)),
        }
    if path.name == "dolt-quotes.json":
        if data["query_execution_status"] != "Success":
            return {"error": "Dolt query did not succeed"}
        rows = data["rows"]
        dates = sorted({row["date"] for row in rows})
        symbols = sorted({row["act_symbol"] for row in rows})
        keys = {
            tuple(row[key] for key in ("date", "act_symbol", "expiration", "strike", "call_put"))
            for row in rows
        }
        return {
            "rows": len(rows),
            "columns": [col["columnName"] for col in data["schema"]],
            "date_min": min(dates, default=None),
            "date_max": max(dates, default=None),
            "symbols": symbols,
            "duplicate_keys": len(rows) - len(keys),
        }
    if path.name == "dolt-tables.json":
        if data["query_execution_status"] != "Success":
            return {"error": "Dolt table listing query did not succeed"}
        return {"tables": [row["Tables_in_options"] for row in data["rows"]]}
    if path.name.startswith("github-"):
        return {"entries": [{key: row[key] for key in ("name", "type", "size")} for row in data]}
    if path.name == "zenodo-search.json":
        return {
            "matching_peru_records": [
                {"id": row["id"], "title": row["metadata"]["title"]}
                for row in data["hits"]["hits"]
                if row["metadata"]["title"].startswith("Peru GDP Real-Time Dataset")
            ]
        }
    return {
        "doi": data["doi"],
        "publication_date": data["metadata"]["publication_date"],
        "version": data["metadata"]["version"],
        "files": [{key: row[key] for key in ("key", "size", "checksum")} for row in data["files"]],
    }


def _wiki_profile(path: Path, response: Mapping[str, Any]) -> dict[str, Any]:
    """Count hourly title rows and estimate file lag from the server modification time."""
    hour_end = datetime.strptime(path.name, "pageviews-%Y%m%d-%H%M%S.gz").replace(tzinfo=UTC)
    modified = response.get("last_modified")
    lag = (parsedate_to_datetime(modified) - hour_end).total_seconds() if modified else None
    seen = set()
    projects = set()
    rows = malformed = 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            rows += 1
            fields = line.split()
            if len(fields) != 4 or not (fields[2].isdigit() and fields[3].isdigit()):
                malformed += 1
                continue
            projects.add(fields[0])
            seen.add((fields[0], fields[1]))
    return {
        "rows": rows,
        "columns": ["project", "page_title", "views", "response_bytes"],
        "projects": len(projects),
        "malformed_rows": malformed,
        "duplicate_project_title_keys": rows - malformed - len(seen),
        "hour_end_utc": hour_end.isoformat(),
        "last_modified_minus_hour_end_s": lag,
        "http_redirects": response.get("redirects", 0),
        "agent_column": None,
        "article_redirect_target_column": None,
    }


def _gdelt_fields() -> list[str]:
    """Return the documented order of fields in a version 2 export."""
    return (
        "GLOBALEVENTID SQLDATE MonthYear Year FractionDate "
        "Actor1Code Actor1Name Actor1CountryCode Actor1KnownGroupCode Actor1EthnicCode "
        "Actor1Religion1Code Actor1Religion2Code Actor1Type1Code Actor1Type2Code Actor1Type3Code "
        "Actor2Code Actor2Name Actor2CountryCode Actor2KnownGroupCode Actor2EthnicCode "
        "Actor2Religion1Code Actor2Religion2Code Actor2Type1Code Actor2Type2Code Actor2Type3Code "
        "IsRootEvent EventCode EventBaseCode EventRootCode QuadClass GoldsteinScale "
        "NumMentions NumSources NumArticles AvgTone "
        + " ".join(
            f"{actor}_{field}"
            for actor in ("Actor1Geo", "Actor2Geo", "ActionGeo")
            for field in (
                "Type",
                "FullName",
                "CountryCode",
                "ADM1Code",
                "ADM2Code",
                "Lat",
                "Long",
                "FeatureID",
            )
        )
        + " DATEADDED SOURCEURL"
    ).split()


def _gdelt_profile(path: Path) -> dict[str, Any]:
    """Read the publisher's headerless tab-separated event records."""
    fields = _gdelt_fields()
    counts = Counter()
    rows = 0
    event_days = set()
    event_ids = set()
    with ZipFile(path) as archive:
        (name,) = archive.namelist()
        with archive.open(name) as stream:
            for row in csv.reader(TextIOWrapper(stream, encoding="utf-8"), delimiter="\t"):
                counts[len(row)] += 1
                rows += 1
                if len(row) >= 2:
                    event_ids.add(row[0])
                    event_days.add(row[1])
    return {
        "rows": rows,
        "columns": fields if set(counts) == {len(fields)} else None,
        "field_counts": dict(counts),
        "event_date_min": min(event_days, default=None),
        "event_date_max": max(event_days, default=None),
        "duplicate_event_ids": rows - len(event_ids),
        "archive_member": name,
    }


def _peru_vintage_member(archive: Path, member: str) -> dict[str, Any]:
    """Measure the panel's reported version labels and observation-period columns."""
    output = subprocess.run(
        ["unrar", "p", "-inul", str(archive), member],
        capture_output=True,
        text=True,
        check=True,
        timeout=25,
    )
    reader = csv.DictReader(StringIO(output.stdout))
    columns = reader.fieldnames or []
    keys = Counter((row["industry"], row["vintage"]) for row in reader)
    vintages = {vintage for _, vintage in keys}
    by_frequency: dict[str, list[str]] = {}
    for label in vintages:
        match = re.fullmatch(r"(\d{4})(?:([mq])(\d{1,2}))?", label)
        if match:
            year, frequency, period = match.groups()
            normalized = f"{year}-{frequency}{int(period):02}" if frequency else year
            by_frequency.setdefault(frequency or "annual", []).append(normalized)
    period_columns = [column for column in columns if column.startswith("tp_")]
    return {
        "rows": sum(keys.values()),
        "columns": len(columns),
        "observation_period_columns": len(period_columns),
        "first_observation_period_column": next(iter(period_columns), None),
        "last_observation_period_column": period_columns[-1] if period_columns else None,
        "duplicate_industry_vintage_keys": sum(keys.values()) - len(keys),
        "distinct_vintages": len(vintages),
        "vintages_by_frequency": {
            frequency: {"count": len(values), "first": min(values), "last": max(values)}
            for frequency, values in by_frequency.items()
        },
    }


def _rar_profile(path: Path) -> dict[str, Any]:
    """List dataset members and read the two base output panels in memory."""
    out = subprocess.run(
        ["unrar", "lb", str(path)], capture_output=True, text=True, check=True, timeout=25
    )
    members = out.stdout.splitlines()
    csv_members = [name for name in members if name.endswith(".csv")]
    panel_profiles = {
        member: _peru_vintage_member(path, member)
        for member in (
            "output/vintages/monthly_gdp_vintages.csv",
            "output/vintages/quarterly_gdp_vintages.csv",
        )
        if member in csv_members
    }
    return {
        "members": len(members),
        "csv_members": len(csv_members),
        "member_examples": csv_members[:5],
        "vintage_panels": panel_profiles,
    }


def _profile(path: Path, response: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch file inspection using its format."""
    from pyarrow import ArrowException
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        match path.suffix:
            case ".csv" | ".parquet":
                return _profile_table(path)
            case ".json":
                return _json_profile(path)
            case ".gz":
                return _wiki_profile(path, response)
            case ".zip":
                return _gdelt_profile(path)
            case ".rar":
                return _rar_profile(path)
            case ".pdf":
                with path.open("rb") as stream:
                    paper = PdfReader(stream, strict=True)
                    return {
                        "pages": len(paper.pages),
                        "text_characters_by_page": [
                            len(page.extract_text()) for page in paper.pages
                        ],
                    }
            case ".md":
                return {"lines": len(path.read_text(encoding="utf-8").splitlines())}
    except (
        ArrowException,
        BadZipFile,
        csv.Error,
        EOFError,
        KeyError,
        OSError,
        PdfReadError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
    ) as exc:
        LOG.warning("Could not profile %s (%s)", path.name, type(exc).__name__)
        return {"error": type(exc).__name__}
    return {"error": "unsupported_file_format"}


def _same_day_values(left: Mapping[date, float], right: Mapping[date, float]) -> dict[str, Any]:
    """Compare observed values on shared dates, ignoring five-decimal representation noise."""
    shared = sorted(left.keys() & right.keys())
    deltas = [abs(left[day] - right[day]) for day in shared]
    return {
        "shared_dates": len(shared),
        "shared_start": iso(min(shared, default=None)),
        "shared_end": iso(max(shared, default=None)),
        "left_only_dates": len(left.keys() - right.keys()),
        "right_only_dates": len(right.keys() - left.keys()),
        "different_by_more_than_0_00001": sum(diff > 0.00001 for diff in deltas),
        "max_absolute_difference": max(deltas, default=None),
    }


def _date_values(rows: Iterable[dict[str, str]], day: str, value: str) -> dict[date, float]:
    """Read comparable numbers and skip rows containing a source's missing-value marker."""
    import pandas as pd

    result = {}
    for row in rows:
        try:
            numeric = float(row[value])
            label = pd.Timestamp(row[day]).date()
            if isfinite(numeric) and not pd.isna(label):
                result[label] = numeric
        except (TypeError, ValueError):
            continue
    return result


def _vix_checks(files: Mapping[str, Path]) -> dict[str, Any]:
    """Measure gaps on Cboe sessions and compare the two observed close series."""
    import pandas_market_calendars as market_calendars

    data = _date_values(_csv_rows(files["VIX3M_History.csv"]), "DATE", "CLOSE")
    schedule = market_calendars.get_calendar("CBOE_Index_Options").schedule(min(data), max(data))
    sessions = set(schedule.index.date)
    out: dict[str, Any] = {
        "calendar": "CBOE_Index_Options",
        "expected_sessions": len(sessions),
        "missing_sessions": [day.isoformat() for day in sorted(sessions - data.keys())],
        "observed_on_non_session": [day.isoformat() for day in sorted(data.keys() - sessions)],
    }
    if "yahoo-vix3m.json" in files:
        yahoo = json.loads(files["yahoo-vix3m.json"].read_text(encoding="utf-8"))["chart"][
            "result"
        ][0]
        granularity = yahoo["meta"].get("dataGranularity")
        if granularity != "1d":
            out["yahoo_comparison_unavailable"] = f"Expected 1d observations, got {granularity}."
            return out
        dates = [datetime.fromtimestamp(stamp, UTC).date() for stamp in yahoo["timestamp"]]
        values = yahoo["indicators"]["quote"][0]["close"]
        cboe = {day: close for day, close in data.items() if VIX_FIRST <= day <= VIX_LAST}
        comparable = {
            day: value
            for day, value in zip(dates, values, strict=True)
            if value is not None and VIX_FIRST <= day <= VIX_LAST
        }
        out["close_comparison"] = _same_day_values(cboe, comparable)
        out["yahoo_start"] = min(dates).isoformat()
        out["yahoo_end"] = max(dates).isoformat()
    return out


def _nfci_checks(files: Mapping[str, Path]) -> dict[str, Any]:
    """Measure weekly holes and distinguish same-day comparisons from revision evidence."""
    chicago = _csv_rows(files["nfci-data-series-csv.csv"])
    primary = _date_values(chicago, "Friday_of_Week", "NFCI")
    first = min(primary)
    expected = {first + timedelta(weeks=n) for n in range((max(primary) - first).days // 7 + 1)}
    out: dict[str, Any] = {
        "weeks_after_2026_04_24": sum(day > date.fromisoformat(NFCI_CUTOFF) for day in primary),
        "missing_weeks": [day.isoformat() for day in sorted(expected - primary.keys())],
        "vintages": {},
    }
    fred_path = files.get("fred-nfci-anfci.csv")
    for series in ("NFCI", "ANFCI"):
        current = _date_values(chicago, "Friday_of_Week", series)
        if fred_path:
            fred = _date_values(_csv_rows(fred_path), "observation_date", series)
            out[f"fred_{series}"] = _same_day_values(current, fred)
        for filename, path in files.items():
            if not filename.startswith(f"alfred-{series}-"):
                continue
            vintage = _csv_rows(path)
            value_column = next(
                (key for key in (vintage[0] if vintage else ()) if key.startswith(series)), None
            )
            if value_column:
                prior = _date_values(vintage, "observation_date", value_column)
                out["vintages"][filename] = {
                    **_same_day_values(current, prior),
                    "non_null_prior_to_2011": sum(day.year < 2011 for day in prior),
                }
    return out


def _finz_checks(files: Mapping[str, Path]) -> dict[str, Any]:
    """Match listed last-trading dates to the price file by ticker."""
    prices: dict[str, set[str]] = {}
    for row in _csv_rows(files["prices_2008_2009.csv"]):
        if row["close"]:
            prices.setdefault(row["symbol"], set()).add(row["date"])
    companies = _csv_rows(files["companies.csv"])
    checks = []
    for row in companies:
        listed = row["last_trading_date"]
        if not "2008-01-01" <= listed <= "2009-12-31":
            continue
        observed = prices.get(row["ticker"], set())
        checks.append(
            {
                "symbol": row["ticker"],
                "listed_last_trade": listed,
                "observed_first": min(observed, default=None),
                "observed_last": max(observed, default=None),
                "price_days": len(observed),
                "price_on_listed_last_trade": listed in observed,
                "price_days_after_listed_last_trade": sum(day > listed for day in observed),
            }
        )
    return {
        "listed_companies": len(companies),
        "price_symbols": len(prices),
        "symbols_in_both_files": len(prices.keys() & {row["ticker"] for row in companies}),
        "still_trading_labels": dict(Counter(row["still_trading"] for row in companies)),
        "last_trade_in_2008_2009": checks,
    }


def _lead_checks(
    lead_id: str, profiles: Mapping[str, Any], files: Mapping[str, Path]
) -> dict[str, Any]:
    """Evaluate the lead-specific questions that require comparing complete files."""
    if lead_id == "cboe-vix3m" and "VIX3M_History.csv" in files:
        return _vix_checks(files)
    if lead_id == "chicagofed-nfci" and "nfci-data-series-csv.csv" in files:
        return _nfci_checks(files)
    if (
        lead_id == "finzdata-2008-delisted"
        and {"companies.csv", "prices_2008_2009.csv"} <= files.keys()
    ):
        return _finz_checks(files)
    if lead_id == "gdelt-v2":
        slices = [
            name
            for name in files
            if name.startswith(f"{GDELT_DAY:%Y%m%d}")
            and len(name.partition(".")[0]) == 14
            and "rows" in profiles[name]
        ]
        return {
            "v2_sample_day": GDELT_DAY.isoformat(),
            "expected_quarter_hours": 96,
            "observed_quarter_hours": len(slices),
            "quarter_hour_rows": sum(profiles[name]["rows"] for name in slices),
            "quarter_hour_archive_bytes": sum(files[name].stat().st_size for name in slices),
            "historic_v2_archive_profiled": "rows" in profiles.get(GDELT_OLD, {}),
        }
    return {}


class _ObservedOpener:
    """Collect safe response metadata without storing cookies or signed redirect URLs."""

    def __init__(self, opener: Opener | None) -> None:
        self._opener = opener
        self._http = build_opener(_NoRedirect()) if opener is None else None
        self.response: dict[str, Any] = {"redirects": 0}

    def __call__(self, request: Request, timeout: float) -> Any:
        """Open one hop and record redirect count and final server modification time."""
        try:
            if self._opener is None:
                reply = self._http.open(request, timeout=timeout)
            else:
                reply = self._opener(request, timeout)
        except HTTPError as exc:
            reply = exc
        if reply.status in REDIRECT_STATUSES:
            self.response["redirects"] += 1
        elif reply.status == 200:
            self.response["last_modified"] = (reply.headers or {}).get("Last-Modified")
        return reply


def run_lead(plan: LeadPlan, dest_dir: Path, *, opener: Opener | None = None) -> dict[str, Any]:
    """Download independently useful sources and keep a profile or reason for each attempt."""
    downloads = []
    profiles: dict[str, Any] = {}
    files: dict[str, Path] = {}
    responses = {}
    reasons = {}
    for target in plan.targets:
        filename = Path(target).name if plan.route == "kaggle" else _http_filename(target)
        if plan.lead_id == "meliodaz-daily-crsp":
            schema = _crsp_schema(target)
            if not schema.get("requested_columns"):
                profiles[filename] = schema
                reasons[filename] = schema["reason"]
                continue
        if plan.route == "kaggle":
            record = _kaggle_download(target, dest_dir, plan.lead_id)
        else:
            observed = _ObservedOpener(opener)
            record = download_file(
                target, dest_dir / filename, source_id=plan.lead_id, opener=observed, timeout=25
            )
            responses[filename] = observed.response
        downloads.append(asdict(record))
        if record.complete:
            path = Path(record.path)
            files[filename] = path
            profiles[filename] = _profile(path, responses.get(filename, {}))
        else:
            reasons[filename] = record.error
            LOG.warning("%s: %s (%s)", plan.lead_id, filename, record.error)
            if record.http_status == 429 and plan.lead_id == "gdelt-v2":
                reasons["remaining_exports"] = "Stopped requesting GDELT after HTTP 429."
                break
    try:
        checks = _lead_checks(plan.lead_id, profiles, files)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        checks = {"error": f"Could not compare available files ({type(exc).__name__})."}
    return {
        "lead_id": plan.lead_id,
        "route": plan.route,
        "profile_kind": plan.profile_kind,
        "questions": plan.questions,
        "downloads": downloads,
        "profiles": profiles,
        "responses": responses,
        "not_downloaded": reasons,
        "checks": checks,
    }


def run_phase_three(destination: Path) -> dict[str, Any]:
    """Run the phase, checkpoint completed leads, and publish from a clean code revision."""
    output = destination / RESULT_NAME
    if output.exists():
        raise FileExistsError(output)
    now = datetime.now(UTC).date()
    root = bootstrap(__file__)
    code = binding(root)
    if code["git_dirty"] or not code["git_sha"]:
        raise RuntimeError("Phase 3 evidence requires a clean committed checkout.")
    free_bytes = shutil.disk_usage(DOWNLOAD_ROOT).free
    directory = DOWNLOAD_ROOT / f"{DOWNLOAD_SLUG}-{now.isoformat()}"
    checkpoint = directory / "CHECKPOINT.json"
    leads: dict[str, Any] = {}
    past_elapsed = 0.0
    past_peak = 0
    started = None
    if directory.exists():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior["code"] != code:
            raise RuntimeError(f"Checkpoint has different code provenance: {checkpoint}")
        leads = prior["leads"]
        past_elapsed = prior["elapsed_s"]
        past_peak = prior["peak_rss_kib"]
        started = prior["started_utc"]
        verify_frozen(
            {
                record["path"]: record["sha256"]
                for lead in leads.values()
                for record in lead["downloads"]
                if record["complete"]
            },
            directory,
        )
    else:
        directory = new_download_dir(DOWNLOAD_ROOT, DOWNLOAD_SLUG, now)
        write_json(
            checkpoint,
            {"code": code, "leads": {}, "started_utc": None, "elapsed_s": 0, "peak_rss_kib": 0},
            strict=True,
        )

    resumed = list(leads)
    with RunMeta() as metadata:
        for plan in lead_plans():
            if plan.lead_id in leads:
                continue
            LOG.info("Phase 3: %s", plan.lead_id)
            # If interrupted during a lead, preserve that attempt and start a fresh subdirectory.
            lead_dir = directory / plan.lead_id
            attempt_no = 1
            while lead_dir.exists():
                attempt_no += 1
                lead_dir = directory / f"{plan.lead_id}-attempt-{attempt_no}"
            lead_dir.mkdir()
            with RunMeta() as lead_meta:
                lead = run_lead(plan, lead_dir)
            timing = lead_meta.as_dict()
            lead.update(elapsed_s=timing["elapsed_s"], peak_rss_kib=timing["peak_rss_kib"])
            leads[plan.lead_id] = lead
            started = started or timing["started_utc"]
            write_json(
                checkpoint,
                {
                    "code": code,
                    "leads": leads,
                    "started_utc": started,
                    "elapsed_s": sum(lead["elapsed_s"] for lead in leads.values()),
                    "peak_rss_kib": max(lead["peak_rss_kib"] for lead in leads.values()),
                },
                strict=True,
            )
            _write_lead_manifest(directory, leads)
        manifest = _write_lead_manifest(directory, leads)
    run = metadata.as_dict()
    if any(run[key] != value for key, value in code.items()):
        raise RuntimeError("Code provenance changed during the Phase 3 run.")
    result = {
        "provenance": code,
        "started_utc": started or run["started_utc"],
        "elapsed_s": past_elapsed + run["elapsed_s"],
        "peak_rss_kib": max(past_peak, run["peak_rss_kib"]),
        "resumed_leads": resumed,
        "download_dir": str(directory),
        "free_bytes_at_start": free_bytes,
        "manifest": file_record(manifest),
        "skipped": SKIPPED,
        "leads": leads,
    }
    write_json(output, result, strict=True)
    return result


def _write_lead_manifest(directory: Path, leads: Mapping[str, Any]) -> Path:
    """Make the manifest recoverable from the committed lead checkpoints."""
    return write_manifest(
        directory,
        [DownloadRecord(**item) for lead in leads.values() for item in lead["downloads"]],
    )


def main(argv: list[str] | None = None) -> int:
    """Run the partial-lead audit directly or show the command's help."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        help="Directory for the result JSON (defaults to the study root).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_phase_three(args.destination.resolve() if args.destination else study_dir(__file__))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
