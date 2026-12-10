"""Build the Phase 1 source inventory from local files and live read-only tables."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zipfile import ZipFile

from ggTrader.utils.io import atomic_write_text
from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from table_profile import (
    TableProfile,
    _iso,
    _latest_date,
    _profile_dates,
    profile_csv,
    profile_parquet,
    profile_sql_table,
)

DATA = Path("/media/thesix/ggTrader-data")
MARKET = DATA / "market-data"
EXPLORE = MARKET / "kaggle/explore-2026-11-22"
KAGGLE = MARKET / "kaggle/2026-11-22"
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceRow:
    """One held or candidate source, with its observed coverage and availability field."""

    source_id: str
    family: str
    status: str
    location: str
    fields: str
    stock_id: str
    date_span: str
    rows: int | None
    public_date_column: str
    unblocks: str
    measured_utc: str
    note: str


@dataclass(frozen=True)
class Input:
    """One relation or file pattern contributing to a held source."""

    location: str | Path
    date_column: str | None = None
    where: str = ""
    reader: str = "sql"


@dataclass(frozen=True)
class HeldSpec:
    """The inputs and interpretation of a held source."""

    source_id: str
    family: str
    status: str
    stock_id: str
    inputs: tuple[Input, ...]
    public_date_column: str = "none"
    unblocks: str = ""
    note: str = ""


LOADED = "held-loaded"
FILES = "held-not-loaded"
YAHOO_FILTER = "venue = 'yfinance' AND interval = '1d'"
SEC_INDEX = "sec.index_entries_complete"
HELD_SOURCE_SPECS: tuple[HeldSpec, ...] = (
    HeldSpec(
        "crsp-daily",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_crsp.daily", "date", "load_id = 1"),),
        note="The table includes stocks that ceased trading and omits delisting returns.",
    ),
    HeldSpec(
        "mcgill",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_chars.mcgill", "date", "load_id = 2"),),
        unblocks="2 (earnings estimate revisions)",
        note="Estimate fields exist. The file's dated history of revisions is unverified.",
    ),
    HeldSpec(
        "crsp-derived-bars",
        "equity",
        LOADED,
        "PERMNO",
        (Input("market.daily_bars", "date", "load_id = 3"),),
        note="Derived from the CRSP daily source above.",
    ),
    HeldSpec(
        "yahoo-daily",
        "equity",
        LOADED,
        "ticker",
        (Input("public.ohlcv", "timestamp", YAHOO_FILTER),),
        note="Timestamps store UTC without an attached time zone.",
    ),
    HeldSpec(
        "frozen-yahoo",
        "equity",
        LOADED,
        "ticker",
        (Input("market.yahoo_daily_frozen_20261126", "timestamp", YAHOO_FILTER),),
    ),
    HeldSpec(
        "spy-1993-99",
        "equity",
        LOADED,
        "ticker",
        (Input("market.spy_daily_yahoo_1993_1999", "date"),),
        note="SPY is implicit in the table name.",
    ),
    HeldSpec(
        "sec-load-4",
        "filings",
        LOADED,
        "none",
        (Input("sec.fetched_files", "fetched_at", "load_id = 4"),),
        note="Fetch time records when ggTrader collected the file.",
    ),
    HeldSpec(
        "sec-load-5",
        "filings",
        LOADED,
        "none",
        (Input("sec.fetched_files", "fetched_at", "load_id = 5"),),
        note="Fetch time records when ggTrader collected the file.",
    ),
    HeldSpec(
        "sec-load-6",
        "filings",
        LOADED,
        "none",
        (Input(SEC_INDEX, "date_filed", "load_id = 6"),),
        "date_filed",
    ),
    HeldSpec(
        "sec-load-7",
        "filings",
        LOADED,
        "none",
        (Input("sec.filing_headers", "filed_date", "load_id = 7"),),
        "filed_date",
    ),
    HeldSpec(
        "sec-load-8",
        "filings",
        LOADED,
        "PERMNO",
        (Input("sec.death_labels", "last_date", "load_id = 8"),),
    ),
    HeldSpec(
        "sec-load-9",
        "filings",
        LOADED,
        "PERMNO",
        (Input("sec.death_labels", "last_date", "load_id = 9"),),
    ),
    HeldSpec(
        "spread",
        "equity",
        LOADED,
        "PERMNO",
        (Input("market.spread_monthly", "month_end", "load_id = 10"),),
        note="Monthly estimates of the gap between bid and ask prices.",
    ),
    HeldSpec(
        "sec-load-11",
        "filings",
        LOADED,
        "none",
        (Input(SEC_INDEX, "date_filed", "load_id = 11"),),
        "date_filed",
    ),
    HeldSpec(
        "osap-predictors",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_chars.oap_predictors", "month_end", "load_id = 12"),),
        unblocks="7 (factor crowding)",
        note="Month labels do not establish when the predictors became public.",
    ),
    HeldSpec(
        "sp500-membership",
        "membership",
        LOADED,
        "ticker",
        (Input("universe.membership", "valid_from", "index_name = 'sp500'"),),
        unblocks="13 (index deletion history)",
        note="Membership rows include earlier versions and dates label interval starts.",
    ),
    HeldSpec(
        "sp500-membership-vintages",
        "membership",
        LOADED,
        "none",
        (Input("universe.loads", "coverage_end", "index_name = 'sp500'"),),
        note="A vintage is a saved version of the membership history. Counts are versions.",
    ),
    HeldSpec(
        "forward-collection",
        "equity",
        LOADED,
        "ticker",
        (
            Input("forward.loads", "day"),
            Input("forward.listing_snapshots", "day"),
            Input("forward.daily_bars", "day"),
            Input("forward.gaps", "day"),
            Input("forward.symbol_status", "last_seen"),
            Input("forward.shares_outstanding", "day"),
        ),
        note="Counts combine different record types. Capture time appears on collection runs.",
    ),
    HeldSpec(
        "form4-transactions",
        "filings",
        LOADED,
        "ticker",
        (Input("public.form4_transactions", "transaction_date"),),
        "filing_date",
        unblocks="1 (insider cluster buying); 6 (Form 144 vs Form 4)",
    ),
    HeldSpec(
        "gu-kelly-xiu",
        "equity",
        FILES,
        "PERMNO",
        (Input(EXPLORE / "gkx-han2022/datashare.csv", "DATE", reader="csv"),),
        unblocks="7 (factor crowding)",
    ),
    HeldSpec(
        "insider-trades",
        "filings",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "us-sec-insider-trading-dataset-3m-transactions/"
                "insider_transactions_us.parquet",
                "date",
                reader="parquet",
            ),
        ),
        unblocks="1 (insider cluster buying); 6 (Form 144 vs Form 4)",
    ),
    HeldSpec(
        "sec-company-facts",
        "filings",
        FILES,
        "none",
        (Input(EXPLORE / "company-facts-2/facts.parquet", "end", reader="parquet"),),
        unblocks="7 (company measures)",
        note="Join to SEC submissions on adsh, the filing identifier, for the acceptance time "
        "and ticker.",
    ),
    HeldSpec(
        "sec-company-submissions",
        "filings",
        FILES,
        "ticker",
        (Input(EXPLORE / "company-facts-2/submissions.csv", "accepted", reader="csv"),),
        "accepted",
        note="Accompanies SEC company facts. Acceptance time belongs to the filing.",
    ),
    HeldSpec(
        "spy-holdings",
        "membership",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "s-and-p-500-holdings-and-weights-spy-2000-2024/*.csv",
                "file year",
                reader="holdings",
            ),
        ),
        unblocks="13 (index deletion cross-check)",
        note="Only the year is specified by the filename.",
    ),
    HeldSpec(
        "sp500-membership-features",
        "membership",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "s-and-p-500-quantitative-daily-features-and-pit-dataset/*.parquet",
                "Date",
                reader="parquet",
            ),
        ),
        unblocks="13 (index deletion history)",
        note="Effective dates do not establish when changes were announced.",
    ),
    HeldSpec(
        "quandl-wiki",
        "equity",
        FILES,
        "ticker",
        (Input(KAGGLE / "quandl-wiki/WIKI_PRICES.csv", "date", reader="csv"),),
    ),
    HeldSpec(
        "stooq",
        "multi-asset",
        FILES,
        "ticker",
        (Input(MARKET / "stooq/2026-11-22/extracted/data/daily/**/*.txt", "<DATE>", reader="csv"),),
        note="Covers the extracted US, world and macro files. Empty files contribute zero rows.",
    ),
    HeldSpec(
        "arandkei",
        "equity",
        FILES,
        "ticker",
        (Input(KAGGLE / "arandkei-delisted/*.csv", "DATE", reader="csv"),),
    ),
    HeldSpec(
        "finzdata",
        "equity",
        FILES,
        "ticker",
        (
            Input(KAGGLE / "finzdata-2008-2009/prices_2008_2009.csv", "date", reader="csv"),
            Input(KAGGLE / "finzdata-2008-2009/companies.csv", "last_trading_date", reader="csv"),
            Input(KAGGLE / "finzdata-2008-2009/survivorship_case_results.csv", reader="csv"),
        ),
        note="Combines price rows, a list of companies and a third-party test comparison.",
    ),
    HeldSpec(
        "fama-french",
        "reference",
        FILES,
        "none",
        (Input(Path("external/french/*.zip"), "period", reader="french"),),
        unblocks="7 (factor comparison)",
        note="Rows include repeated periods across separate tables. Periods use their first day.",
    ),
    HeldSpec(
        "shiller",
        "reference",
        FILES,
        "none",
        (Input(Path("external/shiller/ie_data.xls"), "Date", reader="shiller"),),
        note="Monthly labels use the first day. Early historical dates are valid for this "
        "source but excluded from the range by the audit's common date rule.",
    ),
    HeldSpec(
        "alpaca-spy-minute-bars",
        "equity",
        FILES,
        "ticker",
        (Input(DATA / "intraday_momentum_r9/chunks/minute_bars_*.json", "t", reader="bars"),),
        note="SPY is implicit in the chunk requests. Bar times label trading minutes.",
    ),
    HeldSpec(
        "alpaca-sip",
        "equity",
        FILES,
        "ticker",
        (Input("https://docs.alpaca.markets/docs/about-market-data-api", reader="catalog"),),
        note="SIP is Alpaca's consolidated US exchange feed. The provider catalog has no "
        "local table to count. Held minute bars and forward bars have their own rows.",
    ),
    HeldSpec(
        "massive",
        "equity",
        FILES,
        "ticker",
        (
            Input(
                Path("b5_option_a/pilot-2024-12-10-2026-12-09/blobs/*"),
                "session_date",
                reader="massive",
            ),
            Input(
                Path("c8_option_a/pilot-2024-12-09-2026-12-08/blobs/*"),
                "session_date",
                reader="massive",
            ),
        ),
        unblocks="B5 and C8 (prospective ETF price coverage)",
        note="Counts saved price observations in both research pilots. The two pilots may "
        "contain the same session and asset. Provider-wide counts are unavailable offline.",
    ),
    HeldSpec(
        "state-street",
        "fund actions",
        FILES,
        "ticker",
        (
            Input(
                Path("b5_option_a/pilot-2024-12-10-2026-12-09/issuer/ssga-*.xlsx"),
                "EX-DATE",
                reader="distributions",
            ),
        ),
        unblocks="B5 and C8 (SPY and BIL distribution checks)",
        note="The retained distribution workbook covers multiple funds. An ex-date is "
        "the first trading day without the payout and gives no announcement time.",
    ),
    HeldSpec(
        "proshares",
        "fund actions",
        FILES,
        "ticker",
        (
            Input("https://www.proshares.com/resources/data-downloads", reader="catalog"),
            Input(
                "https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements",
                reader="catalog",
            ),
        ),
        unblocks="C8 (SSO split, distribution and tax checks)",
        note="Earlier work inspected issuer files. No retained source workbook was found "
        "in the held data. Issuer files are unmeasured in this offline run.",
    ),
)

# The audit JSON preserves the observations, while its report links to the endpoint catalog.
CANDIDATE_LOCATIONS = {
    "marketparquet": "https://marketparquet.com/guides/free-historical-stock-data",
    "jwigginton-sp500-eps": "https://huggingface.co/datasets/jwigginton/earnings-estimate-sp500",
    "chuyin-eps": "https://huggingface.co/datasets/chuyin0321/earnings-estimate-stocks",
    "equitai-pit-scores": "https://www.kaggle.com/datasets/equitai/point-in-time-us-equity-fundamental-scores",
    "finzdata-2008-delisted": "https://www.kaggle.com/datasets/finzdata/us-stocks-2008-2009-with-delisted-companies",
    "meliodaz-daily-crsp": "https://www.kaggle.com/datasets/meliodaz/daily-crsp-df",
    "meliodaz-crsp-68-24": "https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24",
    "options-dataset-hist": "https://api.github.com/repos/anahatsingh-ui/options-dataset-hist/contents",
    "dolthub-options": "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?q=SHOW+TABLES",
    "finra-reg-sho": "https://www.finra.org/filing-reporting/adf-regulation-sho-pilot-program",
    "osbap-bond-panel": "https://openbondassetpricing.com/",
    "wikimedia-pageviews": "https://dumps.wikimedia.org/other/pageviews/2026/2026-11/pageviews-20261102-120000.gz",
    "sec-edgar-logs": "https://www.sec.gov/data-research/sec-markets-data/edgar-log-file-data-sets",
    "gdelt-v2": "http://data.gdeltproject.org/gdeltv2/lastupdate.txt",
    "sec-nport": "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets",
    "brauer-fx-etf-pdf": "https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf",
    "peru-gdp-zenodo": "https://zenodo.org/api/records?q=Peru+GDP+real-time",
    "sffed-usmpd": (
        "https://www.frbsf.org/research-and-insights/data-and-indicators/"
        "us-monetary-policy-event-study-database/"
    ),
    "cboe-vix3m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "fraser-h15": "https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86",
    "chicagofed-nfci": "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv",
    "bis-cbpol": "https://data.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.US?lastNObservations=5&format=csv",
    "eia-natgas": "https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm",
    "eia-heating-oil": "https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm",
    "turtletrader-futures": "https://www.turtletrader.com/hpd/",
}
CANDIDATE_LINKS = {
    "jwigginton-sp500-eps": "2 (earnings estimate revisions)",
    "chuyin-eps": "2 (earnings estimate revisions)",
    "equitai-pit-scores": "7 (factor crowding)",
    "options-dataset-hist": "14 (option skew)",
    "dolthub-options": "14 (option skew)",
    "finra-reg-sho": "3 (short interest); 5 (short sellers)",
    "wikimedia-pageviews": "8 (retail attention)",
    "sec-edgar-logs": "8 (retail attention)",
    "gdelt-v2": "A8 (news sentiment)",
    "brauer-fx-etf-pdf": "A6 (ETF-implied FX expectations)",
    "sffed-usmpd": "B2 (FOMC country ETF price discovery)",
    "cboe-vix3m": "B6 (VIX term structure)",
    "chicagofed-nfci": "B12 (financial conditions)",
    "bis-cbpol": "A21 (dollar carry)",
    "eia-natgas": "A2 (commodity carry); A4 (futures basis)",
    "eia-heating-oil": "A2 (commodity carry); A4 (futures basis)",
    "turtletrader-futures": "A2 (commodity carry); A4 (futures basis)",
}


def candidate_rows(summary_path: Path) -> list[SourceRow]:
    """Preserve observed candidate fields and keep unmeasured full totals blank."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = []
    for lead in summary["leads"]:
        source_id = lead["lead_id"]
        columns = lead["columns"]
        observed = lead["error"] or lead["size_info"]
        rows.append(
            SourceRow(
                source_id,
                lead["family"],
                "candidate",
                CANDIDATE_LOCATIONS[source_id],
                ", ".join(columns),
                "ticker" if "symbol" in columns else "none",
                "",
                None,
                "none",
                CANDIDATE_LINKS.get(source_id, ""),
                "",
                f"Earlier probe: {lead['status']}. {observed} "
                f"Copied sample rows: {lead['sample_rows']}. "
                f"Copied sample span: {lead['date_span'] or 'none'}. "
                "Full inventory unmeasured. No public-date column verified.",
            )
        )
    return rows


def _dated_profile(rows: Iterable[str], columns: tuple[str, ...], column: str) -> TableProfile:
    """Profile observation dates from formats with one supplied date per row."""
    count = 0

    def dates() -> Iterable[str]:
        nonlocal count
        for label in rows:
            count += 1
            yield label

    first, last, invalid = _profile_dates(dates(), _latest_date())
    return TableProfile(count, columns, column, _iso(first), _iso(last), None, invalid)


def _record_profile(records: Iterable[dict[str, Any]], date_column: str) -> TableProfile:
    columns: dict[str, None] = {}

    def dates() -> Iterable[str]:
        for record in records:
            columns.update(dict.fromkeys(record))
            yield record[date_column]

    profile = _dated_profile(dates(), (), date_column)
    return replace(profile, columns=tuple(columns))


def _french(path: Path) -> TableProfile:
    columns: dict[str, None] = {"period": None}

    def dates() -> Iterable[str]:
        with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as member:
            for row in csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig")):
                if len(row) < 2:
                    continue
                label = row[0].strip()
                if not label:
                    columns.update(
                        dict.fromkeys(value.strip() for value in row[1:] if value.strip())
                    )
                elif label.isascii() and label.isdecimal() and len(label) in (4, 6, 8):
                    yield f"{label}-01-01" if len(label) == 4 else label

    profile = _dated_profile(dates(), (), "period")
    return replace(profile, columns=tuple(columns))


def _shiller(path: Path) -> TableProfile:
    import xlrd

    book = xlrd.open_workbook(path, on_demand=True)
    try:
        sheet = book.sheet_by_name("Data")
        columns = tuple(str(value).strip() for value in sheet.row_values(7) if value)
        labels = (
            f"{value:.2f}".replace(".", "-")
            for value in sheet.col_values(0, start_rowx=8)
            if isinstance(value, float)
        )
        return _dated_profile(labels, columns, "Date")
    finally:
        book.release_resources()


def _distributions(path: Path) -> TableProfile:
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        shared = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = [
            "".join(text.text or "" for text in item.findall(".//x:t", namespace))
            for item in shared
        ]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    def cells(row: ElementTree.Element) -> dict[str, str]:
        values = {}
        for cell in row:
            value = cell.findtext("x:v", namespaces=namespace)
            if value is not None:
                label = cell.attrib["r"].rstrip("0123456789")
                values[label] = strings[int(value)] if cell.get("t") == "s" else value
        return values

    rows = iter(sheet.findall("x:sheetData/x:row", namespace))
    heading = {value: key for key, value in cells(next(rows)).items()}
    ticker = heading["TICKER"]
    day = heading["EX-DATE"]
    return _dated_profile(
        (record.get(day, "") for row in rows if (record := cells(row)).get(ticker)),
        tuple(heading),
        "EX-DATE",
    )


def _matching_files(pattern: Path) -> list[Path]:
    pattern = pattern.absolute()
    anchor = Path(pattern.anchor)
    return sorted(path for path in anchor.glob(str(pattern.relative_to(anchor))) if path.is_file())


def _measure(conn: Any, source: Input, data: Path) -> TableProfile | None:
    if source.reader == "catalog":
        return None
    if source.reader == "sql":
        return profile_sql_table(
            conn, str(source.location), date_column=source.date_column, where=source.where
        )
    pattern = data / Path(source.location)
    paths = _matching_files(pattern)
    if not paths:
        raise FileNotFoundError(f"No held source files matched {pattern}")
    if source.reader == "massive":
        records = (json.loads(path.read_bytes()) for path in paths)
        bars = (
            record for record in records if "session_date" in record and "price_basis" in record
        )
        profile = _record_profile(bars, "session_date")
        if not profile.rows:
            raise ValueError(f"No saved price observations matched {pattern}")
        return profile

    def profiles() -> Iterable[TableProfile]:
        for path in paths:
            match source.reader:
                case "csv":
                    yield profile_csv(path, date_column=source.date_column)
                case "parquet":
                    yield profile_parquet(path, date_column=source.date_column)
                case "holdings":
                    profile = profile_csv(path)
                    yield TableProfile(
                        profile.rows, profile.columns, "file year", path.stem, path.stem, None, 0
                    )
                case "french":
                    yield _french(path)
                case "shiller":
                    yield _shiller(path)
                case "bars":
                    records = json.loads(path.read_bytes())["records"]
                    if records:
                        yield _record_profile(records, "t")
                case "distributions":
                    yield _distributions(path)
                case _:
                    raise ValueError(f"Unknown inventory reader {source.reader!r}")

    measured = _combine(profiles())
    if measured is None:
        raise ValueError(f"No readable observations matched {pattern}")
    return measured


def _combine(profiles: Iterable[TableProfile]) -> TableProfile | None:
    total = invalid = 0
    columns: dict[str, None] = {}
    labels: dict[str, None] = {}
    first = last = None
    measured = False
    for profile in profiles:
        measured = True
        total += profile.rows
        invalid += profile.impossible_dates
        columns.update(dict.fromkeys(profile.columns))
        if profile.date_column:
            labels[profile.date_column] = None
        if profile.date_min and (first is None or profile.date_min < first):
            first = profile.date_min
        if profile.date_max and (last is None or profile.date_max > last):
            last = profile.date_max
    if not measured:
        return None
    return TableProfile(
        total, tuple(columns), ", ".join(labels) or None, first, last, None, invalid
    )


def _location(source: Input, data: Path) -> str:
    if source.reader == "sql":
        return f"{source.location} WHERE {source.where}" if source.where else str(source.location)
    if source.reader == "catalog":
        return str(source.location)
    return str(data / Path(source.location))


def build_inventory(conn: Any, candidates_summary: Path) -> list[SourceRow]:
    """Measure every held input and append candidate observations from the prior audit."""
    return list(_iter_inventory(conn, candidates_summary))


def _iter_inventory(
    conn: Any, candidates_summary: Path, *, cached: Mapping[str, SourceRow] | None = None
) -> Iterator[SourceRow]:
    """Yield each source so the driver can save completed local-file measurements."""
    root = bootstrap(__file__)
    data = Path(os.environ.get("GGT_INVENTORY_PROJECT_DATA", root / "data"))
    for spec in HELD_SOURCE_SPECS:
        if spec.status == FILES and cached and spec.source_id in cached:
            LOG.info("Resuming %s from the checkpoint", spec.source_id)
            yield cached[spec.source_id]
            continue
        LOG.info("Measuring %s", spec.source_id)
        parts = [(source, _measure(conn, source, data)) for source in spec.inputs]
        profile = _combine(result for _, result in parts if result is not None)
        date_span = ""
        notes = [spec.note] if spec.note else []
        if profile:
            if profile.date_min:
                date_span = f"{profile.date_min} to {profile.date_max}"
            if profile.date_column:
                notes.append(f"Date span uses {profile.date_column}.")
            if profile.impossible_dates:
                notes.append(
                    f"Out-of-range dates excluded from the span: {profile.impossible_dates}."
                )
            if len(parts) > 1:
                notes.append(
                    "Measured counts by input: "
                    + ", ".join(
                        f"{_location(source, data)} = {result.rows}"
                        for source, result in parts
                        if result is not None
                    )
                    + "."
                )
        if spec.public_date_column == "none":
            notes.append("No public-date column verified.")
        yield SourceRow(
            spec.source_id,
            spec.family,
            spec.status,
            "; ".join(_location(source, data) for source in spec.inputs),
            ", ".join(profile.columns) if profile else "",
            spec.stock_id,
            date_span,
            profile.rows if profile else None,
            spec.public_date_column,
            spec.unblocks,
            datetime.now(UTC).isoformat() if profile else "",
            " ".join(notes),
        )
    yield from candidate_rows(candidates_summary)


def historical_comparison(conn: Any, rows: Sequence[SourceRow]) -> dict[str, Any]:
    """Compare like-for-like counts with the dated database inventory."""
    counts = {row.source_id: row.rows for row in rows}
    baseline = {
        "crsp-daily": 68_879_302,
        "mcgill": 273_373,
        "crsp-derived-bars": 68_879_302,
        "yahoo-daily": 5_777_834,
        "frozen-yahoo": 5_777_834,
        "spy-1993-99": 1_749,
        "sec-loads-4-through-9": 24_381_694,
        "sec-saved-responses": 706,
        "sp500-membership-vintages": 3,
        "sp500-latest-vintage-periods": 1_269,
        "form4-transactions": 783_982,
        "forward-collection": 0,
        "gu-kelly-xiu": 4_117_300,
        "spy-holdings-files": 26,
    }
    sec_counts = [counts[f"sec-load-{load_id}"] for load_id in range(4, 10)]
    if any(count is None for count in sec_counts):
        raise ValueError("A required SEC load is missing its row count")
    counts["sec-loads-4-through-9"] = sum(count for count in sec_counts if count is not None)
    counts["sec-saved-responses"] = sum(count for count in sec_counts[:2] if count is not None)
    counts["spy-holdings-files"] = len(
        _matching_files(EXPLORE / "s-and-p-500-holdings-and-weights-spy-2000-2024/*.csv")
    )
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT load_id, coverage_start, coverage_end FROM universe.loads "
            "WHERE index_name = 'sp500' ORDER BY load_id DESC LIMIT 1"
        )
        latest_load, start, end = cursor.fetchone()
        cursor.execute(
            "SELECT count(*) FROM universe.membership WHERE index_name = 'sp500' "
            "AND load_id <= %s AND (superseded_by_load_id IS NULL OR superseded_by_load_id > %s)",
            (latest_load, latest_load),
        )
        counts["sp500-latest-vintage-periods"] = cursor.fetchone()[0]
        cursor.execute(
            "SELECT relation, hypertable_size(relation::regclass) "
            "FROM (VALUES ('kaggle_crsp.daily'), ('market.daily_bars'), ('public.ohlcv')) "
            "AS relations(relation)"
        )
        sizes = dict(cursor.fetchall())
    return {
        "reference": "docs/database-inventory-2026-11-26.md",
        "exact_counts": {
            name: {"previous": previous, "current": counts[name]}
            for name, previous in baseline.items()
        },
        "approximate_reference_counts": {
            "insider-trades": {"previous_approx": 3_470_000, "current": counts["insider-trades"]},
            "sec-company-facts": {
                "previous_approx": 82_000_000,
                "current": counts["sec-company-facts"],
            },
        },
        "latest_sp500_vintage": {"load_id": latest_load, "start": _iso(start), "end": _iso(end)},
        "whole_hypertable_bytes": sizes,
    }


def write_inventory_csv(rows: Sequence[SourceRow], path: Path) -> None:
    """Write rows with a stable field order and blank unknown counts."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(SourceRow)])
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    atomic_write_text(path, stream.getvalue())
