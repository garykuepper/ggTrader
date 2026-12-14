"""Read dated identity, raw CRSP prices and held independent stock archives."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

import pyarrow.dataset as ds
from psycopg2.extras import RealDictCursor

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.json_safe import canonical_hash, json_safe
from ggTrader.utils.manifest import file_record

RELEASE_ID = 1
RAW_CRSP_LOAD = 1
MCGILL_LOAD = 2
DERIVED_CRSP_LOAD = 3
CRSP_SHA256 = "445f715b96262364e47f483bf544c057a4a278c45b8022fafce75b332d3fb080"
MCGILL_SHA256 = "f58266467eab590bc37bcb98e4bfcaa4e9a5d3335b74f226af41fa0f9e46a68e"

# Names used to find candidate records where the release-provided ticker leads were absent,
# came from an earlier issuer, or described an unrelated security.
NAME_SEARCHES = {
    "ALLE": "ALLEGION",
    "FCPT": "FOUR CORNER|FCPT",
    "SIG": "SIGNET",
    "CCI": "CROWN CASTLE",
    "JCI": "JOHNSON CONTROLS|TYCO INT",
    "SLB": "SCHLUMBERGER|^SLB$",
    "LIN": "LINDE|PRAXAIR",
    "MAC": "MACERICH",
    "LYB": "LYONDELL",
    "SPG": "SIMON PROP",
    "EG": "EVEREST",
    "WBD": "WARNER BROS|DISCOVERY",
    "KDP": "KEURIG|DR PEPPER",
    "ZBH": "ZIMMER",
}

# Issuer names from the SEC's exact dated filing index and the abbreviated names in
# the dated McGill records. The common-share code and historical CUSIP are checked
# separately at both endpoints, across a monthly bracket.
ISSUER_NAMES = {
    "NRG": ("NRG ENERGY", "NRG ENERGY"),
    "MOS": ("MOSAIC", "MOSAIC"),
    "PM": ("PHILIP MORRIS INTERNATIONAL", "PMI"),
    "HII": ("HUNTINGTON INGALLS INDUSTRIES", "HUNTINGTON US"),
    "T": ("AT&T", "AT&T"),
    "EXPE": ("EXPEDIA GROUP", "EXPEDIA GROUP"),
    "BKR": ("BAKER HUGHES", "BAKER HUGHES"),
    "CTVA": ("CORTEVA", "CORTEVA"),
    "SRE": ("SEMPRA", "SEMPRA"),
    "RTX": ("RAYTHEON TECHNOLOGIES", "RAYTHEON TECH"),
    "GPN": ("GLOBAL PAYMENTS", "GLOBAL PAYMENTS"),
    "FISV": ("FISERV", "FISERV"),
    "PYPL": ("PAYPAL HOLDINGS", "PAYPAL HLDG"),
    "FIS": ("FIDELITY NATIONAL INFORMATION SERVICES", "FIDELITY NTL INF"),
    "LDOS": ("LEIDOS HOLDINGS", "LEIDOS HOLDINGS"),
    "KDP": ("KEURIG DR PEPPER", "KEURIG DR PEPPER"),
    "ZBH": ("ZIMMER BIOMET", "ZIMMER BIOMET"),
}


def crsp_candidates(events: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the exact dates for all ticker, splice and dated name leads."""
    requests = [
        {
            "idx": row["index"],
            "cik": row["issuer_cik"],
            "public_day": row["filing_day"],
            "accession": row["filing_accession"],
            "symbol": row["symbol"],
            "entry_day": row["entry_day"],
            "exit_day": row["exit_day"],
            "alias": NAME_SEARCHES.get(row["symbol"]),
        }
        for row in events
    ]
    conn = connect_readonly()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT table_schema || '.' || table_name AS table_name,
                       string_agg(column_name, ', ' ORDER BY ordinal_position) AS columns
                FROM information_schema.columns
                WHERE (table_schema, table_name) IN (
                    ('ref','symbol_map'),('market','stock_spans'),('ref','splice_links'),
                    ('ref','loads'),('ref','release_loads'),('ref','releases'),
                    ('kaggle_crsp','daily'),('kaggle_chars','mcgill'),
                    ('sec','index_entries_complete'))
                GROUP BY 1 ORDER BY 1
            """)
            schema = {row["table_name"]: row["columns"] for row in cur}
            if len(schema) != 9:
                raise ValueError("One or more retained stock identity sources are missing")
            cur.execute(
                """
                SELECT p.role, l.load_id, l.file_sha256, l.content_sha256, l.parser_version,
                       l.checks->'derivation_identity' AS derivation_identity,
                       r.yahoo_fingerprint
                FROM ref.release_loads p
                JOIN ref.releases r ON r.release_id=p.release_id AND r.status='published'
                JOIN ref.loads l ON p.load_id=l.load_id AND l.status='complete'
                WHERE p.release_id=%s
                UNION ALL
                SELECT l.dataset, l.load_id, l.file_sha256, l.content_sha256, l.parser_version,
                       NULL, NULL
                FROM ref.loads l WHERE l.load_id=%s AND l.status='complete'
                ORDER BY 1
            """,
                (RELEASE_ID, RAW_CRSP_LOAD),
            )
            loads = {row["role"]: dict(row) for row in cur}
            if (
                loads.get("crsp-bars", {}).get("load_id") != DERIVED_CRSP_LOAD
                or loads.get("crsp-daily", {}).get("file_sha256") != CRSP_SHA256
                or loads.get("mcgill", {}).get("load_id") != MCGILL_LOAD
                or loads.get("mcgill", {}).get("file_sha256") != MCGILL_SHA256
                or loads["crsp-bars"]["derivation_identity"]["parent_load_id"] != RAW_CRSP_LOAD
            ):
                raise ValueError("Release 1 retained loads differ from the registered sources")
            cur.execute(
                """
              WITH q AS (SELECT * FROM jsonb_to_recordset(%(requests)s::jsonb)
                         AS q(idx int, cik bigint, public_day date, accession text,
                              symbol text, entry_day date, exit_day date, alias text)),
              candidates AS (
                SELECT q.idx, m.permno,
                       jsonb_agg(DISTINCT to_jsonb(m) - 'release_id'
                                 ORDER BY to_jsonb(m) - 'release_id') AS maps
                FROM q JOIN ref.symbol_map m ON m.release_id=%(release)s AND m.symbol=q.symbol
                GROUP BY q.idx,m.permno
              ), spans AS (
                SELECT q.idx,s.permno,to_jsonb(s) - 'release_id' AS span
                FROM q JOIN market.stock_spans s ON s.release_id=%(release)s AND s.symbol=q.symbol
              ), links AS (
                SELECT q.idx,l.permno,to_jsonb(l) - 'release_id' - 'join_returns' AS splice
                FROM q JOIN ref.splice_links l ON l.release_id=%(release)s AND l.symbol=q.symbol
              ), ids AS (
                SELECT idx,permno FROM candidates WHERE permno IS NOT NULL UNION
                SELECT idx,permno FROM spans WHERE permno IS NOT NULL UNION
                SELECT idx,permno FROM links WHERE permno IS NOT NULL UNION
                SELECT DISTINCT q.idx,m.permno FROM q JOIN kaggle_chars.mcgill m
                  ON m.load_id=%(mcgill)s AND q.alias IS NOT NULL AND upper(m.comp_name) ~ q.alias
                  AND m.date BETWEEN q.entry_day - 400 AND q.exit_day + 90
              )
              SELECT q.*, ids.permno, maps, span, splice,
                (SELECT jsonb_agg(to_jsonb(k)) FROM (
                   SELECT date,stock_ticker,comp_name,cusip,shrcd,exchcd
                   FROM kaggle_chars.mcgill m
                   WHERE m.load_id=%(mcgill)s AND m.permno=ids.permno
                     AND m.date BETWEEN q.entry_day - 400 AND q.exit_day + 90
                   ORDER BY date) k) AS mcgill,
                (SELECT jsonb_agg(to_jsonb(k)) FROM (
                   SELECT DISTINCT date_filed, company_name, form_type, filename, load_id
                   FROM sec.index_entries_complete s
                   WHERE s.cik=q.cik AND s.date_filed BETWEEN q.public_day - 5 AND q.public_day + 5
                     AND replace(regexp_replace(s.filename, '^.*/', ''), '-', '')
                         = q.accession || '.txt' AND s.form_type='4'
                   ORDER BY date_filed,company_name,filename,load_id) k) AS issuer_index,
                (SELECT jsonb_agg(to_jsonb(k)) FROM (
                   SELECT date,prc,shrcd,exchcd,shrout
                   FROM kaggle_crsp.daily d
                   WHERE d.load_id=%(crsp)s AND d.permno=ids.permno
                     AND d.date IN (q.entry_day,q.exit_day)
                   ORDER BY date) k) AS exact
              FROM q LEFT JOIN ids USING(idx) LEFT JOIN candidates USING(idx,permno)
              LEFT JOIN spans USING(idx,permno) LEFT JOIN links USING(idx,permno)
              ORDER BY q.idx,ids.permno
            """,
                {
                    "requests": json.dumps(requests),
                    "release": RELEASE_ID,
                    "mcgill": MCGILL_LOAD,
                    "crsp": RAW_CRSP_LOAD,
                },
            )
            entries = json_safe([dict(row) for row in cur])
            index_loads = sorted(
                {item["load_id"] for row in entries for item in row["issuer_index"] or []}
            )
            cur.execute(
                """
                SELECT load_id, dataset, file_sha256, content_sha256, parser_version
                FROM ref.loads WHERE load_id = ANY(%s) AND status='complete' ORDER BY load_id
                """,
                (index_loads,),
            )
            sec_index_loads = [dict(row) for row in cur]
    finally:
        conn.close()
    return {
        "schema": schema,
        "loads": loads,
        "observations_sha256": canonical_hash(entries),
        "sec_index_loads": sec_index_loads,
    }, entries


def has_dated_identity(candidate: dict[str, Any], event: dict[str, Any]) -> bool:
    """Join exact SEC issuer evidence to one common-share historical security."""
    names = ISSUER_NAMES.get(event["symbol"])
    if names is None or not any(
        row["company_name"].upper().startswith(names[0]) for row in candidate["issuer_index"] or []
    ):
        return False
    before = date.fromisoformat(event["entry_day"]) - timedelta(days=45)
    after = date.fromisoformat(event["exit_day"]) + timedelta(days=45)
    observations = sorted(
        (
            row
            for row in candidate["mcgill"] or []
            if before.isoformat() <= row["date"] <= after.isoformat()
        ),
        key=lambda row: row["date"],
    )
    left = [row for row in observations if row["date"] <= event["entry_day"]]
    right = [row for row in observations if row["date"] >= event["exit_day"]]
    if not left or not right:
        return False
    bracket = [row for row in observations if left[-1]["date"] <= row["date"] <= right[0]["date"]]
    identifiers = {(row["stock_ticker"], row["cusip"], row["shrcd"]) for row in bracket}
    if len(identifiers) != 1:
        return False
    symbol, cusip, share_code = next(iter(identifiers))
    return (
        symbol == event["symbol"]
        and len(cusip or "") == 8
        and share_code in {10, 11}
        and all((row["comp_name"] or "").upper().startswith(names[1]) for row in bracket)
        and all(row["shrcd"] == share_code for row in candidate["exact"] or [])
    )


def crsp_action_evidence(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read reported shares and total return across the Yahoo observation's exact dates."""
    conn = connect_readonly()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                WITH q AS (
                    SELECT * FROM jsonb_to_recordset(%s::jsonb)
                    AS q(permno bigint, date date, prior_date date)
                )
                SELECT q.permno, q.date, q.prior_date,
                       p.prc AS prior_close, d.prc AS close,
                       p.shrout AS prior_shares, d.shrout AS shares, d.ret AS total_return
                FROM q
                LEFT JOIN LATERAL (
                    SELECT prc, shrout FROM kaggle_crsp.daily
                    WHERE load_id=%s AND permno=q.permno AND date=q.prior_date
                    LIMIT 1
                ) p ON TRUE
                LEFT JOIN LATERAL (
                    SELECT prc, shrout, ret FROM kaggle_crsp.daily
                    WHERE load_id=%s AND permno=q.permno AND date=q.date
                    LIMIT 1
                ) d ON TRUE
                ORDER BY q.permno,q.date
                """,
                (json.dumps(requests), RAW_CRSP_LOAD, RAW_CRSP_LOAD),
            )
            return json_safe([dict(row) for row in cur])
    finally:
        conn.close()


def _has_archive_price(value: str | float | None) -> bool:
    """Recognize only a finite, positive archive price field."""
    if value is None or value == "":
        return False
    try:
        price = float(value)
    except ValueError:
        return False
    return isfinite(price) and price > 0


def _archive_rows(
    path: Path,
    requested: set[tuple[str, str]],
    *,
    symbol_first: bool,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Scan an archive once and retain only requested exact ticker/session rows."""
    results: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as source:
        header = next(csv.reader(source))
        for line in source:
            first, second, *_ = line.split(",", maxsplit=2)
            key = (first, second) if symbol_first else (second, first)
            if key in requested:
                raw = dict(zip(header, next(csv.reader([line])), strict=True))
                results[key].append(
                    {
                        "symbol": key[0],
                        "date": key[1],
                        "has_open": _has_archive_price(raw["open"]),
                        "has_close": _has_archive_price(raw["close"]),
                    }
                )
    return results


def archive_inventory(
    root: Path, events: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Inventory exact date leads without promoting any archive to a registered source."""
    requested = {
        (row["symbol"], row[field]) for row in events for field in ("entry_day", "exit_day")
    }
    kaggle = root / "kaggle/2026-11-22"
    wiki_path = kaggle / "quandl-wiki/WIKI_PRICES.csv"
    prices_path = kaggle / "finzdata-2008-2009/prices_2008_2009.csv"
    companies_path = kaggle / "finzdata-2008-2009/companies.csv"
    wiki = _archive_rows(wiki_path, requested, symbol_first=True)
    finzdata = _archive_rows(prices_path, requested, symbol_first=False)
    stooq_root = root / "stooq/2026-11-22/extracted/data/daily/us"
    stooq_files: dict[str, list[Path]] = defaultdict(list)
    requested_symbols = {symbol.replace("-", ".").lower() for symbol, _ in requested}
    for path in sorted(stooq_root.glob("* stocks/**/*.us.txt")):
        symbol = path.name.removesuffix(".us.txt")
        if symbol in requested_symbols:
            stooq_files[symbol].append(path)
    stooq: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    stooq_proofs = []
    for symbol, paths in sorted(stooq_files.items()):
        days = {
            day.replace("-", "")
            for ticker, day in requested
            if ticker.replace("-", ".").lower() == symbol
        }
        for path in paths:
            stooq_proofs.append(file_record(path))
            with path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    day = row["<DATE>"]
                    if day in days:
                        iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
                        stooq[symbol, iso].append(
                            {
                                "file": str(path),
                                "date": iso,
                                "symbol": row["<TICKER>"],
                                "has_open": _has_archive_price(row["<OPEN>"]),
                                "has_close": _has_archive_price(row["<CLOSE>"]),
                            }
                        )
    yahoo_path = (
        root
        / "kaggle/explore-2026-11-22/s-and-p-500-quantitative-daily-features-and-pit-dataset"
        / "s_and_p_500_prices.parquet"
    )
    yahoo: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    missing = {
        (row["symbol"], row[side])
        for row in events
        if row["exclusion_reason"] == "yahoo_exact_open_missing"
        for side in ("entry_day", "exit_day")
    }
    market = ds.dataset(yahoo_path)
    for row in market.to_table(
        columns=["Date", "Ticker", "Open", "Close"],
        filter=ds.field("Ticker").isin(sorted({symbol for symbol, _ in missing})),
    ).to_pylist():
        day = row["Date"].date().isoformat()
        key = row["Ticker"], day
        if key in missing:
            yahoo[key].append(
                {
                    "symbol": row["Ticker"],
                    "date": day,
                    "has_open": _has_archive_price(row["Open"]),
                    "has_close": _has_archive_price(row["Close"]),
                }
            )
    details = {}
    for row in events:
        ticker = row["symbol"]
        details[row["index"]] = {
            source: {
                "entry": results.get((key, row["entry_day"]), []),
                "exit": results.get((key, row["exit_day"]), []),
            }
            for source, results, key in (
                ("quandl_wiki", wiki, ticker),
                ("finzdata", finzdata, ticker),
                ("stooq", stooq, ticker.replace("-", ".").lower()),
                ("archived_yfinance_derivative", yahoo, ticker),
            )
        }
    provenance = {
        "source_description": file_record(root / "README.md"),
        "quandl_wiki": {
            "file": file_record(wiki_path),
            "price_basis": "separate nominal and adjusted OHLC fields; named action fields",
            "security_identity": "ticker and date only in the file",
            "permitted_use": "license and provenance of this retained copy are unverified",
        },
        "finzdata": {
            "files": [file_record(path) for path in (prices_path, companies_path)],
            "price_basis": "OHLC; contemporaneous share basis has not been demonstrated",
            "security_identity": "ticker and dated records; no historical security number",
            "permitted_use": "permission to use as registered input has not been established",
        },
        "archived_yfinance_derivative": {
            "file": file_record(yahoo_path),
            "scope": "entries with a missing open in the registered Yahoo capture",
            "price_basis": "Yahoo-derived OHLC and adjusted close; exact trade units unverified",
            "security_identity": "ticker and date in the price file",
            "permitted_use": "would need owner approval to amend the registered capture source",
        },
        "stooq": {
            "files": stooq_proofs,
            "price_basis": "prices adjusted for splits and distributions; no nominal series",
            "security_identity": "ticker and date only, with survivor coverage",
            "permitted_use": "permission to use as registered input has not been established",
        },
    }
    for provider, record in provenance.items():
        if provider == "source_description":
            continue
        entry_count = exit_count = pair_count = 0
        for item in details.values():
            entry = any(row["has_open"] and row["has_close"] for row in item[provider]["entry"])
            exit_day = any(row["has_open"] and row["has_close"] for row in item[provider]["exit"])
            entry_count += entry
            exit_count += exit_day
            pair_count += entry and exit_day
        record["both_exact_dates_by_ticker"] = pair_count
        record["entry_exact_dates_by_ticker"] = entry_count
        record["exit_exact_dates_by_ticker"] = exit_count
        record["accepted_as_registered_input"] = 0
    return provenance, details
