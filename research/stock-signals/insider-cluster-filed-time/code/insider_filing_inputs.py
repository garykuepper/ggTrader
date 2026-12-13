"""Read live code-P purchases and attach filing clocks from held SEC submissions."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from insider_cluster_filed_time import EASTERN, Purchase, plan_status_unverifiable

from ggTrader.data.bars import connect_readonly
from ggTrader.data.core.index_constituents import normalize_yf_ticker
from ggTrader.utils.json_safe import canonical_hash
from ggTrader.utils.manifest import file_record

FORM4_FIELDS = (
    "issuer_cik",
    "insider_cik",
    "symbol",
    "accession_number",
    "transaction_date",
    "filing_date",
    "is_10b5_1_plan",
    "acquired_disposed_code",
    "shares",
    "price_per_share",
)
FORM4_QUERY = """
SELECT issuer_cik, insider_cik, symbol, accession_number, transaction_date,
       filing_date, is_10b5_1_plan, acquired_disposed_code, shares, price_per_share
FROM public.form4_transactions
WHERE transaction_code = 'P'
  AND transaction_date BETWEEN '1900-01-01' AND %(end)s
  AND filing_date BETWEEN '1900-01-01' AND %(filing_end)s
  AND transaction_date <= filing_date
ORDER BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
"""
SEC_FIELDS = ("cik", "accession_number", "form", "accepted_at_utc")
BATCH_SIZE = 50_000


def read_purchases(end: date, filing_end: date) -> pd.DataFrame:
    """Read bounded code P rows from a single read-only database snapshot."""
    with closing(connect_readonly()) as conn:
        conn.set_session(isolation_level="REPEATABLE READ", readonly=True, autocommit=False)
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name='form4_transactions'"
            )
            missing = set((*FORM4_FIELDS, "transaction_code")) - {row[0] for row in cursor}
            if missing:
                raise ValueError(f"public.form4_transactions is missing {sorted(missing)}")
            cursor.execute(FORM4_QUERY, {"end": end, "filing_end": filing_end})
            return pd.DataFrame.from_records(cursor.fetchall(), columns=FORM4_FIELDS)


def accession_keys(values: pd.Series) -> pd.Series:
    """Normalize the exact identifiers using the filing audit's join convention."""
    text = values.astype("string").str.strip()
    valid = text.str.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}|[0-9]{9,18}")
    return text.where(valid).str.replace("-", "", regex=False).str.zfill(18)


def read_clocks(
    path: Path, accessions: pd.Series
) -> dict[str, list[tuple[int, str, pd.Timestamp]]]:
    """Scan a bounded batch at a time and retain matching SEC Form 4/4-A rows."""
    formatted = [f"{key[:10]}-{key[10:12]}-{key[12:]}" for key in accessions.dropna().unique()]
    wanted = pa.array(formatted, type=pa.string())
    forms = pa.array(["4", "4/A"])
    matched = defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=SEC_FIELDS):
        keep = pc.and_(
            pc.is_in(batch["accession_number"], value_set=wanted),
            pc.is_in(batch["form"], value_set=forms),
        )
        for cik, accession, form, accepted in (
            batch.filter(keep).to_pandas().itertuples(index=False, name=None)
        ):
            matched[accession.replace("-", "")].append((int(cik), form, accepted))
    return dict(matched)


def match_purchases(
    rows: pd.DataFrame,
    clocks: dict[str, list[tuple[int, str, pd.Timestamp]]],
    header_conflicts: frozenset[str] = frozenset(),
) -> tuple[list[Purchase], dict[str, Any]]:
    """Keep exact verified clocks and mark substitutes for exclusion estimates only."""
    counts: Counter[str] = Counter()
    purchases = []
    cleaned = rows.assign(accession_number=accession_keys(rows["accession_number"]))
    for row in cleaned.itertuples(index=False):
        if (
            not row.symbol
            or not row.symbol.strip()
            or pd.isna(row.issuer_cik)
            or row.issuer_cik <= 0
            or pd.isna(row.insider_cik)
            or row.insider_cik <= 0
            or row.acquired_disposed_code != "A"
            or not row.shares > 0
            or not row.price_per_share > 0
        ):
            counts["ineligible_purchase_or_identity_rows"] += 1
            continue
        copies = clocks.get(row.accession_number, [])
        originals = [copy for copy in copies if copy[1] == "4"]
        if copies and not originals:
            counts["amendment_only_rows"] += 1
            continue
        times = sorted({clock for _, _, clock in copies if pd.notna(clock)})
        if not times:
            status = "missing"
            # Filing date is used solely in the missing-clock loss estimate.
            accepted = (
                pd.Timestamp(row.filing_date, tz=EASTERN) + pd.Timedelta(hours=23)
            ).tz_convert("UTC")
        elif len(times) > 1 or row.accession_number in header_conflicts:
            status, accepted = "conflicting", times[0]
        elif not any(cik == row.issuer_cik for cik, _, _ in originals):
            status, accepted = "issuer_unconfirmed", times[0]
        else:
            status, accepted = "matched", times[0]
        if accepted.tz_convert(EASTERN).date() < row.transaction_date:
            status = "clock_before_trade"
        counts[f"{status}_rows"] += 1
        purchase = Purchase(
            int(row.issuer_cik),
            int(row.insider_cik),
            normalize_yf_ticker(row.symbol),
            row.accession_number if pd.notna(row.accession_number) else "",
            row.transaction_date,
            row.filing_date,
            accepted,
            status,
            None if pd.isna(row.is_10b5_1_plan) else bool(row.is_10b5_1_plan),
        )
        counts["stored_plan_missing_rows"] += int(purchase.plan is None)
        counts["stored_plan_true_rows"] += int(purchase.plan is True)
        counts["stored_plan_false_rows"] += int(purchase.plan is False)
        counts["plan_flag_missing_or_pre_checkbox_rows"] += int(plan_status_unverifiable(purchase))
        purchases.append(purchase)
    return purchases, {
        "code_p_rows": len(rows),
        "sha256": canonical_hash(rows.to_json(orient="values", date_format="iso")),
        "counts": dict(sorted(counts.items())),
        "first_filing_date": str(rows["filing_date"].min()) if len(rows) else None,
        "last_filing_date": str(rows["filing_date"].max()) if len(rows) else None,
    }


def read_header_sample(manifest: Path) -> list[dict[str, Any]]:
    """Read the new Form 4 sample and check the downloaded bytes against its manifest."""
    results = []
    for record in json.loads(manifest.read_text()):
        path = manifest.parent / Path(record["path"]).name
        result = {
            "source": record["source_id"],
            "url": record["url"],
            "accession": path.stem.replace("-", ""),
            "http_status": record["http_status"],
            "sha256": record["sha256"],
            "header_utc": None,
        }
        if record["complete"]:
            result.update(_read_header(path, record["sha256"]))
        results.append(result)
    return results


def _read_header(path: Path, expected: str) -> dict[str, Any]:
    """Read the stated Eastern acceptance time and the raw checkbox text."""
    if file_record(path)["sha256"] != expected:
        raise ValueError(f"Downloaded filing hash differs for {path.name}")
    raw = path.read_bytes()
    stamp = re.search(rb"<ACCEPTANCE-DATETIME>([0-9]{14})", raw)
    key = re.search(rb"ACCESSION NUMBER:\s*(\S+)", raw)
    checkbox = re.search(rb"<aff10b5One>\s*(?:<value>\s*)?(true|false|0|1)", raw, re.I)
    if stamp is None or key is None or key[1].decode() != path.stem:
        raise ValueError(f"Malformed acceptance header in {path.name}")
    eastern = datetime.strptime(stamp[1].decode(), "%Y%m%d%H%M%S")
    return {
        "header_utc": pd.Timestamp(eastern, tz=EASTERN).tz_convert("UTC").isoformat(),
        "checkbox_text": checkbox[1].decode() if checkbox is not None else None,
    }


def compare_headers(
    sample: list[dict[str, Any]], clocks: dict[str, list[tuple[int, str, pd.Timestamp]]]
) -> list[dict[str, Any]]:
    """Compare each sampled header with every distinct stated time in the bulk archive."""
    results = []
    for row in sample:
        values = sorted(
            {clock for _, _, clock in clocks.get(row["accession"], []) if pd.notna(clock)}
        )
        header = row["header_utc"]
        results.append(
            {
                **row,
                "bulk_clocks_utc": [value.isoformat() for value in values],
                "bulk_minus_header_seconds": (
                    [(value - pd.Timestamp(header)).total_seconds() for value in values]
                    if header is not None
                    else []
                ),
            }
        )
    return results
