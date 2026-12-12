"""Extract SEC submissions and measure exact matches to insider transactions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import IO, Any, NamedTuple
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ggTrader.utils.binding import binding
from ggTrader.utils.io import write_json
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import bootstrap, study_dir

ROOT = bootstrap(__file__)

from filing_coverage import FilingCoverage  # noqa: E402
from join_filings import EASTERN, EVAL_START, accession_keys, calendar_dates  # noqa: E402

EVAL_END = "2026-12-11"
FORM4_FORMS = frozenset({"4", "4/A"})
FORM144_FORMS = frozenset({"144", "144/A"})
FORMS = FORM4_FORMS | FORM144_FORMS | {"3", "3/A", "5", "5/A"}
COLUMNS = ("accessionNumber", "form", "filingDate", "acceptanceDateTime")
MEMBER_NAME = re.compile(r"CIK([0-9]{10})(-submissions-[0-9]+)?\.json")
ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")
UTC_CLOCK = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z")
BATCH_SIZE = 50_000
SPOT_CHECKS = {
    "0000320193-25-000016": "2025-02-04T18:31:18",
    "0001767094-25-000005": "2025-08-12T18:30:19",
}


def filing_schema() -> pa.Schema:
    """Return the Parquet schema for extracted filings (built on demand, not at import)."""
    return pa.schema(
        [
            ("cik", pa.string()),
            ("accession_number", pa.string()),
            ("form", pa.string()),
            ("filing_date", pa.date32()),
            ("accepted_at_utc", pa.timestamp("us", tz="UTC")),
        ],
        metadata={
            b"clock_semantics": b"Stated SEC submissions clock; see filing index spot checks."
        },
    )


class Filing(NamedTuple):
    """Metadata for one filing in one CIK's submissions history."""

    cik: str
    accession_number: str
    form: str
    filing_date: date | None
    accepted_at_utc: datetime | None


def read_member(source: IO[bytes], name: str, *, forms: frozenset[str] = FORMS) -> Iterator[Filing]:
    """Yield selected filings from a recent or historical SEC JSON member.

    The Z suffix gives the timestamp's stated time zone. Agreement with the
    filing index is an independent check on whether the stated instant is right.
    """
    match = MEMBER_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected submission member name: {name}")
    cik, historical = match.groups()
    payload = json.load(source)
    if not historical:
        if str(payload["cik"]).zfill(10) != cik:
            raise ValueError(f"CIK differs from the member name: {name}")
        payload = payload["filings"]["recent"]

    try:
        for accession, form, filed, accepted in zip(*(payload[c] for c in COLUMNS), strict=True):
            if form not in forms:
                continue
            if not isinstance(accession, str) or not ACCESSION.fullmatch(accession):
                raise ValueError("Invalid filing accession")
            try:
                filing_date = date.fromisoformat(filed)
            except (TypeError, ValueError):
                filing_date = None
            accepted_at = None
            if isinstance(accepted, str) and UTC_CLOCK.fullmatch(accepted):
                try:
                    accepted_at = datetime.fromisoformat(accepted)
                except ValueError:
                    pass
            yield Filing(cik, accession, form, filing_date, accepted_at)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid filings array in {name}: {exc}") from exc


class BulkSubmissions:
    """Stream an SEC ZIP into a compact, append-only output file."""

    def __init__(self, archive: Path) -> None:
        """Pin the path to the downloaded archive."""
        self.archive = archive

    def build(self, dest: Path) -> dict[str, Any]:
        """Read one member at a time and publish only a complete Parquet file."""
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        temporary = dest.with_suffix(dest.suffix + ".part")
        members: Counter[str] = Counter()
        rows: Counter[str] = Counter()
        missing_dates: Counter[str] = Counter()
        missing_clocks: Counter[str] = Counter()
        batch: list[Filing] = []
        output = temporary.open("xb")
        try:
            with output, pq.ParquetWriter(output, filing_schema(), compression="zstd") as writer:
                with ZipFile(self.archive) as archive:
                    for member in archive.infolist():
                        match = MEMBER_NAME.fullmatch(member.filename)
                        if match is None:
                            members["other"] += 1
                            continue
                        members["historical" if match[2] else "recent"] += 1
                        with archive.open(member) as source:
                            for row in read_member(source, member.filename):
                                rows[row.form] += 1
                                if row.filing_date is None:
                                    missing_dates[row.form] += 1
                                if row.accepted_at_utc is None:
                                    missing_clocks[row.form] += 1
                                batch.append(row)
                                if len(batch) >= BATCH_SIZE:
                                    self._write_batch(writer, batch)
                    self._write_batch(writer, batch)
            dest.hardlink_to(temporary)
        finally:
            temporary.unlink()
        return {
            "members": dict(members),
            "rows_by_form": dict(rows),
            "missing_dates_by_form": dict(missing_dates),
            "missing_clocks_by_form": dict(missing_clocks),
        }

    @staticmethod
    def _write_batch(writer: pq.ParquetWriter, rows: list[Filing]) -> None:
        """Flush one bounded batch and release its Python objects."""
        if rows:
            rows_table = pa.Table.from_pylist([row._asdict() for row in rows], filing_schema())
            writer.write_table(rows_table)
            rows.clear()


def match_accessions(trades: pd.DataFrame, submissions: pd.DataFrame) -> pd.DataFrame:
    """Attach exact Form 4/4-A clocks and preserve missing and conflicting matches."""
    matches = trades.copy()
    if "accession_number" in trades:
        keys = accession_keys(trades["accession_number"])
        form4 = submissions.loc[
            submissions["form"].isin(FORM4_FORMS), ["accession_number", "accepted_at_utc"]
        ].copy()
        form4["key"] = accession_keys(form4.pop("accession_number"))
        form4 = form4.dropna(subset=["key"])
        clocks = form4.dropna().drop_duplicates()
        conflicts = clocks["key"].duplicated(keep=False)
        lookup = clocks.loc[~conflicts].set_index("key")["accepted_at_utc"]
        matches["accession_found"] = keys.isin(form4["key"])
        matches["clock_conflict"] = keys.isin(clocks.loc[conflicts, "key"])
        matches["accepted_at_utc"] = lookup.reindex(keys).set_axis(matches.index)
    else:
        matches["accession_found"] = False
        matches["clock_conflict"] = False
        matches["accepted_at_utc"] = pd.Series(
            pd.NaT, index=trades.index, dtype="datetime64[us, UTC]"
        )
    return matches


def summarize_matches(results: pd.DataFrame) -> dict[str, Any]:
    """Count eligible matches and report timing from the source's stated clocks."""
    dates = calendar_dates(results["transaction_date"])
    keys = accession_keys(results.get("accession_number"))
    accepted = results["accepted_at_utc"].dt.tz_convert(EASTERN)
    raw_clock = accepted.notna()
    acceptance_days = accepted.dt.tz_localize(None).dt.normalize()
    lag = (acceptance_days - dates).dt.days
    negative = lag.lt(0)
    gaps = lag.loc[raw_clock]
    by_year = (
        pd.DataFrame(
            {
                "accession_rows": results["accession_found"],
                "matched_rows": raw_clock,
                "accepted_before_transaction_rows": negative,
            }
        )
        .groupby(dates.dt.year)
        .agg(
            {
                "accession_rows": ["size", "sum"],
                "matched_rows": "sum",
                "accepted_before_transaction_rows": "sum",
            }
        )
    )
    by_year.columns = [
        "eligible_rows",
        "accession_rows",
        "matched_rows",
        "accepted_before_transaction_rows",
    ]
    by_year["unmatched_rows"] = by_year["eligible_rows"] - by_year["matched_rows"]
    by_year["match_rate"] = by_year["matched_rows"] / by_year["eligible_rows"]
    filings = (
        accepted.loc[raw_clock] if keys.empty else accepted.loc[raw_clock & ~keys.duplicated()]
    )
    matched = int(raw_clock.sum())
    return {
        "eligible_rows": len(results),
        "eligible_distinct_accessions": int(keys.nunique()),
        "invalid_accession_rows": len(results) if keys.empty else int(keys.isna().sum()),
        "accession_rows": int(results["accession_found"].sum()),
        "accession_rows_with_conflicting_clocks": int(results["clock_conflict"].sum()),
        "accessions_with_conflicting_clocks": int(keys.loc[results["clock_conflict"]].nunique())
        if not keys.empty
        else 0,
        "matched_rows": matched,
        "unmatched_rows": len(results) - matched,
        "match_rate": matched / len(results) if len(results) else None,
        "accepted_before_transaction_rows": int(negative.sum()),
        "accepted_before_transaction_records": _timing_records(results, negative),
        "accepted_before_transaction_distinct_filings": int(keys.loc[negative].nunique())
        if not keys.empty
        else 0,
        "matched_rows_with_filing_date_after_acceptance_day": (
            int(acceptance_days.lt(calendar_dates(results["filing_date"])).sum())
            if "filing_date" in results
            else None
        ),
        "raw_calendar_day_lag": None
        if gaps.empty
        else {
            "min": int(gaps.min()),
            "median": float(gaps.median()),
            "p90": float(gaps.quantile(0.9)),
            "max": int(gaps.max()),
        },
        "max_lag_examples": _timing_records(results, lag.eq(gaps.max()), limit=5),
        "raw_session": _session_counts(filings),
        "match_by_year": by_year.reset_index(names="year").to_dict("records"),
    }


def _timing_records(
    results: pd.DataFrame, mask: pd.Series, *, limit: int | None = None
) -> list[dict[str, str]]:
    """Record exact public filing IDs for an unusual timing observation."""
    if not mask.any():
        return []
    fields = ["accession_number", "transaction_date", "accepted_at_utc"]
    rows = results.loc[mask, fields].drop_duplicates().sort_values(fields)
    return [
        {
            "accession_number": accession,
            "transaction_date": pd.Timestamp(trade_date).date().isoformat(),
            "stated_accepted_at_utc": utc.isoformat(),
        }
        for accession, trade_date, utc in rows.iloc[:limit].itertuples(index=False, name=None)
    ]


def _session_counts(times: pd.Series) -> dict[str, int | float | None]:
    """Count filings after 16:00 Eastern or on an Eastern weekend."""
    local = times.dt.tz_localize(None)
    since_midnight = local - local.dt.normalize()
    late = since_midnight.gt(pd.Timedelta(hours=16))
    weekend = times.dt.day_of_week.ge(5)
    return {
        "distinct_filings": len(times),
        "after_1600_filings": int(late.sum()),
        "after_1600_share": float(late.mean()) if len(times) else None,
        "weekend_filings": int(weekend.sum()),
        "weekend_share": float(weekend.mean()) if len(times) else None,
        "after_1600_or_weekend_filings": int((late | weekend).sum()),
        "after_1600_or_weekend_share": float((late | weekend).mean()) if len(times) else None,
    }


class BulkCoverage(FilingCoverage):
    """Measure the live and retained datasets against the stated SEC bulk clocks."""

    def measure_bulk(self, parquet: Path, insider_path: Path) -> dict[str, Any]:
        """Read the pinned bulk table and remeasure both source populations."""
        live_schema, form4, counts = self._read_form4()
        excluded = counts["missing_date_rows"] + counts["outside_date_window_rows"]
        excluded += counts["transaction_after_filing"]
        if len(form4) + excluded != counts["rows"]:
            raise ValueError("Live Form 4 exclusion counts did not reconcile")
        insider_file = pq.ParquetFile(insider_path)
        columns = insider_file.schema_arrow.names
        fields = [column for column in ("date", "accession_number") if column in columns]
        insider = (
            insider_file.read(columns=fields)
            .to_pandas()
            .rename(columns={"date": "transaction_date"})
        )
        dates = calendar_dates(insider["transaction_date"])
        in_window = dates.between(pd.Timestamp(self.start), pd.Timestamp(self.end))
        missing = int(dates.isna().sum())
        outside = int((dates.notna() & ~in_window).sum())
        if int(in_window.sum()) + missing + outside != len(insider):
            raise ValueError("Retained insider date counts did not reconcile")
        accessions = form4["accession_number"]
        if "accession_number" in insider:
            accessions = pd.concat([accessions, insider.loc[in_window, "accession_number"]])
        clock_table, notices = self._select_filings(parquet, accessions)
        notice_stats = {}
        for form, group in notices.groupby("form"):
            notice_dates = calendar_dates(group["filing_date"]).dropna()
            notice_stats[form] = {
                "distinct_accessions": int(group["accession_number"].nunique()),
                "distinct_accessions_with_stated_clock": int(
                    group.loc[group["accepted_at_utc"].notna(), "accession_number"].nunique()
                ),
                "first_filing_date": (
                    None if notice_dates.empty else notice_dates.min().date().isoformat()
                ),
                "last_filing_date": (
                    None if notice_dates.empty else notice_dates.max().date().isoformat()
                ),
            }
        # Only these two official index pages were inspected for this measurement.
        spot_checks = self._compare_index(clock_table)
        form4_result = match_accessions(form4, clock_table)
        live_result = summarize_matches(form4_result)
        p_rows = form4_result.loc[form4_result["transaction_code"].eq("P"), "accepted_at_utc"]
        return {
            "live_schema": live_schema,
            "form4": {
                **counts,
                **live_result,
                "code_p_rows": len(p_rows),
                "code_p_rows_with_stated_clock": int(p_rows.notna().sum()),
                "conflicting_clock_span_seconds": self._conflict_spans(clock_table, form4_result),
            },
            "insider_trades": {
                "file": file_record(insider_path),
                "columns": columns,
                "rows": len(insider),
                "missing_date_rows": missing,
                "outside_date_window_rows": outside,
                **summarize_matches(match_accessions(insider.loc[in_window], clock_table)),
            },
            "form144": notice_stats,
            "index_spot_checks": spot_checks,
            "stated_clocks_agree_with_both_index_samples": all(
                item["bulk_minus_index_seconds"] == [0.0] for item in spot_checks
            ),
        }

    @staticmethod
    def _conflict_spans(clocks: pd.DataFrame, trades: pd.DataFrame) -> dict[float, int]:
        """Count distinct trade filings by the spread between conflicting clocks."""
        ids = accession_keys(trades.loc[trades["clock_conflict"], "accession_number"]).unique()
        keys = accession_keys(clocks["accession_number"])
        candidates = clocks.loc[keys.isin(ids), "accepted_at_utc"].groupby(keys).agg(["min", "max"])
        differences = (candidates["max"] - candidates["min"]).dt.total_seconds()
        return {float(span): int(count) for span, count in differences.value_counts().items()}

    @staticmethod
    def _select_filings(parquet: Path, accessions: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Scan bounded batches and keep only relevant Form 4s and all notices."""
        keys = accession_keys(accessions).dropna().unique()
        formatted = [f"{key[:10]}-{key[10:12]}-{key[12:]}" for key in keys]
        wanted = pa.array([*formatted, *SPOT_CHECKS], type=pa.string())
        form4 = pa.array(sorted(FORM4_FORMS))
        form144 = pa.array(sorted(FORM144_FORMS))
        source = pq.ParquetFile(parquet)
        fields = ["accession_number", "form", "filing_date", "accepted_at_utc"]
        schema = pa.schema([source.schema_arrow.field(field) for field in fields])
        clocks, notices = [], []
        for batch in source.iter_batches(batch_size=BATCH_SIZE, columns=fields, use_threads=False):
            is_form4 = pc.is_in(batch["form"], value_set=form4)
            clock_batch = batch.filter(is_form4)
            clocks.append(
                clock_batch.filter(pc.is_in(clock_batch["accession_number"], value_set=wanted))
            )
            notices.append(batch.filter(pc.is_in(batch["form"], value_set=form144)))
        return (
            pa.Table.from_batches(clocks, schema=schema).to_pandas(),
            pa.Table.from_batches(notices, schema=schema).to_pandas(),
        )

    @staticmethod
    def _compare_index(clocks: pd.DataFrame) -> list[dict[str, Any]]:
        """Compare two copied index readings with the remeasured bulk clocks."""
        checks = []
        for accession, index_eastern in SPOT_CHECKS.items():
            compact = accession.replace("-", "")
            values = clocks.loc[clocks["accession_number"].eq(accession), "accepted_at_utc"]
            expected = pd.Timestamp(index_eastern).tz_localize(EASTERN).tz_convert("UTC")
            unique_clocks = sorted(values.dropna().unique())
            checks.append(
                {
                    "accession_number": accession,
                    "index_url": (
                        f"https://www.sec.gov/Archives/edgar/data/320193/{compact}/{accession}-index.htm"
                    ),
                    "index_eastern": index_eastern,
                    "index_utc": expected.isoformat(),
                    "bulk_rows": len(values),
                    "bulk_utc": [value.isoformat() for value in unique_clocks],
                    "bulk_minus_index_seconds": [
                        (value - expected).total_seconds() for value in unique_clocks
                    ],
                }
            )
        return checks


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the build and measure commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="extract selected filings from the ZIP")
    build.add_argument("archive", type=Path)
    build.add_argument("parquet", type=Path)
    build.add_argument("--build-record", type=Path, required=True)
    measure = subparsers.add_parser("measure", help="join the extracted filings to held trades")
    measure.add_argument("parquet", type=Path)
    measure.add_argument("--build-record", type=Path, required=True)
    measure.add_argument("--insider-trades", type=Path, required=True)
    measure.add_argument("--eval-start", default=EVAL_START)
    measure.add_argument("--eval-end", default=EVAL_END)
    measure.add_argument("--out", type=Path, default=study_dir(__file__) / "_bulk_form4.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build the extracted table or measure it with explicit eligibility dates."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        if args.build_record.exists() or args.build_record.is_symlink():
            raise FileExistsError(args.build_record)
        archive = file_record(args.archive)
        extracted = BulkSubmissions(args.archive).build(args.parquet)
        write_json(
            args.build_record,
            {
                "archive": archive,
                "parquet": file_record(args.parquet),
                "extraction": extracted,
                "provenance": binding(ROOT),
            },
            strict=True,
        )
    else:
        build_record = json.loads(args.build_record.read_text(encoding="utf-8"))
        parquet = file_record(args.parquet)
        if parquet["sha256"] != build_record["parquet"]["sha256"]:
            raise ValueError("Extracted table differs from the recorded build")
        result = BulkCoverage(args.eval_start, args.eval_end).measure_bulk(
            args.parquet, args.insider_trades
        )
        write_json(
            args.out,
            {
                "study": "filing-timestamps",
                "eval_start": args.eval_start,
                "eval_end": args.eval_end,
                "result": result,
                "build": build_record,
                "provenance": binding(ROOT),
            },
            strict=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
