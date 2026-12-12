"""Measure filing-clock coverage from the live trade table and retained exports."""

from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from join_filings import EASTERN, accession_keys, calendar_dates, public_time_for
from pandas_market_calendars import get_calendar

from ggTrader.data.bars import connect_readonly
from ggTrader.utils.manifest import file_record

FORM4_TABLE = "public.form4_transactions"
LIVE_SCHEMA_SQL = """
SELECT table_schema || '.' || table_name AS relation, column_name, data_type
FROM information_schema.columns
WHERE table_schema !~ '^(_timescaledb|pg_|information_schema)'
  AND table_name ~ 'form4|form144|insider|submission|company_fact|filing_headers|index_entries'
ORDER BY relation, ordinal_position
"""
LIVE_HYPERTABLE_SQL = """
SELECT hypertable_schema || '.' || hypertable_name,
       hypertable_size(format('%%I.%%I', hypertable_schema, hypertable_name)::regclass)
FROM timescaledb_information.hypertables
WHERE hypertable_schema || '.' || hypertable_name = ANY(%s)
"""
FORM4_IN_RANGE = """
transaction_date BETWEEN %(start)s AND %(end)s AND filing_date BETWEEN %(start)s AND %(end)s
"""
FORM4_COUNTS_SQL = f"""
SELECT count(*),
       count(*) FILTER (WHERE transaction_date IS NULL OR filing_date IS NULL),
       count(*) FILTER (WHERE transaction_date IS NOT NULL AND filing_date IS NOT NULL
                        AND NOT ({FORM4_IN_RANGE})),
       count(*) FILTER (WHERE {FORM4_IN_RANGE} AND transaction_date > filing_date)
FROM {FORM4_TABLE}
"""
FORM4_INPUT_SQL = f"""
SELECT accession_number, transaction_date, filing_date, transaction_code, is_10b5_1_plan
FROM {FORM4_TABLE}
WHERE {FORM4_IN_RANGE} AND transaction_date <= filing_date
"""
FORM4_FIELDS = (
    "accession_number",
    "transaction_date",
    "filing_date",
    "transaction_code",
    "is_10b5_1_plan",
)


class FilingCoverage:
    """Run the held-data timing audit for one inclusive calendar date window."""

    def __init__(self, eval_start: str, eval_end: str) -> None:
        """Keep the same date bounds for both the live query and the data frame join."""
        self.start = pd.Timestamp(eval_start).date()
        self.end = pd.Timestamp(eval_end).date()
        if self.start > self.end:
            raise ValueError("Evaluation start must be on or before evaluation end")

    def measure(self, submissions_path: Path, insider_path: Path) -> dict[str, Any]:
        """Inspect the live schema, then count exact filing-clock matches in both sources."""
        live, form4, counts = self._read_form4()
        submissions = pd.read_csv(submissions_path, dtype={"adsh": "string"})
        keys = accession_keys(submissions["adsh"])
        insider_file = pq.ParquetFile(insider_path)
        insider_columns = insider_file.schema_arrow.names
        trade_fields = [name for name in ("date", "accession_number") if name in insider_columns]
        insider = (
            insider_file.read(columns=trade_fields)
            .to_pandas()
            .rename(columns={"date": "transaction_date"})
        )
        insider_dates = calendar_dates(insider["transaction_date"])
        form4_result = self._summarize(form4, submissions)
        insider_result = self._summarize(insider, submissions)
        if counts["rows"] != form4_result["eligible_rows"] + sum(
            counts[k]
            for k in ("missing_date_rows", "outside_date_window_rows", "transaction_after_filing")
        ):
            raise ValueError("Live Form 4 exclusion counts did not reconcile to the selected rows")
        purchases = form4.loc[form4["transaction_code"].eq("P"), "is_10b5_1_plan"]
        return {
            "live_schema": live,
            "form4": {
                **counts,
                **form4_result,
                "code_p_rows": len(purchases),
                "code_p_plan_true": int(purchases.eq(True).sum()),
                "code_p_plan_false": int(purchases.eq(False).sum()),
                "code_p_plan_missing": int(purchases.isna().sum()),
            },
            "insider_trades": {
                "file": file_record(insider_path),
                "columns": insider_columns,
                "rows": len(insider),
                "missing_date_rows": int(insider_dates.isna().sum()),
                "outside_date_window_rows": int(
                    (
                        insider_dates.notna()
                        & ~insider_dates.between(pd.Timestamp(self.start), pd.Timestamp(self.end))
                    ).sum()
                ),
                **insider_result,
            },
            "submissions": {
                "file": file_record(submissions_path),
                "columns": submissions.columns.tolist(),
                "rows": len(submissions),
                "forms": submissions["form"].value_counts().to_dict(),
                "distinct_accessions": int(keys.nunique()),
                "invalid_accession_rows": int(keys.isna().sum()),
                "accession_overlap_with_eligible_form4": int(
                    accession_keys(form4["accession_number"])
                    .where(lambda form4_keys: form4_keys.isin(keys))
                    .nunique()
                ),
            },
        }

    def _read_form4(self) -> tuple[dict[str, Any], pd.DataFrame, dict[str, int]]:
        """Count and read Form 4 within one server-enforced read-only snapshot."""
        bounds = {"start": self.start, "end": self.end}
        with closing(connect_readonly()) as conn:
            conn.set_session(isolation_level="REPEATABLE READ", readonly=True, autocommit=False)
            with conn.cursor() as cursor:
                cursor.execute(LIVE_SCHEMA_SQL)
                schema: dict[str, dict[str, str]] = {}
                for relation, column, data_type in cursor:
                    schema.setdefault(relation, {})[column] = data_type
                missing = set(FORM4_FIELDS).difference(schema.get(FORM4_TABLE, {}))
                if missing:
                    raise ValueError(f"Live {FORM4_TABLE} is missing {sorted(missing)}")
                cursor.execute(LIVE_HYPERTABLE_SQL, (list(schema),))
                sizes = dict(cursor.fetchall())
                if FORM4_TABLE in sizes:
                    raise ValueError(f"Use chunk-aware counts for hypertable {FORM4_TABLE}")
                measured = datetime.now(UTC).isoformat()
                cursor.execute(FORM4_COUNTS_SQL, bounds)
                rows, missing_dates, outside_window, after_filing = cursor.fetchone()
                cursor.execute(FORM4_INPUT_SQL, bounds)
                frame = pd.DataFrame.from_records(cursor.fetchall(), columns=FORM4_FIELDS)
        return (
            {"measured_at_utc": measured, "relations": schema, "hypertable_bytes": sizes},
            frame,
            {
                "rows": rows,
                "missing_date_rows": missing_dates,
                "outside_date_window_rows": outside_window,
                "transaction_after_filing": after_filing,
            },
        )

    def _summarize(self, trades: pd.DataFrame, submissions: pd.DataFrame) -> dict[str, Any]:
        """Count matched rows by year and the timing of distinct matched filings."""
        result = public_time_for(trades, submissions, eval_start=self.start, eval_end=self.end)
        years = calendar_dates(result["transaction_date"]).dt.year
        by_year = result["matched"].groupby(years).agg(eligible_rows="size", matched_rows="sum")
        by_year["match_rate"] = by_year["matched_rows"] / by_year["eligible_rows"]
        matched = result.loc[result["matched"]]
        accepted = matched["accepted_at_utc"].dt.tz_convert(EASTERN)
        trade_dates = calendar_dates(matched["transaction_date"])
        delays = (accepted.dt.tz_localize(None).dt.normalize() - trade_dates).dt.days
        filing_clocks = accepted.loc[~accession_keys(matched.get("accession_number")).duplicated()]
        counts = self._session_counts(filing_clocks)
        return {
            "eligible_rows": len(result),
            "eligible_distinct_accessions": int(
                accession_keys(result.get("accession_number")).nunique()
            ),
            "matched_rows": len(matched),
            "unmatched_rows": len(result) - len(matched),
            "matched_filings": len(filing_clocks),
            "match_by_year": by_year.reset_index(names="year").to_dict("records"),
            "calendar_day_lag": None
            if delays.empty
            else {
                "median": float(delays.median()),
                "p90": float(delays.quantile(0.9)),
                "max": int(delays.max()),
            },
            **counts,
        }

    @staticmethod
    def _session_counts(eastern: pd.Series) -> dict[str, int]:
        """Count weekend, after-close and weekday market-closure filings."""
        after_close = weekday_closed = 0
        weekend = eastern.dt.dayofweek.ge(5)
        if len(eastern):
            days = eastern.dt.tz_localize(None).dt.normalize()
            schedule = get_calendar("NYSE").schedule(days.min(), days.max())
            closes = days.map(schedule["market_close"])
            after_close = int(eastern.gt(closes).sum())
            weekday_closed = int((~weekend & closes.isna()).sum())
        return {
            "after_nyse_close_filings": after_close,
            "weekend_filings": int(weekend.sum()),
            "weekday_market_closed_filings": weekday_closed,
        }
