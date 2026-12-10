"""Read live schema, monthly stock coverage and loaded SEC dates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from table_profile import profile_sql_table

CRSP = "kaggle_crsp.daily"
COVERAGE_INPUTS = {
    "kaggle_chars.mcgill_of(2)": (
        "kaggle_chars.mcgill_of(2)",
        "date",
        "TRUE",
    ),
    "market.spread_monthly": (
        "market.spread_monthly",
        "month_end",
        "load_id = 10 AND EXISTS (SELECT 1 FROM ref.loads "
        "WHERE load_id = 10 AND status = 'complete')",
    ),
    "kaggle_chars.oap_predictors": (
        "kaggle_chars.oap_predictors",
        "month_end",
        "load_id = 12 AND EXISTS (SELECT 1 FROM ref.loads "
        "WHERE load_id = 12 AND status = 'complete')",
    ),
}
COVERAGE_FIELDS = (
    "year",
    "source_rows",
    "source_stock_months",
    "crsp_stock_months",
    "matched_stock_months",
    "coverage_ratio",
)
SEC_LOADS = {
    4: ("sec.fetched_files", "fetched_at"),
    5: ("sec.fetched_files", "fetched_at"),
    6: ("sec.index_entries_complete", "date_filed"),
    7: ("sec.filing_headers", "filed_date"),
    8: ("sec.death_labels", "last_date"),
    9: ("sec.death_labels", "last_date"),
    11: ("sec.index_entries_complete", "date_filed"),
}
DB_COLUMNS = {
    CRSP: ("load_id", "date", "permno", "shrcd", "exchcd", "prc", "shrout"),
    "kaggle_chars.mcgill": ("date", "permno", "size_port"),
    "market.spread_monthly": ("load_id", "month_end", "permno", "md5_key", "spread"),
    "kaggle_chars.oap_predictors": ("load_id", "month_end", "permno"),
    "ref.loads": ("load_id", "status"),
    "ref.load_coverage": ("load_id", "coverage"),
    **{table: ("load_id", column) for table, column in SEC_LOADS.values()},
    "public.form4_transactions": ("transaction_date", "filing_date"),
    "public.house_ptr_transactions": ("transaction_date",),
}


def validate_live_schema(conn: Any, required: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Verify columns on each relation and measure physical bytes for hypertables."""
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT table_schema, table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema || '.' || table_name = ANY(%s)
            ORDER BY table_schema, table_name, ordinal_position
            """,
            (list(required),),
        )
        observed: dict[str, dict[str, str]] = {}
        for schema, table, column, data_type in cursor.fetchall():
            observed.setdefault(f"{schema}.{table}", {})[column] = data_type
        missing = {
            name: sorted(set(columns).difference(observed.get(name, {})))
            for name, columns in required.items()
        }
        missing = {name: absent for name, absent in missing.items() if absent}
        if missing:
            raise ValueError(f"Missing audit columns: {missing}")
        cursor.execute(
            """
            SELECT hypertable_schema, hypertable_name,
                   hypertable_size(format('%%I.%%I', hypertable_schema, hypertable_name)::regclass)
            FROM timescaledb_information.hypertables
            WHERE hypertable_schema || '.' || hypertable_name = ANY(%s)
            """,
            (list(required),),
        )
        sizes = {f"{schema}.{name}": size for schema, name, size in cursor.fetchall()}
    return {
        name: {
            "columns": {column: observed[name][column] for column in columns},
            "hypertable_bytes": sizes.get(name),
        }
        for name, columns in required.items()
    }


def coverage_ratio_by_year(conn: Any, table: str, universe_table: str) -> pd.DataFrame:
    """Compare distinct observed stock-months to CRSP US exchange common stock-months."""
    if table not in COVERAGE_INPUTS or universe_table != CRSP:
        raise ValueError("Unsupported relation for monthly coverage")
    relation, date_column, predicate = COVERAGE_INPUTS[table]
    with conn.cursor() as cursor:
        cursor.execute(
            f"""
            WITH observed AS MATERIALIZED (
                SELECT date_trunc('month', {date_column})::date AS month, permno, count(*) AS rows
                FROM {relation}
                WHERE {predicate} AND {date_column} <= %s
                GROUP BY 1, 2
            ), source_bounds AS (
                SELECT make_date(extract(year FROM min(month))::int, 1, 1) AS first_day,
                       make_date(extract(year FROM max(month))::int + 1, 1, 1) AS end_day
                FROM observed
            ), reference AS (
                SELECT date_trunc('month', d.date)::date AS month, d.permno
                FROM {universe_table} d
                WHERE d.load_id = 1 AND d.shrcd IN (10, 11) AND d.exchcd IN (1, 2, 3)
                  AND d.date >= (SELECT first_day FROM source_bounds)
                  AND d.date < (SELECT end_day FROM source_bounds)
                GROUP BY 1, 2
            )
            SELECT extract(year FROM coalesce(o.month, r.month))::int AS year,
                   coalesce(sum(o.rows), 0)::bigint,
                   count(o.permno), count(r.permno),
                   count(*) FILTER (WHERE o.permno IS NOT NULL AND r.permno IS NOT NULL),
                   count(*) FILTER (WHERE o.permno IS NOT NULL AND r.permno IS NOT NULL)
                       ::double precision / nullif(count(r.permno), 0)
            FROM observed o FULL JOIN reference r ON o.month = r.month AND o.permno = r.permno
            GROUP BY 1 ORDER BY 1
            """,
            (datetime.now(UTC).date(),),
        )
        return pd.DataFrame.from_records(cursor.fetchall(), columns=COVERAGE_FIELDS)


def monthly_details(conn: Any) -> dict[str, Any]:
    """Read import labels, month limits, spread key matches and a McGill size check."""
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT c.load_id, c.coverage FROM ref.load_coverage c "
            "JOIN ref.loads l USING (load_id) WHERE l.status = 'complete' "
            "AND c.load_id = ANY(%s) ORDER BY c.load_id",
            ([1, 2, 10, 12],),
        )
        labels = dict(cursor.fetchall())
        if set(labels) != {1, 2, 10, 12}:
            raise ValueError("A required coverage load is incomplete or has no label")
        cursor.execute(
            "SELECT count(*), count(DISTINCT permno), min(date), max(date) "
            "FROM kaggle_chars.mcgill_of(2)"
        )
        rows, stocks, first, last = cursor.fetchone()
        cursor.execute(
            "SELECT size_port, count(*) FROM kaggle_chars.mcgill_of(2) "
            "GROUP BY size_port ORDER BY size_port NULLS LAST"
        )
        size_ports = [{"label": label, "rows": count} for label, count in cursor.fetchall()]
        cursor.execute(
            """
            WITH marks AS (
                SELECT max(date) AS day FROM kaggle_crsp.daily
                WHERE load_id = 1 AND (
                    date BETWEEN '2000-01-01' AND '2000-01-31'
                    OR date BETWEEN '2011-12-01' AND '2011-12-31'
                    OR date BETWEEN '2023-12-01' AND '2023-12-31'
                )
                GROUP BY date_trunc('month', date)
            ), capital AS (
                SELECT c.date, c.permno,
                       ntile(4) OVER (
                           PARTITION BY c.date ORDER BY abs(c.prc) * c.shrout DESC, c.permno
                       ) AS quarter
                FROM kaggle_crsp.daily c JOIN marks ON day = c.date
                WHERE c.load_id = 1 AND c.shrcd IN (10, 11) AND c.exchcd IN (1, 2, 3)
                  AND abs(c.prc) > 0 AND c.shrout > 0
            ), mcgill AS (
                SELECT DISTINCT date_trunc('month', date) AS month, permno
                FROM kaggle_chars.mcgill_of(2)
            )
            SELECT c.date, c.quarter, count(*), count(m.permno)
            FROM capital c LEFT JOIN mcgill m
                ON m.month = date_trunc('month', c.date) AND m.permno = c.permno
            GROUP BY 1, 2 ORDER BY 1, 2
            """
        )
        size_check = [
            {"day": day, "quartile_largest_first": quartile, "crsp": crsp, "mcgill": matched}
            for day, quartile, crsp, matched in cursor.fetchall()
        ]
        cursor.execute(
            "SELECT count(*), count(permno), count(DISTINCT md5_key), count(DISTINCT permno), "
            "min(month_end), max(month_end), count(spread) "
            "FROM market.spread_monthly WHERE load_id = 10"
        )
        spread_rows, linked, keys, linked_ids, spread_first, spread_last, populated = (
            cursor.fetchone()
        )
        cursor.execute(
            "SELECT count(*), count(DISTINCT permno), min(month_end), max(month_end), "
            "count(*) FILTER (WHERE month_end > %s) "
            "FROM kaggle_chars.oap_predictors WHERE load_id = 12",
            (datetime.now(UTC).date(),),
        )
        oap_rows, oap_stocks, oap_first, oap_last, future = cursor.fetchone()
    return {
        "load_labels": {str(load): label for load, label in labels.items()},
        "mcgill": {
            "rows": rows,
            "stocks": stocks,
            "first": first,
            "last": last,
            "size_port_rows": size_ports,
            "size_check": size_check,
        },
        "spread": {
            "rows": spread_rows,
            "linked_rows": linked,
            "distinct_keys": keys,
            "linked_stocks": linked_ids,
            "first": spread_first,
            "last": spread_last,
            "non_null_spread": populated,
        },
        "osap": {
            "rows": oap_rows,
            "stocks": oap_stocks,
            "first": oap_first,
            "last": oap_last,
            "labels_after_audit_day": future,
        },
    }


def sec_profiles(conn: Any) -> dict[str, Any]:
    """Profile completed SEC imports and separately filter trade and filing dates."""
    result = {
        f"sec-load-{load_id}": profile_sql_table(
            conn,
            relation,
            date_column=column,
            where=(
                f"load_id = {load_id} AND EXISTS (SELECT 1 FROM ref.loads "
                f"WHERE load_id = {load_id} AND status = 'complete')"
            ),
        )
        for load_id, (relation, column) in SEC_LOADS.items()
    }
    result["form4-transactions"] = profile_sql_table(
        conn, "public.form4_transactions", date_column="transaction_date"
    )
    result["form4-filing-dates"] = profile_sql_table(
        conn, "public.form4_transactions", date_column="filing_date"
    )
    result["house-ptr-transactions"] = profile_sql_table(
        conn, "public.house_ptr_transactions", date_column="transaction_date"
    )
    return result
