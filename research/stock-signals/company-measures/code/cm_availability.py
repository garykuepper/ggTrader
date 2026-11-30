"""Describe the available company measures without scoring them."""

import argparse
import json
import subprocess
from datetime import datetime, timezone

import pandas as pd
from psycopg2 import sql

from ggTrader.data.kaggle_import.ddl import MCGILL_COLUMNS
from ggTrader.data.universe_db import connect
from ggTrader.utils.study import study_dir

COLUMNS = [name for name, _ in MCGILL_COLUMNS]
OUT = study_dir(__file__) / "_availability.json"


def load_mcgill_frame(load_id: int, columns: list[str]) -> pd.DataFrame:
    """Read selected columns from the specified complete load."""
    if not columns or not set(columns) <= set(COLUMNS):
        raise ValueError("Unknown or empty McGill column selection")
    query = sql.SQL("SELECT {} FROM kaggle_chars.mcgill_of(%s::bigint)").format(
        sql.SQL(", ").join(map(sql.Identifier, columns))
    )
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(query, (load_id,))
        return pd.DataFrame.from_records(cur.fetchall(), columns=columns)


def measure_coverage(frame: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Return the fraction of nonmissing values in each year."""
    return frame[measures].notna().groupby(pd.to_datetime(frame["date"]).dt.year).mean()


def change_month_profile(frame: pd.DataFrame, measure: str) -> pd.Series:
    """Count changes between consecutive nonmissing observations by month."""
    rows = frame[["permno", "date", measure]].dropna().sort_values(["permno", "date"])
    previous = rows.groupby("permno")[measure].shift()
    changed = rows.loc[previous.notna() & rows[measure].ne(previous)]
    counts = (
        pd.to_datetime(changed["date"]).dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    )
    return counts / counts.sum() if counts.sum() else counts.astype(float)


def timing_check(frame: pd.DataFrame) -> dict:
    """Compare each target with the next consecutive month's observed return."""
    rows = frame.dropna(subset=["permno", "date"]).sort_values(["permno", "date"]).copy()
    rows["month"] = pd.to_datetime(rows["date"]).dt.to_period("M")
    grouped = rows.groupby("permno")
    next_month = grouped["month"].shift(-1)
    next_return = grouped["ret_1_0"].shift(-1)
    valid = (
        (next_month == rows["month"] + 1)
        & next_return.notna()
        & rows["rf"].notna()
        & rows["stock_exret"].notna()
    )
    difference = (
        rows.loc[valid, "stock_exret"] - (next_return[valid] - rows.loc[valid, "rf"])
    ).abs()
    return {
        "rows": len(frame),
        "pairs": int(valid.sum()),
        "target_is_next_month_share": float((difference <= 0.002).mean())
        if len(difference)
        else None,
    }


def link_rate(mcgill_permnos: set[int], crsp_permnos: set[int]) -> float:
    """Return the fraction of McGill stock identifiers present in CRSP."""
    return len(mcgill_permnos & crsp_permnos) / len(mcgill_permnos) if mcgill_permnos else 0.0


def main() -> None:
    """Write availability evidence from the two pinned, read-only loads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    measures = COLUMNS[COLUMNS.index("eps_medest") :]
    accounting = COLUMNS[COLUMNS.index("at_gr1") : COLUMNS.index("beta_60m")]
    frame = load_mcgill_frame(2, ["date", "ret_eom", "permno", "stock_exret", "rf", *measures])
    frame["date"] = pd.to_datetime(frame["date"])
    coverage = measure_coverage(frame, measures)
    first = {
        m: int(coverage.index[coverage[m].ge(0.9)][0]) if coverage[m].ge(0.9).any() else None
        for m in measures
    }
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT permno, max(date) FROM kaggle_crsp.daily_of(%s::bigint) GROUP BY permno", (1,)
        )
        last = dict(cur.fetchall())
    ids = set(frame["permno"].dropna().astype(int))
    result = {
        "provenance": {
            "mcgill_load_id": 2,
            "crsp_load_id": 1,
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "first_year_90_percent": first,
        "coverage_by_year": json.loads(coverage.to_json()),
        "change_month_profile": {m: change_month_profile(frame, m).to_dict() for m in accounting},
        "timing": timing_check(frame),
        "link_rate": link_rate(ids, set(last)),
        "dead_stock_count": sum(last[i].isoformat() < "2023-12-29" for i in ids & set(last)),
        "monthly_stock_count": {
            str(k.date()): int(v) for k, v in frame.groupby("date")["permno"].nunique().items()
        },
    }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
