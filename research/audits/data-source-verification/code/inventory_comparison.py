"""Compare the live inventory with the documented historical counts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from inventory_readers import matching_files
from inventory_specs import EXPLORE
from table_profile import iso

if TYPE_CHECKING:
    from inventory import SourceRow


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
        matching_files(EXPLORE / "s-and-p-500-holdings-and-weights-spy-2000-2024/*.csv")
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
        "previous_sp500_vintage_end": "2026-11-04",
        "latest_sp500_vintage": {"load_id": latest_load, "start": iso(start), "end": iso(end)},
        "whole_hypertable_bytes": sizes,
    }
