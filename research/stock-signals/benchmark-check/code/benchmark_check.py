"""Compare daily market returns and their compounded monthly returns."""

import math
from typing import Any


def compare(rows: list[tuple[str, float, float, float]]) -> dict[str, Any]:
    """Add the French bill rate to market excess return before compounding."""
    if not rows:
        raise ValueError("No matched days")
    days = [
        {"date": d, "crsp": c, "french": (m + rf) / 100, "difference": c - (m + rf) / 100}
        for d, c, m, rf in rows
    ]
    crsp = math.prod(1 + d["crsp"] for d in days) - 1
    french = math.prod(1 + d["french"] for d in days) - 1
    return {
        "days": days,
        "largest_daily_difference": max(abs(d["difference"]) for d in days),
        "crsp_monthly": crsp,
        "french_monthly": french,
        "monthly_difference": crsp - french,
    }
