"""Synthetic checks for prospective ETF provider fields."""

import math
from datetime import date, datetime, timezone
from typing import Any

from ggTrader.lab.etf_capture import CaptureError


def raw_tiingo_prices(row: dict[str, Any]) -> tuple[float, float]:
    """Select documented raw fields from a synthetic Tiingo record."""
    values = (row.get("open"), row.get("close"))
    if ("adjusted" in row and row["adjusted"] is not False) or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in values
    ):
        raise CaptureError("raw open and close must be positive finite values")
    return values


def require_payable_date(
    distribution: dict[str, Any], payable: dict[str, Any] | None, *, as_of: datetime
) -> date:
    """Require independently timed payable-date evidence."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise CaptureError("payable cutoff must include a timezone")
    if not isinstance(payable, dict):
        raise CaptureError("missing payable evidence")
    available = payable.get("available_at")
    if (
        not isinstance(available, datetime)
        or available.tzinfo is None
        or available.utcoffset() is None
        or available.astimezone(timezone.utc) > as_of.astimezone(timezone.utc)
        or not isinstance(distribution.get("source"), str)
        or not distribution["source"].strip()
        or not isinstance(distribution.get("event_id"), str)
        or not distribution["event_id"].strip()
        or not isinstance(distribution.get("instrument"), str)
        or not distribution["instrument"].strip()
        or payable.get("source") != distribution["source"]
        or payable.get("event_id") != distribution["event_id"]
        or payable.get("instrument") != distribution["instrument"]
    ):
        raise CaptureError("missing or mismatched payable evidence")
    try:
        ex_date = date.fromisoformat(distribution["ex_date"])
        result = date.fromisoformat(payable["payable_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CaptureError("invalid payable date evidence") from exc
    if result < ex_date:
        raise CaptureError("payable date precedes ex-date")
    return result
