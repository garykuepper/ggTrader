"""Synthetic checks for prospective ETF provider fields."""

import math
from dataclasses import dataclass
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


@dataclass(frozen=True)
class MassiveDistribution:
    """Original cash per share and its two distinct event dates."""

    ex_date: date
    payable_date: date
    per_share: float


@dataclass(frozen=True)
class MassiveSplit:
    """Effective exchange session and new-to-old split factor."""

    session_date: date
    ratio: float


def _positive_number(value: Any, field: str) -> float:
    """Return an original numeric field only if finite and strictly positive."""
    try:
        if type(value) in (float, int) and math.isfinite(value) and value > 0:
            return float(value)
    except OverflowError as exc:
        raise CaptureError(f"{field} must be a positive finite number") from exc
    raise CaptureError(f"{field} must be a positive finite number")


def _provider_date(value: Any, field: str) -> date:
    """Parse an explicit canonical date without inferring it from a timestamp."""
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"invalid or missing {field}") from exc
    if parsed.isoformat() != value:
        raise CaptureError(f"invalid {field}")
    return parsed


def raw_massive_prices(row: dict[str, Any], *, session_date: date) -> tuple[float, float]:
    """Use only Massive raw aggregates explicitly mapped to the requested session."""
    if row.get("adjusted") is not False or row.get("price_basis", "raw") != "raw":
        raise CaptureError("Massive prices require adjusted=false and a raw price basis")
    if _provider_date(row.get("session_date"), "price session date") != session_date:
        raise CaptureError("Massive price session does not match the requested session")
    return _positive_number(row.get("o"), "raw open price"), _positive_number(
        row.get("c"), "raw close price"
    )


def normalize_massive_distribution(row: dict[str, Any]) -> MassiveDistribution:
    """Select the unadjusted dividend amount and validate both provider dates."""
    ex_date = _provider_date(row.get("ex_dividend_date"), "ex-dividend date")
    payable = _provider_date(row.get("pay_date"), "payable date")
    if payable < ex_date:
        raise CaptureError("payable date precedes ex-date")
    return MassiveDistribution(
        ex_date, payable, _positive_number(row.get("cash_amount"), "cash amount")
    )


def normalize_massive_split(row: dict[str, Any]) -> MassiveSplit:
    """Compute the split factor as new shares per old share."""
    day = _provider_date(row.get("execution_date"), "split execution date")
    old = _positive_number(row.get("split_from"), "split_from")
    new = _positive_number(row.get("split_to"), "split_to")
    return MassiveSplit(day, _positive_number(new / old, "split ratio"))
