"""Model a narrow synthetic year-end RIC or REIT dividend timeline."""

from datetime import date


def _date(value: str) -> date:
    """Require an ISO calendar date."""
    try:
        result = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected an ISO calendar date") from exc
    if result.isoformat() != value:
        raise ValueError("Expected an ISO calendar date")
    return result


def timeline(
    *,
    issuer: str,
    declaration: str,
    ex_date: str,
    record: str,
    scheduled: str,
    actual_payment: str | None,
    as_of: str,
    shares: int,
    cents_per_share: int,
    character: str,
    source: str,
) -> dict[str, int | str | None]:
    """Separate synthetic entitlement and cash; assume payment observed the same day."""
    declared, ex, recorded = map(_date, (declaration, ex_date, record))
    scheduled_day, observed = map(_date, (scheduled, as_of))
    paid = _date(actual_payment) if actual_payment is not None else None
    if (
        issuer not in {"RIC", "REIT"}
        or character != "unclassified"
        or not isinstance(source, str)
        or not source.strip()
        or source.strip().casefold() == "unknown"
        or type(shares) is not int
        or shares <= 0
        or type(cents_per_share) is not int
        or cents_per_share <= 0
        or declared.month not in (10, 11, 12)
        or recorded.year != declared.year
        or recorded.month not in (10, 11, 12)
        or not declared <= ex <= recorded < scheduled_day
        or scheduled_day.year != declared.year + 1
        or scheduled_day.month != 1
        or observed < ex
    ):
        raise ValueError("Unsupported synthetic dividend facts")
    if (
        paid is not None
        and paid <= observed
        and (paid <= recorded or paid.year != declared.year + 1 or paid.month != 1)
    ):
        raise ValueError("Actual payment does not establish the January rule")
    confirmed = paid is not None and paid <= observed
    amount = shares * cents_per_share
    return {
        "entitlement_cents": amount,
        "recognized_date": date(declared.year, 12, 31).isoformat() if confirmed else None,
        "recognition_known_date": paid.isoformat() if confirmed else None,
        "cash_cents": amount if confirmed else 0,
        "cash_date": paid.isoformat() if confirmed else None,
    }
