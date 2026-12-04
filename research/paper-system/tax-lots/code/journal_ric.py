"""Apply a narrow synthetic RIC settlement to the journal-owned ledger."""

import math
from datetime import timedelta
from decimal import Decimal
from typing import Any

import pandas as pd
from opening_history import OpeningBook, _fully_matched_fractional_loss
from ric_dividend_timeline import timeline
from tax_lots import _Sale
from year_close_funding import _check_balances

ORDINARY_SOURCE = "synthetic-ordinary-january-v1"
RECEIPT_ABS_TOLERANCE = 1e-9  # Dollars; no relative tolerance.
SHARE_ABS_TOLERANCE = 1e-12
SHARE_REL_TOLERANCE = 1e-12


def validate_event(
    event: dict[str, Any], *, same_day: bool = False, ordinary: bool = False
) -> None:
    """Require timely facts for a supported synthetic distribution."""
    from comparison_journal import _date

    if ordinary:
        declaration, known, ex, record, scheduled, earliest = (
            _date(event[k])
            for k in (
                "declaration",
                "known_date",
                "ex_date",
                "record",
                "scheduled",
                "earliest_cash_date",
            )
        )
        if (
            event["issuer"] != "synthetic_non_ric_non_reit"
            or event["character"] != "ordinary_on_receipt"
            or event["source"] != ORDINARY_SOURCE
            or event["earliest_source"] != ORDINARY_SOURCE
            or not declaration <= known <= ex <= record < scheduled
            or scheduled != earliest
            or (scheduled.year, scheduled.month) != (ex.year + 1, 1)
            or type(event["cents_per_share"]) is not int
            or event["cents_per_share"] <= 0
        ):
            raise ValueError("Unsupported synthetic ordinary January distribution")
        return
    qualified_mode = "security_type" in event
    if (
        event["issuer"] != "RIC"
        or event["character"] != ("unclassified" if qualified_mode else "nonqualified")
        or (qualified_mode and event["security_type"] != "common")
    ):
        raise ValueError("Unsupported RIC character or issuer")
    if _date(event["known_date"]) > _date(event["ex_date"]):
        raise ValueError("RIC facts unavailable at ex-date")
    if same_day and event["earliest_source"].strip().casefold() == "unknown":
        raise ValueError("Missing earliest cash evidence")
    if (qualified_mode or same_day) and _date(event["known_date"]) < _date(event["declaration"]):
        raise ValueError("RIC facts predate declaration")
    if _date(event["earliest_cash_date"]) > _date(event["scheduled"]):
        raise ValueError("Earliest cash date follows scheduled payment")
    timeline(
        issuer=event["issuer"],
        declaration=event["declaration"],
        ex_date=event["ex_date"],
        record=event["record"],
        scheduled=event["scheduled"],
        actual_payment=None,
        payment_observed=None,
        as_of=event["ex_date"],
        shares=1,
        cents_per_share=event["cents_per_share"],
        character="unclassified",
        source=event["source"],
    )


def register(book: OpeningBook, event: dict[str, Any], *, ordinary: bool = False) -> dict[str, Any]:
    """Record held ex-date lot slices before any ex-date actions."""
    ex = pd.Timestamp(event["ex_date"])
    ledger = book._book
    book._require_prior_assessments(ex)
    if ex < ledger._boundary or any(item.date >= ex for item in book.events):
        raise ValueError("Invalid registration chronology")
    if book._receivables() or getattr(ledger, "_sealed", False):
        raise ValueError("Unsupported pending receivable or sealed book")
    lots = [
        {"lot_id": lot.lot_id, "qty": lot.qty}
        for lot in ledger._lots
        if lot.symbol == event["symbol"]
    ]
    if "security_type" in event:
        owned = [lot for lot in ledger._lots if lot.symbol == event["symbol"]]
        if len({lot.lot_id for lot in owned}) != len(owned) or any(
            lot.acquired != lot.purchased or lot.replacement_used or lot.purchased >= ex
            for lot in owned
        ):
            raise ValueError("Unsupported lot history for qualification")
        lots = [
            {"lot_id": lot.lot_id, "qty": lot.qty, "acquired": lot.purchased.date().isoformat()}
            for lot in owned
        ]
    if not lots or any(not math.isfinite(item["qty"]) or item["qty"] <= 0 for item in lots):
        raise ValueError("RIC requires owned lots")
    shares = sum(item["qty"] for item in lots)
    if not math.isfinite(shares) or shares <= 0:
        raise ValueError("Invalid RIC entitlement")
    item = {
        "id": event["id"],
        "revision": event["revision"],
        "symbol": event["symbol"],
        "shares": shares,
        "lots": lots,
        "cents_per_share": event["cents_per_share"],
        "source": event["source"],
        "known_date": event["known_date"],
    }
    ledger._append("ordinary_entitlement" if ordinary else "ric_entitlement", ex, item)
    return item


def unsupported_loss(sale: _Sale, *, allow_wash: bool, normalize_fractional: bool) -> bool:
    """Allow a loss only when the replayed replacement fully absorbs it."""
    if sale.realization.gain >= 0:
        return False
    if not allow_wash:
        return True
    if normalize_fractional:
        return not _fully_matched_fractional_loss(sale)
    return sale.remaining != 0 or sale.realization.gain + sale.disallowed != 0


def settle(
    book: OpeningBook,
    event: dict[str, Any],
    entitlement: dict[str, Any],
    values: dict[str, Any],
    *,
    same_day: bool = False,
    allow_wash: bool = False,
    ordinary: bool = False,
) -> dict[str, Any]:
    """Book receipt using the manifest's supported synthetic recognition rule."""
    from comparison_journal import _date

    ledger = book._book
    actual = _date(values["actual_date"])
    observed = _date(values["observed_date"])
    payment = _date(values["payment_date"])
    as_of = _date(values["as_of"])
    year = _date(event["ex_date"]).year
    source = values["source"]
    if same_day and (
        actual != _date(event["scheduled"])
        or not actual == observed == payment == as_of
        or values["sales"] != []
    ):
        raise ValueError("Same-day receipt requires observed cash and payment before other actions")
    if (
        actual < _date(event["earliest_cash_date"])
        or actual.month != 1
        or actual.year != year + 1
        or observed < actual
        or (not same_day and payment <= observed)
        or payment.year != year + 1
        or as_of < payment
        or any(
            not isinstance(values[k], str)
            or not values[k].strip()
            or values[k].strip().casefold() == "unknown"
            for k in ("receipt_id", "receipt_revision")
        )
        or pd.Timestamp(actual) < ledger._boundary
        or not isinstance(source, str)
        or not source.strip()
        or source.strip().casefold() == "unknown"
        or (ordinary and source != ORDINARY_SOURCE)
        or not isinstance(values["sales"], list)
    ):
        raise ValueError("Unsupported receipt chronology or evidence")
    if (
        set(ledger._assessments) != {year}
        or ledger.unpaid_tax != 0
        or ledger._paid > sum(ledger._assessments.values())
        or any(
            unsupported_loss(
                sale,
                allow_wash=allow_wash,
                normalize_fractional=ledger._normalize_fractional_washes,
            )
            for sale in ledger._sales
        )
        or any(
            e.kind in {"tax_adjustment", "carry_adjustment"}
            or (e.kind == "wash_adjustment" and not allow_wash)
            for e in book.events
        )
        or ledger.cf_st != 0
        or ledger.cf_lt != 0
        or book._receivables()
    ):
        raise ValueError("Unsupported assessment, loss, wash or amendment history")
    amount = entitlement["shares"] * event["cents_per_share"] / 100
    if "security_type" in event:
        lot_shares = math.fsum(lot["qty"] for lot in entitlement["lots"])
        if (
            lot_shares <= 0
            or not math.isfinite(lot_shares)
            or not math.isclose(
                lot_shares,
                entitlement["shares"],
                rel_tol=SHARE_REL_TOLERANCE,
                abs_tol=SHARE_ABS_TOLERANCE,
            )
        ):
            raise ValueError("Entitlement shares do not match lot quantities")
    if (
        type(values["observed_amount"]) not in (int, float)
        or not math.isfinite(values["observed_amount"])
        or not math.isfinite(amount)
        or abs(Decimal(values["observed_amount"]) - Decimal(amount))
        > Decimal(str(RECEIPT_ABS_TOLERANCE))
        or not math.isfinite(ledger.cash + amount)
    ):
        raise ValueError("Invalid receipt amount")
    ledger.cash += amount
    ledger._append(
        "ordinary_receipt" if ordinary else "ric_receipt",
        pd.Timestamp(actual),
        {
            "id": event["id"],
            "revision": event["revision"],
            "amount": amount,
            "source": source,
            "observed_date": values["observed_date"],
            "receipt_id": values["receipt_id"],
            "receipt_revision": values["receipt_revision"],
            "as_of": values["as_of"],
        },
    )
    receipt_record = entitlement | {
        "actual_date": values["actual_date"],
        "observed_date": values["observed_date"],
        "receipt_source": source,
        "amount": amount,
    }
    if ordinary:
        recognition = pd.Timestamp(actual)
        ledger._income.append((recognition, "unqualified_dividend", amount))
        ledger._append(
            "ordinary_income",
            recognition,
            {
                "id": event["id"],
                "amount": amount,
                "recognition_date": recognition,
                "character": event["character"],
                "source": source,
            },
        )
        _check_balances(book)
        return receipt_record
    recognition = pd.Timestamp(year=year, month=12, day=31)
    qualified_amount = 0.0
    details = {}
    revision_date = observed
    if "security_type" in event:
        fraction = values["eligible_fraction"]
        ex = _date(event["ex_date"])
        start, end = ex - timedelta(days=60), ex + timedelta(days=60)
        if (
            type(fraction) not in (int, float)
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
            or values["no_diminished_risk"] is not True
            or values["complete_holding_history"] is not True
            or values["distribution_character"] != "ordinary"
            or _date(values["character_available"]) < _date(event["declaration"])
            or any(
                not isinstance(values[key], str)
                or not values[key].strip()
                or values[key].strip().casefold() == "unknown"
                for key in ("character_source", "character_revision")
            )
        ):
            raise ValueError("Unavailable or invalid issuer classification")
        revision_date = max(observed, _date(values["character_available"]), end)
        if payment <= revision_date or as_of < revision_date:
            raise ValueError("Qualification evidence is unavailable before payment")
        qualified_shares = 0.0
        for lot in entitlement["lots"]:
            acquired = _date(lot["acquired"])
            remaining = lot["qty"]
            sales = [
                sale
                for sale in ledger._sales
                if sale.realization.lot_id == lot["lot_id"] and sale.realization.date.date() >= ex
            ]
            for sale in sales:
                disposed = sale.realization.date.date()
                qty = sale.realization.qty
                remaining -= qty
                if (min(disposed, end) - max(acquired, start - timedelta(days=1))).days > 60:
                    qualified_shares += qty
            if remaining < 0 and not math.isclose(
                remaining,
                0,
                rel_tol=0,
                abs_tol=max(SHARE_ABS_TOLERANCE, lot["qty"] * SHARE_REL_TOLERANCE),
            ):
                raise ValueError("Disposition exceeds original entitlement")
            remaining = max(remaining, 0.0)
            if (end - max(acquired, start - timedelta(days=1))).days > 60:
                qualified_shares += remaining
        if qualified_shares > lot_shares and not math.isclose(
            qualified_shares,
            lot_shares,
            rel_tol=SHARE_REL_TOLERANCE,
            abs_tol=SHARE_ABS_TOLERANCE,
        ):
            raise ValueError("Qualified shares exceed entitlement")
        qualified_shares = min(qualified_shares, lot_shares)
        qualified_amount = amount * (qualified_shares / lot_shares) * fraction
        details = {
            "qualified_shares": qualified_shares,
            "qualified_income": qualified_amount,
            "ordinary_income": amount - qualified_amount,
            "eligible_fraction": fraction,
            "character_source": values["character_source"],
            "character_revision": values["character_revision"],
            "character_available": values["character_available"],
            "no_diminished_risk": True,
            "complete_holding_history": True,
            "distribution_character": "ordinary",
        }
    ledger._income.append((recognition, "unqualified_dividend", amount - qualified_amount))
    if "security_type" in event:
        ledger._income.append((recognition, "qualified_dividend", qualified_amount))
    ledger._append(
        "ric_income",
        pd.Timestamp(revision_date),
        {
            "id": event["id"],
            "amount": amount,
            "recognition_date": recognition,
            "character": "mixed" if "security_type" in event else "nonqualified",
            "source": source,
        }
        | details,
    )
    previous = ledger._assessments[year]
    ledger._refresh_assessments(pd.Timestamp(revision_date))
    due = ledger._assessments[year] - previous
    if due < 0 or ledger.unpaid_tax < 0 or not math.isfinite(due):
        raise ValueError("Refund is unsupported")
    last = revision_date
    for sale in values["sales"]:
        if not isinstance(sale, dict) or set(sale) != {
            "symbol",
            "lot_id",
            "qty",
            "price",
            "cost_rate",
            "date",
        }:
            raise ValueError("Invalid funding sale")
        day = _date(sale["date"])
        numbers = (sale["qty"], sale["price"], sale["cost_rate"])
        if (
            day <= last
            or day >= payment
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in numbers)
            or sale["qty"] <= 0
            or sale["price"] <= 0
            or not 0 <= sale["cost_rate"] < 1
        ):
            raise ValueError("Invalid funding sale chronology or amount")
        ledger._append("funding_sale", pd.Timestamp(day), dict(sale))
        realized = book.sell(
            sale["symbol"], sale["qty"], sale["price"] * (1 - sale["cost_rate"]), pd.Timestamp(day)
        )
        if len(realized) != 1 or realized[0].lot_id != sale["lot_id"] or realized[0].gain < 0:
            raise ValueError("Funding sale must use the stated owned lot without loss")
        last = day
    book.pay_tax(due, pd.Timestamp(payment))
    _check_balances(book)
    return receipt_record | details
