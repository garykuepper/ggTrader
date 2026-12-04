"""Apply a narrow synthetic RIC settlement to the journal-owned ledger."""

import math
from decimal import Decimal
from typing import Any

import pandas as pd
from opening_history import OpeningBook
from ric_dividend_timeline import timeline
from year_close_funding import _check_balances

RECEIPT_ABS_TOLERANCE = 1e-9  # Dollars; no relative tolerance.


def validate_event(event: dict[str, Any]) -> None:
    """Require explicit, timely synthetic facts for a single nonqualified RIC."""
    from comparison_journal import _date

    if event["character"] != "nonqualified" or event["issuer"] != "RIC":
        raise ValueError("Unsupported RIC character or issuer")
    if _date(event["known_date"]) > _date(event["ex_date"]):
        raise ValueError("RIC facts unavailable at ex-date")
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


def register(book: OpeningBook, event: dict[str, Any]) -> dict[str, Any]:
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
    ledger._append("ric_entitlement", ex, item)
    return item


def settle(
    book: OpeningBook, event: dict[str, Any], entitlement: dict[str, Any], values: dict[str, Any]
) -> dict[str, Any]:
    """Book receipt, revise the prior assessment and fully pay it with real fills."""
    from comparison_journal import _date

    ledger = book._book
    actual = _date(values["actual_date"])
    observed = _date(values["observed_date"])
    payment = _date(values["payment_date"])
    as_of = _date(values["as_of"])
    year = _date(event["ex_date"]).year
    source = values["source"]
    if (
        actual < _date(event["earliest_cash_date"])
        or actual.month != 1
        or actual.year != year + 1
        or observed < actual
        or payment <= observed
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
        or not isinstance(values["sales"], list)
    ):
        raise ValueError("Unsupported receipt chronology or evidence")
    if (
        set(ledger._assessments) != {year}
        or ledger.unpaid_tax != 0
        or ledger._paid > sum(ledger._assessments.values())
        or any(sale.realization.gain < 0 for sale in ledger._sales)
        or any(
            e.kind in {"wash_adjustment", "tax_adjustment", "carry_adjustment"} for e in book.events
        )
        or ledger.cf_st != 0
        or ledger.cf_lt != 0
        or book._receivables()
    ):
        raise ValueError("Unsupported assessment, loss, wash or amendment history")
    amount = entitlement["shares"] * event["cents_per_share"] / 100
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
        "ric_receipt",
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
    recognition = pd.Timestamp(year=year, month=12, day=31)
    ledger._income.append((recognition, "unqualified_dividend", amount))
    ledger._append(
        "ric_income",
        pd.Timestamp(observed),
        {
            "id": event["id"],
            "amount": amount,
            "recognition_date": recognition,
            "character": "nonqualified",
            "source": source,
        },
    )
    previous = ledger._assessments[year]
    ledger._refresh_assessments(pd.Timestamp(observed))
    due = ledger._assessments[year] - previous
    if due < 0 or ledger.unpaid_tax < 0 or not math.isfinite(due):
        raise ValueError("Refund is unsupported")
    last = observed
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
    return entitlement | {
        "actual_date": values["actual_date"],
        "observed_date": values["observed_date"],
        "receipt_source": source,
        "amount": amount,
    }
