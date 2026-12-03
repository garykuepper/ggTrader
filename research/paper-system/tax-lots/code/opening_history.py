"""Import synthetic opening positions and their pre-window activity."""

from typing import TypedDict

import pandas as pd
from tax_lots import WASH_WINDOW, TaxLotBook, TaxParams, _Lot


class OpeningLot(TypedDict):
    """Describe a homogeneous held slice at the history boundary."""

    symbol: str
    qty: float
    basis_per_share: float
    acquired: str
    purchased: str
    replacement_used: bool


class Fill(TypedDict):
    """Describe one chronological pre-window fill."""

    kind: str
    symbol: str
    qty: float
    price: float
    date: str


def _day(value: str) -> pd.Timestamp:
    """Require a valid, timezone-naive calendar date."""
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid calendar date") from exc
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError("Date must be a timezone-naive calendar date")
    return date


def import_opening_history(
    params: TaxParams,
    *,
    cash: float,
    history_start: str,
    window_start: str,
    lots: list[OpeningLot],
    history: list[Fill],
    no_pending_prior_washes: bool,
    complete_history: bool,
) -> TaxLotBook:
    """Seed a synthetic book and replay all fills before the evaluation window.

    The caller attests that the starting lots already include prior adjustments,
    no earlier sale remains wash-eligible, and history contains every relevant
    same-symbol fill. Cash is the balance at history_start; earlier income,
    assessments and carryforwards are not imported.
    """
    start, window = _day(history_start), _day(window_start)
    if window - start < WASH_WINDOW:
        raise ValueError("At least 30 days of pre-window history are required")
    if no_pending_prior_washes is not True or complete_history is not True:
        raise ValueError("Complete history and no prior pending washes must be attested")
    book = TaxLotBook(params, cash=cash)
    book._append(
        "opening_history",
        start,
        {
            "window_start": window,
            "complete_history": True,
            "no_pending_prior_washes": True,
            "cash": book.cash,
        },
    )
    for item in lots:
        acquired, purchased = _day(item["acquired"]), _day(item["purchased"])
        qty, basis, _ = book._fill_inputs(item["qty"], item["basis_per_share"], start)
        symbol, used = item["symbol"], item["replacement_used"]
        if (
            not isinstance(symbol, str)
            or not symbol.strip()
            or type(used) is not bool
            or acquired > purchased
            or purchased >= start
        ):
            raise ValueError("Invalid opening lot")
        lot_id = f"L{book._next_lot:06d}"
        book._next_lot += 1
        book._lots.append(_Lot(lot_id, symbol, qty, basis, acquired, purchased, used))
        book._append(
            "opening_lot",
            start,
            {
                "lot_id": lot_id,
                "symbol": symbol,
                "qty": qty,
                "basis_per_share": basis,
                "acquired": acquired,
                "purchased": purchased,
                "replacement_used": used,
            },
        )
    previous = start
    for fill in history:
        date = _day(fill["date"])
        if not previous <= date < window:
            raise ValueError("History fills must be ordered and within the history window")
        if (
            fill["kind"] not in ("buy", "sell")
            or not isinstance(fill["symbol"], str)
            or not fill["symbol"].strip()
        ):
            raise ValueError("History must contain named buy or sell fills")
        getattr(book, fill["kind"])(fill["symbol"], fill["qty"], fill["price"], date)
        previous = date
    return book
