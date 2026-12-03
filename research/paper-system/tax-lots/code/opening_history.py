"""Import synthetic opening positions and their pre-window activity."""

from functools import wraps
from inspect import signature
from typing import Any, Callable, TypedDict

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
    purchase_id: str
    purchase_order: int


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


def _symbol(value: object) -> None:
    """Reject symbols that could silently represent a different security."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.upper()
        or any(char.isspace() for char in value)
    ):
        raise ValueError("Symbol must be nonempty, uppercase and free of surrounding whitespace")


def _guard(method: Callable[..., Any]) -> Callable[..., Any]:
    """Check caller actions before the pinned book can mutate state."""
    sig = signature(method)

    @wraps(method)
    def checked(self: "OpeningBook", *args: Any, **kwargs: Any) -> Any:
        values = sig.bind(self, *args, **kwargs).arguments
        date = _day(values.get("date", values.get("asof")))
        if date < self._boundary:
            raise ValueError("Action predates the window or preceding action")
        for key in ("symbol", "old", "new"):
            if key in values:
                _symbol(values[key])
        result = method(self, *args, **kwargs)
        self._boundary = max(self._boundary, date)
        return result

    return checked


class OpeningBook(TaxLotBook):
    """Enforce chronological, canonical-symbol actions after importing history."""

    def __init__(self, params: TaxParams, cash: float, start: pd.Timestamp) -> None:
        """Start the action boundary at the beginning of replay."""
        super().__init__(params, cash)
        self._boundary = start

    def _append(self, kind: str, date: pd.Timestamp, payload: Any) -> int:
        """Advance even if a multi-action operation fails after a partial mutation."""
        seq = super()._append(kind, date, payload)
        self._boundary = max(self._boundary, date)
        return seq

    buy = _guard(TaxLotBook.buy)
    sell = _guard(TaxLotBook.sell)
    split = _guard(TaxLotBook.split)
    rename = _guard(TaxLotBook.rename)
    dividend = _guard(TaxLotBook.dividend)
    interest = _guard(TaxLotBook.interest)
    year_end = _guard(TaxLotBook.year_end)
    pay_tax = _guard(TaxLotBook.pay_tax)
    liquidation_value = _guard(TaxLotBook.liquidation_value)
    terminal_liquidate = _guard(TaxLotBook.terminal_liquidate)
    loss_status = _guard(TaxLotBook.loss_status)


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
    assessments and carryforwards are not imported. Slices of one purchase must
    share purchase_id and purchase_order; order is unique within a purchase date
    and follows the original purchase sequence. Ambiguous slice ties are refused.
    """
    start, window = _day(history_start), _day(window_start)
    if window - start < WASH_WINDOW:
        raise ValueError("At least 30 days of pre-window history are required")
    if no_pending_prior_washes is not True or complete_history is not True:
        raise ValueError("Complete history and no prior pending washes must be attested")
    book = OpeningBook(params, cash=cash, start=start)
    book._append(
        "opening_history",
        start,
        {
            "window_start": window,
            "complete_history": True,
            "no_pending_prior_washes": True,
            "cash": book.cash,
            "st_rate": params.st_rate,
            "lt_rate": params.lt_rate,
        },
    )
    purchases: dict[str, tuple[pd.Timestamp, int, str]] = {}
    order_keys: dict[tuple[pd.Timestamp, int], str] = {}
    slice_keys: set[tuple[str, pd.Timestamp, float]] = set()
    for item in lots:
        purchase_id, order = item.get("purchase_id"), item.get("purchase_order")
        purchased = _day(item["purchased"])
        _symbol(item["symbol"])
        if (
            not isinstance(purchase_id, str)
            or not purchase_id.strip()
            or type(order) is not int
            or order < 0
        ):
            raise ValueError("Each purchase requires an ID and nonnegative original order")
        slice_key = (purchase_id, _day(item["acquired"]), float(item["basis_per_share"]))
        if slice_key in slice_keys:
            raise ValueError("Ambiguous same-purchase slice ordering")
        slice_keys.add(slice_key)
        details = (purchased, order, item["symbol"])
        if purchase_id in purchases and purchases[purchase_id] != details:
            raise ValueError("Purchase slices have inconsistent identity")
        if (purchased, order) in order_keys and order_keys[purchased, order] != purchase_id:
            raise ValueError("Same-day purchase order must be unique")
        purchases[purchase_id] = details
        order_keys[purchased, order] = purchase_id
    ids = {
        purchase_id: f"L{index:06d}"
        for index, (purchase_id, _) in enumerate(
            sorted(purchases.items(), key=lambda item: (item[1][0], item[1][1])), start=1
        )
    }
    book._next_lot = len(ids) + 1
    for item in sorted(lots, key=lambda item: ids[item["purchase_id"]]):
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
        lot_id = ids[item["purchase_id"]]
        book._lots.append(_Lot(lot_id, symbol, qty, basis, acquired, purchased, used))
        book._append(
            "opening_lot",
            start,
            {
                "lot_id": lot_id,
                "purchase_id": item["purchase_id"],
                "purchase_order": item["purchase_order"],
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
        _symbol(fill["symbol"])
        getattr(book, fill["kind"])(fill["symbol"], fill["qty"], fill["price"], date)
        previous = date
    book._boundary = window
    return book
