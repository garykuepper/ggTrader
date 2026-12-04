"""Import synthetic opening positions and their pre-window activity."""

import math
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import replace
from inspect import signature
from typing import TYPE_CHECKING, Any, Callable, TypedDict

import pandas as pd
from tax_lots import WASH_WINDOW, LedgerEvent, TaxLotBook, TaxParams, _Lot, _Sale, _TaxResult

from ggTrader.data.core.index_constituents import normalize_yf_ticker

if TYPE_CHECKING:
    from year_close_funding import FundingDividend, FundingSale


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
        or value != normalize_yf_ticker(value)
        or "/" in value
        or any(char.isspace() for char in value)
    ):
        raise ValueError("Symbol must be in canonical Yahoo ticker form without whitespace")


def _guard(method: Callable[..., Any]) -> Callable[..., Any]:
    """Check caller actions before the pinned book can mutate state."""
    sig = signature(method)

    def checked(self: "OpeningBook", *args: Any, **kwargs: Any) -> Any:
        book = self._book
        if getattr(book, "_sealed", False) and method.__name__ != "loss_status":
            raise ValueError("Terminal book is sealed")
        values = sig.bind(book, *args, **kwargs).arguments
        date = _day(values.get("date", values.get("asof")))
        if method.__name__ == "dividend" and date.month == 1:
            raise ValueError("Unsupported January dividend tax treatment")
        outstanding = self._receivables()
        if method.__name__ in {"terminal_liquidate", "liquidation_value"} and outstanding:
            raise ValueError("Outstanding dividend receivable prevents liquidation")
        if method.__name__ == "year_end" and any(
            _day(item["payable"]).year == values["year"] for item in outstanding.values()
        ):
            raise ValueError("Due dividend receivable must be paid before assessment")
        if method.__name__ == "rename" and outstanding:
            raise ValueError("Rename with outstanding dividend receivable is unsupported")
        if method.__name__ == "split" and any(
            event.kind == "dividend_entitlement"
            and event.date == date
            and event.payload["symbol"] == values["symbol"]
            for event in book.events
        ):
            raise ValueError("Same-day split and dividend is unsupported")
        if method.__name__ != "loss_status" and any(
            date > _day(item["payable"]) for item in outstanding.values()
        ):
            raise ValueError("Dividend payment is overdue")
        if method.__name__ == "dividend" and any(
            event.kind == "dividend_entitlement" for event in book.events
        ):
            raise ValueError("Legacy dividend conflicts with recorded entitlement")
        if method.__name__ != "loss_status" and date < book._boundary:
            raise ValueError("Action predates the window or preceding action")
        for key in ("symbol", "old", "new"):
            if key in values:
                _symbol(values[key])
        if "realization" in values:
            _symbol(values["realization"].symbol)
        if "prices" in values:
            for symbol in values["prices"]:
                _symbol(symbol)
        if method.__name__ == "loss_status":
            if date < values["realization"].date:
                raise ValueError("Query date cannot precede the sale")
            return method(book, *args, **kwargs)
        self._require_prior_assessments(date)
        if method.__name__ == "year_end":
            year = values["year"]
            if type(year) is not int or date != pd.Timestamp(year=year, month=12, day=31):
                raise ValueError("assessment must be dated December 31 of its year")
            if year in book._assessments:
                self._require_prior_assessments(date, include_current=True)
        elif method.__name__ not in {"liquidation_value"} and any(
            event.kind == "tax_assessment" and event.payload["year"] == date.year
            for event in book.events
        ):
            raise ValueError("Economic action cannot follow the year's assessment")
        if method.__name__ in {"year_end", "terminal_liquidate", "liquidation_value"}:
            opening = book.events[0]
            if opening.payload["zero_prior_tax_history"] is not True:
                raise ValueError("Assessment requires attested zero prior tax history")
        if method.__name__ == "dividend":
            amount = float(values["per_share"]) * sum(
                lot.qty for lot in book._lots if lot.symbol == values["symbol"]
            )
            if not math.isfinite(amount) or not math.isfinite(book.cash + amount):
                raise ValueError("Dividend would produce a nonfinite balance")
        # Ledger methods can fail after a partial update; stage every action.
        memo = {id(sale.realization): sale.realization for sale in book._sales}
        candidate = deepcopy(book, memo)
        if method.__name__ == "terminal_liquidate":
            from atomic_liquidation import terminal_liquidate
            from year_close_funding import _check_balances

            assessments = {
                event.payload["year"]: event
                for event in book.events
                if event.kind == "tax_assessment"
            }
            for year in range(book.events[0].date.year, date.year):
                assessment = assessments.get(year)
                end = pd.Timestamp(year=year, month=12, day=31)
                if assessment is None or assessment.date != end:
                    raise ValueError(f"Missing or incorrectly dated assessment for {year}")
                if any(
                    event.date == end
                    and event.seq > assessment.seq
                    and event.kind
                    in {
                        "buy",
                        "sell",
                        "split",
                        "rename",
                        "qualified_dividend",
                        "unqualified_dividend",
                        "interest",
                        "tax_payment",
                    }
                    for event in book.events
                ):
                    raise ValueError(f"Assessment precedes a year-end action for {year}")
            if date.year in assessments:
                raise ValueError("Terminal year already has an assessment")
            _check_balances(OpeningBook(candidate))
            result = terminal_liquidate(candidate, values["prices"], date)
            _check_balances(OpeningBook(candidate))
            candidate._sealed = True
        else:
            result = method(candidate, *args, **kwargs)
        from year_close_funding import _check_balances

        _check_balances(OpeningBook(candidate))
        candidate._boundary = max(candidate._boundary, date)
        book.__dict__.update(candidate.__dict__)
        return result

    return checked


def _fully_matched_fractional_loss(sale: _Sale) -> bool:
    """Recognize a matched loss using bounds tied to float representation."""
    gain = sale.realization.gain
    disallowed = sale.disallowed
    qty = sale.realization.qty * sale.split_factor
    return (
        gain < 0 < disallowed
        and math.isfinite(gain)
        and math.isfinite(disallowed)
        and abs(sale.remaining) <= 4 * math.ulp(qty)
        and abs(gain + disallowed) <= 4 * max(math.ulp(gain), math.ulp(disallowed))
    )


class _OpeningLedger(TaxLotBook):
    """Track the boundary even if an operation partly mutates before failing."""

    def __init__(self, params: TaxParams, cash: float, start: pd.Timestamp) -> None:
        """Start the action boundary at the beginning of replay."""
        super().__init__(params, cash)
        self._boundary = start
        self._normalize_fractional_washes = False

    def _append(self, kind: str, date: pd.Timestamp, payload: Any) -> int:
        """Advance even if a multi-action operation fails after a partial mutation."""
        seq = super()._append(kind, date, payload)
        if kind == "buy":
            super()._append(
                "buy_cash_balance", date, {"version": 1, "ref_seq": seq, "cash": self.cash}
            )
        self._boundary = max(self._boundary, date)
        return seq

    def _taxes(
        self, extra: Mapping[int, tuple[float, float]] | None = None
    ) -> dict[int, _TaxResult]:
        """Net matched losses to zero in a tax-only view, preserving the recorded events."""
        if not self._normalize_fractional_washes:
            return super()._taxes(extra)
        tax_view = copy(self)
        tax_view._sales = [
            replace(sale, realization=replace(sale.realization, gain=0.0), disallowed=0.0)
            if _fully_matched_fractional_loss(sale)
            else sale
            for sale in self._sales
        ]
        return TaxLotBook._taxes(tax_view, extra)

    def _refresh_assessments(self, date: pd.Timestamp) -> None:
        """Record carry changes even when the assessed tax stays the same."""
        previous = {}
        for event in self.events:
            if event.kind in {"tax_assessment", "tax_adjustment", "carry_adjustment"}:
                previous[event.payload["year"]] = (event.payload["cf_st"], event.payload["cf_lt"])
        super()._refresh_assessments(date)
        results = self._taxes()
        for year, old in previous.items():
            result = results[year]
            if old != (result.cf_st, result.cf_lt):
                self._append(
                    "carry_adjustment",
                    date,
                    {
                        "version": 1,
                        "ref_seq": self._assessment_seqs[year],
                        "year": year,
                        "previous_cf_st": old[0],
                        "previous_cf_lt": old[1],
                        "cf_st": result.cf_st,
                        "cf_lt": result.cf_lt,
                    },
                )


class OpeningBook:
    """Expose guarded operations without exposing the underlying ledger interface."""

    def __init__(self, book: _OpeningLedger) -> None:
        """Keep the mutable ledger private to the interface."""
        self._book = book

    @property
    def params(self) -> TaxParams:
        """Return the immutable rates recorded at opening."""
        return self._book.params

    @property
    def cash(self) -> float:
        """Return available cash."""
        return self._book.cash

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        """Return immutable ledger events."""
        return self._book.events

    @property
    def unpaid_tax(self) -> float:
        """Return unpaid tax."""
        self._require_tax_history()
        return self._book.unpaid_tax

    @property
    def cf_st(self) -> float:
        """Return short-term loss carryforward."""
        self._require_tax_history()
        return self._book.cf_st

    @property
    def cf_lt(self) -> float:
        """Return long-term loss carryforward."""
        self._require_tax_history()
        return self._book.cf_lt

    def _require_tax_history(self) -> None:
        """Do not present unknown opening tax balances as zero."""
        if self._book.events[0].payload["zero_prior_tax_history"] is not True:
            raise ValueError("Tax balances require attested zero prior tax history")

    def verify_chain(self) -> bool:
        """Verify the ledger chain."""
        return self._book.verify_chain()

    def amended_tax(self, year: int) -> float:
        """Return a year's tax amendment."""
        return self._book.amended_tax(year)

    def _receivables(self) -> dict[str, Any]:
        """Derive outstanding entitlements from the ledger events."""
        pending: dict[str, Any] = {}
        for event in self.events:
            if event.kind == "dividend_entitlement":
                pending[event.payload["id"]] = event.payload
            elif event.kind == "dividend_payment":
                pending.pop(event.payload["id"])
        return pending

    def _require_prior_assessments(self, day: pd.Timestamp, include_current: bool = False) -> None:
        """Validate modeled prior closes and an existing current close when requested."""
        assessments = {
            event.payload["year"]: event for event in self.events if event.kind == "tax_assessment"
        }
        for year in range(self.events[0].date.year, day.year + int(include_current)):
            assessment = assessments.get(year)
            end = pd.Timestamp(year=year, month=12, day=31)
            if assessment is None or assessment.date != end:
                raise ValueError(f"Missing or incorrectly dated assessment for {year}")
            if any(
                event.date == end
                and event.seq > assessment.seq
                and event.kind
                in {
                    "buy",
                    "sell",
                    "split",
                    "rename",
                    "qualified_dividend",
                    "unqualified_dividend",
                    "interest",
                    "tax_payment",
                    "dividend_entitlement",
                    "dividend_payment",
                }
                for event in self.events
            ):
                raise ValueError(f"assessment precedes a year-end action for {year}")

    def entitle_dividend(
        self,
        identifier: str,
        symbol: str,
        shares: float,
        per_share: float,
        ex_date: str,
        payable_date: str,
        qualified: bool,
        source: str,
        known_date: str,
    ) -> None:
        """Record an evidenced entitlement before ex-date trading."""
        ex, payable, known = _day(ex_date), _day(payable_date), _day(known_date)
        _symbol(symbol)
        ledger = self._book
        if getattr(ledger, "_sealed", False) or ex < ledger._boundary or payable <= ex:
            raise ValueError("Invalid entitlement chronology")
        if payable.month == 1:
            raise ValueError("Unsupported January dividend tax treatment")
        self._require_prior_assessments(ex)
        if any(ex > _day(item["payable"]) for item in self._receivables().values()):
            raise ValueError("Dividend payment is overdue")
        if any(
            event.date == ex and event.kind in {"buy", "sell", "split", "rename"}
            for event in self.events
        ):
            raise ValueError("Entitlement must precede ex-date trading")
        if any(
            event.kind == "tax_assessment" and event.payload["year"] == ex.year
            for event in self.events
        ):
            raise ValueError("Entitlement cannot follow the year's assessment")
        if any(
            event.kind in {"qualified_dividend", "unqualified_dividend"} for event in self.events
        ):
            raise ValueError("Legacy dividend conflicts with recorded entitlement")
        if (
            not isinstance(identifier, str)
            or not identifier.strip()
            or not isinstance(source, str)
            or not source.strip()
            or source.strip().casefold() == "unknown"
            or type(qualified) is not bool
            or known > ex
            or any(
                event.kind == "dividend_entitlement"
                and (
                    event.payload["id"] == identifier
                    or (event.payload["symbol"] == symbol and event.date == ex)
                )
                for event in self.events
            )
        ):
            raise ValueError("Missing, duplicate or late dividend evidence")
        held = sum(lot.qty for lot in ledger._lots if lot.symbol == symbol)
        if (
            not math.isfinite(shares)
            or shares <= 0
            or not math.isfinite(per_share)
            or per_share <= 0
            or not math.isfinite(shares * per_share)
            or not math.isclose(shares, held, rel_tol=1e-12, abs_tol=0.0)
        ):
            raise ValueError("Invalid dividend amount or entitlement shares")
        ledger._append(
            "dividend_entitlement",
            ex,
            {
                "id": identifier,
                "symbol": symbol,
                "shares": shares,
                "per_share": per_share,
                "amount": shares * per_share,
                "payable": payable,
                "qualified": qualified,
                "source": source,
                "known_date": known,
            },
        )

    def pay_dividend(self, identifier: str, date: str) -> None:
        """Credit the original entitlement once, on its payable date."""
        day = _day(date)
        ledger = self._book
        self._require_prior_assessments(day)
        pending = self._receivables()
        item = pending.get(identifier)
        if (
            getattr(ledger, "_sealed", False)
            or item is None
            or day != _day(item["payable"])
            or day < ledger._boundary
            or any(day > _day(x["payable"]) for x in pending.values())
            or any(
                event.kind == "tax_assessment" and event.payload["year"] == day.year
                for event in self.events
            )
        ):
            raise ValueError("Invalid dividend payment chronology or identifier")
        memo = {id(sale.realization): sale.realization for sale in ledger._sales}
        candidate = deepcopy(ledger, memo)
        amount = item["amount"]
        if not math.isfinite(candidate.cash + amount):
            raise ValueError("Dividend would produce a nonfinite balance")
        kind = "qualified_dividend" if item["qualified"] else "unqualified_dividend"
        candidate._income.append((day, kind, amount))
        candidate.cash += amount
        candidate._append(
            "dividend_payment",
            day,
            {"id": identifier, "amount": amount, "kind": kind, "source": item["source"]},
        )
        candidate._refresh_assessments(day)
        from year_close_funding import _check_balances

        _check_balances(OpeningBook(candidate))
        ledger.__dict__.update(candidate.__dict__)

    def value_with_receivables(
        self, prices: dict[str, float], date: str, price_basis: str
    ) -> float:
        """Value raw holdings, cash and outstanding dividends before tax."""
        day = _day(date)
        pending = self._receivables()
        if (
            price_basis != "raw"
            or day < self._book._boundary
            or any(day > _day(item["payable"]) for item in pending.values())
        ):
            raise ValueError("Raw prices and chronological, current receivables are required")
        symbols = {lot.symbol for lot in self._book._lots}
        if set(prices) != symbols or any(not math.isfinite(p) or p < 0 for p in prices.values()):
            raise ValueError("A finite raw price is required for each holding")
        value = self.cash + sum(lot.qty * prices[lot.symbol] for lot in self._book._lots)
        value += sum(item["amount"] for item in pending.values())
        if not math.isfinite(value):
            raise ValueError("Nonfinite account value")
        return value

    def close_and_fund(
        self,
        year: int,
        payment: float,
        sales: list["FundingSale"],
        payment_date: str,
        max_sales: int,
        *,
        dividends: list["FundingDividend"] | None = None,
    ) -> float:
        """Close and fund a synthetic year using explicitly supplied fills."""
        from year_close_funding import close_and_fund

        return close_and_fund(
            self, year, payment, sales, payment_date, max_sales, dividends=dividends
        )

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
    zero_prior_tax_history: bool = False,
    no_unrepresented_cash_movements: bool = False,
    no_pre_window_unpaid_receivables: bool = False,
) -> OpeningBook:
    """Seed a synthetic book and replay all fills before the evaluation window.

    The caller attests that the starting lots already include prior adjustments,
    no earlier sale remains wash-eligible, and history contains every relevant
    same-symbol fill. Cash is the balance at history_start; earlier income,
    assessments and carryforwards are not imported. For replay across a year,
    attest there were no prior carryforwards, unpaid tax, or earlier taxable
    activity in the starting calendar year, and no omitted taxable activity
    during replay. This attestation is also required before later assessments
    or reading tax balances. Separately, attest that the replay interval has no
    unrepresented cash movements, including tax payments, transfers, fees,
    dividends or interest; only buy and sell fills are replayed.
    The caller also attests no unpaid dividend receivables existed at window start;
    importing those receivables is unsupported. Nonzero prior history is unsupported.
    Slices of one purchase must share
    purchase_id and purchase_order; order is unique within a purchase date
    and follows the original purchase sequence. Ambiguous slice ties are refused.
    """
    start, window = _day(history_start), _day(window_start)
    if window - start < WASH_WINDOW:
        raise ValueError("At least 30 days of pre-window history are required")
    if no_pending_prior_washes is not True or complete_history is not True:
        raise ValueError("Complete history and no prior pending washes must be attested")
    if window.year > start.year and zero_prior_tax_history is not True:
        raise ValueError("Cross-year replay requires attested zero prior tax history")
    if no_unrepresented_cash_movements is not True:
        raise ValueError("Replay requires attested absence of unrepresented cash movements")
    if no_pre_window_unpaid_receivables is not True:
        raise ValueError("Absence of pre-window unpaid receivables must be attested")
    book = _OpeningLedger(params, cash=cash, start=start)
    book._append(
        "opening_history",
        start,
        {
            "window_start": window,
            "complete_history": True,
            "no_pending_prior_washes": True,
            "cash": book.cash,
            "zero_prior_tax_history": zero_prior_tax_history is True,
            "no_unrepresented_cash_movements": True,
            "no_pre_window_unpaid_receivables": True,
            "st_rate": params.st_rate,
            "lt_rate": params.lt_rate,
        },
    )
    purchases: dict[str, tuple[pd.Timestamp, int, str]] = {}
    order_keys: dict[tuple[pd.Timestamp, int], str] = {}
    slice_keys: set[tuple[str, pd.Timestamp, float]] = set()
    unused_purchases: set[str] = set()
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
        acquired = _day(item["acquired"])
        if item["replacement_used"] is False:
            if acquired != purchased or purchase_id in unused_purchases:
                raise ValueError(
                    "Unused purchase must have one slice and its original holding date"
                )
            unused_purchases.add(purchase_id)
        slice_key = (purchase_id, acquired, float(item["basis_per_share"]))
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
    replay_year = start.year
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
        while replay_year < date.year:
            book.year_end(replay_year, pd.Timestamp(year=replay_year, month=12, day=31))
            from year_close_funding import _check_balances

            _check_balances(OpeningBook(book))
            replay_year += 1
        getattr(book, fill["kind"])(fill["symbol"], fill["qty"], fill["price"], date)
        from year_close_funding import _check_balances

        _check_balances(OpeningBook(book))
        previous = date
    while replay_year < window.year:
        book.year_end(replay_year, pd.Timestamp(year=replay_year, month=12, day=31))
        from year_close_funding import _check_balances

        _check_balances(OpeningBook(book))
        replay_year += 1
    book._boundary = window
    return OpeningBook(book)
