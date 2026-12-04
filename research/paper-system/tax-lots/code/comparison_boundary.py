"""Provide a restricted synthetic comparison interface."""

import math
from copy import deepcopy
from typing import Any, Callable

from opening_history import OpeningBook, _day, _symbol, import_opening_history
from ric_dividend_timeline import timeline
from tax_lots import TaxParams


class _ComparisonBook:
    """Expose only actions that preserve fully funded annual closes.

    This is an interface contract, not a security boundary against Python introspection.
    """

    def __init__(self, book: OpeningBook) -> None:
        """Own the imported book without providing a supported mutable handle."""
        self.__book = book
        self.__ric: dict[str, Any] | None = None

    @property
    def cash(self) -> float:
        """Return available cash."""
        return self.__book.cash

    @property
    def unpaid_tax(self) -> float:
        """Return assessed unpaid tax."""
        return self.__book.unpaid_tax

    @property
    def events(self) -> tuple:
        """Return the ledger event stream."""
        return self.__book.events

    def verify_chain(self) -> bool:
        """Verify the event chain."""
        return self.__book.verify_chain()

    def _journal_opening_book(self) -> OpeningBook:
        """Expose the study-local ledger to the journal owner only."""
        return self.__book

    def register_ric_dividend(
        self,
        *,
        symbol: str,
        issuer: str,
        declaration: str,
        ex_date: str,
        record: str,
        scheduled: str,
        shares: int,
        cents_per_share: int,
        character: str,
        source: str,
    ) -> None:
        """Block comparison on an unclassified, caller-supplied RIC entitlement."""
        _symbol(symbol)
        ex = _day(ex_date)
        ledger = self.__book._book
        if (
            self.__ric is not None
            or getattr(ledger, "_sealed", False)
            or ex < ledger._boundary
            or any(event.date == ex for event in self.__book.events)
            or self.__book._receivables()
        ):
            raise ValueError("Unsupported RIC entitlement chronology")
        self.__book._require_prior_assessments(ex)
        held = sum(lot.qty for lot in ledger._lots if lot.symbol == symbol)
        if held != shares:
            raise ValueError("RIC entitlement shares must match holdings")
        facts = dict(
            issuer=issuer,
            declaration=declaration,
            ex_date=ex_date,
            record=record,
            scheduled=scheduled,
            shares=shares,
            cents_per_share=cents_per_share,
            character=character,
            source=source,
        )
        timeline(**facts, as_of=ex_date, actual_payment=None, payment_observed=None)
        self.__ric = facts

    def ric_dividend_status(
        self,
        *,
        as_of: str,
        actual_payment: str | None,
        payment_observed: str | None,
    ) -> dict[str, int | str | None]:
        """Report caller-asserted timing only; the comparison remains blocked."""
        if self.__ric is None:
            raise ValueError("No registered RIC entitlement")
        return timeline(
            **self.__ric,
            as_of=as_of,
            actual_payment=actual_payment,
            payment_observed=payment_observed,
        )

    def __getattr__(self, name: str) -> Callable[..., Any]:
        """Stage supported economic actions and reject any unpaid assessment."""
        allowed = {
            "buy",
            "sell",
            "split",
            "rename",
            "interest",
            "entitle_dividend",
            "pay_dividend",
            "terminal_liquidate",
            "close_and_fund",
            "loss_status",
        }
        if name not in allowed:
            raise AttributeError(name)

        def action(*args: Any, **kwargs: Any) -> Any:
            if self.__ric is not None and name != "loss_status":
                raise ValueError("RIC entitlement blocks comparison actions")
            if name == "close_and_fund" and kwargs.get("dividends"):
                raise ValueError("Legacy dividend credits are unsupported by comparison")
            ledger = self.__book._book
            memo = {id(sale.realization): sale.realization for sale in ledger._sales}
            candidate = deepcopy(self.__book, memo)
            result = getattr(candidate, name)(*args, **kwargs)
            new_events = candidate.events[len(self.__book.events) :]
            assessments = {
                event.payload["year"]: event.seq
                for event in candidate.events
                if event.kind == "tax_assessment"
            }
            sales = {sale.ref_seq: sale for sale in candidate._book._sales}
            if any(
                event.kind in {"tax_adjustment", "carry_adjustment"}
                or (
                    event.kind == "wash_adjustment"
                    and assessments.get(
                        sales[event.payload["ref_seq"]].realization.date.year, event.seq
                    )
                    < event.seq
                )
                for event in new_events
            ):
                raise ValueError("Closed-year amendments are unsupported")
            if name == "split" and (
                any(
                    not all(
                        math.isfinite(value)
                        for value in (lot.qty, lot.per_share, lot.qty * lot.per_share)
                    )
                    for lot in candidate._book._lots
                )
                or any(
                    not math.isfinite(sale.split_factor) or not math.isfinite(sale.remaining)
                    for sale in candidate._book._sales
                )
            ):
                raise ValueError("Nonfinite split holdings or wash quantity")
            if abs(candidate.unpaid_tax) > 1e-10:
                raise ValueError("A comparison action must leave assessed tax fully paid")
            self.__book = candidate
            return result

        return action


def open_comparison(params: TaxParams, **kwargs: Any) -> _ComparisonBook:
    """Import an attested same-year opening with no prior tax history."""
    if kwargs.get("zero_prior_tax_history") is not True:
        raise ValueError("Comparison requires zero prior tax history")
    if _day(kwargs["history_start"]).year != _day(kwargs["window_start"]).year:
        raise ValueError("Cross-year opening replay is unsupported")
    return _ComparisonBook(import_opening_history(params, **kwargs))
