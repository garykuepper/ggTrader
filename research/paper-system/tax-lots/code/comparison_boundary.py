"""Provide a restricted synthetic comparison interface."""

from copy import deepcopy
from typing import Any, Callable

from opening_history import OpeningBook, _day, import_opening_history
from tax_lots import TaxParams


class _ComparisonBook:
    """Expose only actions that preserve fully funded annual closes.

    This is an interface contract, not a security boundary against Python introspection.
    """

    def __init__(self, book: OpeningBook) -> None:
        """Own the imported book without providing a supported mutable handle."""
        self.__book = book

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
            ledger = self.__book._book
            memo = {id(sale.realization): sale.realization for sale in ledger._sales}
            candidate = deepcopy(self.__book, memo)
            result = getattr(candidate, name)(*args, **kwargs)
            if any(
                event.kind in {"tax_adjustment", "carry_adjustment"}
                for event in candidate.events[len(self.__book.events) :]
            ):
                raise ValueError("Closed-year amendments are unsupported")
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
