"""Own a limited synthetic research account with pinned fill inputs."""

import math
import re
from copy import deepcopy
from dataclasses import asdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

from ggTrader.lab.research_tax_lots_c8 import PairedWashTaxLotBook
from ggTrader.lab.research_tax_lots_v1 import (
    PAYMENT_TOLERANCE,
    REL_TOL,
    WASH_WINDOW,
    LedgerEvent,
    TaxLotBook,
    TaxParams,
    _Lot,
)


def _calendar(value: Any) -> date:
    """Parse an unambiguous ISO date without accepting timestamps."""
    if not isinstance(value, str):
        raise ValueError("Invalid date")
    try:
        result = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Invalid date") from error
    if result.isoformat() != value:
        raise ValueError("Invalid date")
    return result


def _match_receipt(observed: Any, expected: float) -> None:
    """Check the observed cash amount without rounding large integers."""
    if isinstance(observed, bool) or not isinstance(observed, (int, float)):
        raise ValueError("Invalid observed receipt amount")
    try:
        difference = abs(Decimal(str(observed)) - Decimal(str(expected)))
    except InvalidOperation as error:
        raise ValueError("Invalid observed receipt amount") from error
    if not difference.is_finite() or difference > Decimal("0.000000001"):
        raise ValueError("Observed receipt amount mismatch")


def _receipt_key(source: str, ident: str, revision: str, independent: bool) -> tuple[str, ...]:
    """Treat revisions as versions of an identity when requested."""
    return (source, ident) if independent else (source, ident, revision)


def _check_share_totals(book: TaxLotBook) -> None:
    """Reject positions whose combined share count cannot be represented."""
    totals: dict[str, float] = {}
    for lot in book._lots:
        totals[lot.symbol] = totals.get(lot.symbol, 0.0) + lot.qty
        if not math.isfinite(totals[lot.symbol]):
            raise ValueError("nonfinite aggregate share quantity")


def _check_tax_totals(book: TaxLotBook) -> None:
    """Reject annual taxable buckets that overflow despite finite fills."""
    totals: dict[tuple[int, str], float] = {}
    for sale in book._sales:
        key = (sale.realization.date.year, sale.realization.term)
        totals[key] = totals.get(key, 0.0) + sale.realization.gain + sale.disallowed
    for when, kind, value in book._income:
        key = (when.year, kind)
        totals[key] = totals.get(key, 0.0) + value
    if (
        any(not math.isfinite(value) for value in totals.values())
        or not math.isfinite(sum(book._assessments.values()))
        or not math.isfinite(book._paid)
    ):
        raise ValueError("nonfinite aggregate tax bucket")


def _qualified_lot(
    book: TaxLotBook, lot: dict[str, Any], ex_date: date, splits: tuple[LedgerEvent, ...]
) -> float:
    """Count the shares of one entitlement lot meeting the holding rule."""
    start, end = ex_date - timedelta(days=60), ex_date + timedelta(days=60)
    if lot["acquired"] != lot["purchased"] or lot["replacement_used"]:
        raise ValueError("Unsupported qualification lot history")
    remaining, qualified = lot["qty"], 0.0
    for sale in book._sales:
        if sale.realization.lot_id != lot["id"] or sale.realization.date.date() < ex_date:
            continue
        disposed = sale.realization.date.date()
        # Sale quantities use the units in effect at execution, even on a split day.
        factor = math.prod(event.payload["ratio"] for event in splits if event.seq < sale.ref_seq)
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid cumulative qualification split ratio")
        quantity = sale.realization.qty / factor
        if not math.isfinite(quantity) or quantity <= 0:
            raise ValueError("Invalid split-adjusted entitlement disposition")
        remaining -= quantity
        if (min(disposed, end) - max(lot["acquired"], start - timedelta(days=1))).days > 60:
            qualified += quantity
    tolerance = max(1e-12, abs(lot["qty"]) * 1e-12)
    if remaining < -tolerance:
        raise ValueError("Disposition exceeds entitlement")
    if (end - max(lot["acquired"], start - timedelta(days=1))).days > 60:
        qualified += max(remaining, 0.0)
    return qualified


def _qualified_ric(
    book: TaxLotBook,
    item: dict[str, Any],
    facts: dict[str, Any],
    observed: date,
    payment: date,
    *,
    allow_splits: bool = False,
    ordinary_shortcut: bool = False,
) -> tuple[float, date]:
    """Compute qualified income after complete lot-level holding evidence."""
    ordinary_only = ordinary_shortcut and _zero_eligible(facts)
    splits = () if ordinary_only else _qualification_splits(book, item, allow_splits=allow_splits)
    required = {
        "eligible_fraction",
        "available",
        "source",
        "revision",
        "ordinary",
    }
    allowed = required | {"complete_holding_history", "no_diminished_risk"}
    if not ordinary_only:
        required = allowed
    if not isinstance(facts, dict) or not required <= facts.keys() <= allowed:
        raise ValueError("Incomplete dividend classification")
    fraction = facts["eligible_fraction"]
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or not 0 <= fraction <= 1
        or facts["ordinary"] is not True
        or (
            not ordinary_only
            and (
                facts["complete_holding_history"] is not True
                or facts["no_diminished_risk"] is not True
            )
        )
    ):
        raise ValueError("Unsupported dividend qualification facts")
    if any(
        not isinstance(facts[key], str)
        or not facts[key].strip()
        or facts[key].strip().casefold() == "unknown"
        for key in ("source", "revision")
    ):
        raise ValueError("Missing dividend classification source")
    available = _calendar(facts["available"])
    revision = _classification_date(
        item, observed, available, wait=not ordinary_only, verify_declaration=True
    )
    if payment < revision:
        raise ValueError("Qualification evidence is not yet available")
    if ordinary_only:
        return 0.0, revision
    lots = item["lots"]
    if not lots and item["amount"] == 0:
        return 0.0, revision
    if not lots or len({lot["id"] for lot in lots}) != len(lots):
        raise ValueError("Unsupported entitlement lot identity")
    total = math.fsum(lot["qty"] for lot in lots)
    qualified = sum(_qualified_lot(book, lot, item["ex_date"], splits) for lot in lots)
    if not math.isfinite(total) or total <= 0 or qualified > total + max(1e-12, total * 1e-12):
        raise ValueError("Invalid qualified share total")
    return item["amount"] * (min(qualified, total) / total) * fraction, revision


def _zero_eligible(facts: Any) -> bool:
    """Identify a numeric zero without accepting a boolean as issuer evidence."""
    fraction = facts.get("eligible_fraction") if isinstance(facts, dict) else None
    return type(fraction) in (float, int) and fraction == 0


def _classification_date(
    item: dict[str, Any],
    observed: date,
    available: date,
    *,
    wait: bool,
    verify_declaration: bool = False,
) -> date:
    """Apply the qualification window only when holding evidence is needed."""
    if verify_declaration and available < item.get("declaration", item["ex_date"]):
        raise ValueError("Classification predates declaration")
    effective = max(observed, available)
    return max(effective, item["ex_date"] + timedelta(days=60)) if wait else effective


def _qualification_splits(
    book: TaxLotBook, item: dict[str, Any], *, allow_splits: bool
) -> tuple[LedgerEvent, ...]:
    """Require supported holding history and collect post-entitlement splits."""
    if "snapshot_seq" in item:
        lot_ids = {lot["id"] for lot in item["lots"]}
        if any(
            event.kind == "wash_adjustment"
            and event.seq > item["snapshot_seq"]
            and event.payload["replacement_lot_id"] in lot_ids
            for event in book.events
        ):
            raise ValueError("Post-entitlement wash adjustment requires holding-period review")
    splits = tuple(
        event
        for event in book.events
        if event.kind == "split"
        and event.payload["symbol"] == item["symbol"]
        and (
            event.seq > item["snapshot_seq"]
            if allow_splits
            else event.date.date() >= item["ex_date"]
        )
    )
    if splits and not allow_splits:
        raise ValueError("Qualification after a split is unsupported")
    return splits


def _check_cost_precision(
    qty: float, price: float, cost: float, actual_price: float, side: str
) -> None:
    """Reject a costed execution whose amount loses more than one nanodollar."""
    if cost and qty * price > 1e15:
        raise ValueError("Execution cost exceeds supported amount range")
    qty_d, price_d, cost_d, actual_d = (Decimal(str(v)) for v in (qty, price, cost, actual_price))
    expected = qty_d * price_d + (cost_d if side == "buy" else -cost_d)
    if abs(qty_d * actual_d - expected) > Decimal("0.000000001"):
        raise ValueError("Execution cost cannot be represented at supported precision")


def _check_cost_cash(
    before: float, after: float, qty: float, price: float, cost: float, side: str
) -> None:
    """Ensure the costed balance movement is represented to one nanodollar."""
    if cost and max(abs(before), abs(after)) > 1e15:
        raise ValueError("Execution cost cash exceeds supported amount range")
    before_d, after_d, qty_d, price_d, cost_d = (
        Decimal(str(value)) for value in (before, after, qty, price, cost)
    )
    gross = qty_d * price_d
    expected = before_d - gross - cost_d if side == "buy" else before_d + gross - cost_d
    if abs(after_d - expected) > Decimal("0.000000001"):
        raise ValueError("Execution cost cash movement cannot be represented")


def _assessment_scope(book: TaxLotBook, year: int, version: int) -> bool:
    """Accept funded earlier modeled years only for the composed version."""
    years = set(book._assessments)
    if version >= 26:
        return year in years
    return years == {year} if version < 24 else year in years and all(y <= year for y in years)


def _ric_adjustments_only(book: TaxLotBook, *, allow_wash: bool = False) -> bool:
    """Recognize revisions caused by classifications or supported washes."""
    kinds = {"ric_classification_observed", "in_year_ric_classification"}
    if allow_wash:
        kinds.add("wash_adjustment")
    previous = None
    for event in book.events:
        if event.kind == "tax_adjustment":
            if previous not in kinds:
                return False
            if allow_wash:
                # An amendment can change several years through capital-loss carry.
                continue
        previous = event.kind
    return True


def _fund_sale(
    book: TaxLotBook,
    sale: dict[str, Any],
    previous: date,
    payment: date,
    *,
    strict_cost: bool,
    allow_loss: bool = False,
) -> date:
    """Stage one dated, costed funding sale subject to the manifest's loss policy."""
    if not isinstance(sale, dict) or set(sale) != {"symbol", "qty", "price", "cost", "date"}:
        raise ValueError("Invalid funding sale")
    try:
        sale_day = date.fromisoformat(sale["date"])
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid funding date") from error
    if sale_day.isoformat() != sale["date"] or not previous <= sale_day <= payment:
        raise ValueError("Funding sales must be chronological and precede payment")
    symbol, qty, price, cost = sale["symbol"], sale["qty"], sale["price"], sale["cost"]
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("Invalid funding symbol")
    if (
        any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in (qty, price, cost)
        )
        or qty <= 0
        or price < 0
        or not 0 <= cost <= qty * price
        or not math.isfinite(qty * price)
    ):
        raise ValueError("Invalid funding amounts")
    if qty > sum(lot.qty for lot in book._lots if lot.symbol == symbol):
        raise ValueError("Funding quantity exceeds held shares")
    events_before = len(book.events)
    costed_price = (qty * price - cost) / qty
    if strict_cost:
        _check_cost_precision(qty, price, cost, costed_price, "sell")
    cash_before = book.cash
    realized = book.sell(symbol, qty, costed_price, pd.Timestamp(sale_day))
    if sum(item.qty for item in realized) != qty:
        raise ValueError("Funding sale underfill is unsupported")
    if strict_cost:
        _check_cost_cash(cash_before, book.cash, qty, price, cost, "sell")
    _check_tax_totals(book)
    if not allow_loss and (
        any(item.gain < 0 for item in realized)
        or any(
            event.kind in ("wash_adjustment", "tax_adjustment")
            for event in book.events[events_before:]
        )
    ):
        raise ValueError("Funding losses and amendments are unsupported")
    if not math.isfinite(book.cash):
        raise ValueError("Funding sale would produce nonfinite cash")
    book._append("funding_cost", pd.Timestamp(sale_day), {"gross": qty * price, "cost": cost})
    return sale_day


def _fund_classification(
    book: TaxLotBook,
    sales: list[dict[str, Any]],
    revision: date,
    payment: date,
    *,
    strict_cost: bool,
) -> None:
    """Apply the older journal's combined classification and tax payment."""
    previous = revision
    for sale in sales:
        previous = _fund_sale(book, sale, previous, payment, strict_cost=strict_cost)
    book.pay_tax(book.unpaid_tax, pd.Timestamp(payment))


class ResearchAccounting:
    """Run synthetic fills, corporate actions and tax settlement under a pinned policy."""

    _book_type = TaxLotBook

    def __init__(
        self, cash: float, source_pin: str, *, tax_params: TaxParams | None = None
    ) -> None:
        """Open an empty synthetic account with one fixed source identifier."""
        if isinstance(cash, bool):
            raise ValueError("Cash must be numeric, not boolean")
        if not isinstance(source_pin, str) or not source_pin.strip():
            raise ValueError("A source pin is required")
        self._source_pin = source_pin
        self._book = self._book_type(tax_params or TaxParams(), cash=cash)
        self._date: date | None = None
        self._closed = False
        self._terminal_pending = False
        self._terminal_sale_date: date | None = None
        self._distributions: dict[str, dict[str, Any]] = {}
        self._conservative_ric = False
        self._enforce_receipt_unique = True
        self._receipt_revision_independent = True

    @property
    def _c8_accounting(self) -> bool:
        """Use costed C8 mechanics from manifest version 25 onward."""
        return getattr(self, "_manifest_version", 0) >= 25

    @property
    def _v26(self) -> bool:
        """Enable prospective ETF accounting rules only for versioned replays."""
        return getattr(self, "_manifest_version", 0) >= 26

    @classmethod
    def from_lots(
        cls,
        cash: float,
        source_pin: str,
        start: str,
        lots: list[dict[str, Any]],
        no_prior_tax_or_pending_wash: bool,
        complete_opening: bool,
        no_prior_wash_adjustments: bool,
        *,
        tax_params: TaxParams | None = None,
    ) -> "ResearchAccounting":
        """Seed attested complete lots with per-share basis and original identities."""
        if (
            no_prior_tax_or_pending_wash is not True
            or complete_opening is not True
            or no_prior_wash_adjustments is not True
        ):
            raise ValueError("Complete opening and zero prior tax and wash attestation required")
        account = cls(cash, source_pin, tax_params=tax_params)
        day = account._check(start, source_pin)
        ids = set()
        purchase_days = set()
        if not isinstance(lots, list):
            raise ValueError("Opening lots must be a list")
        for item in lots:
            if not isinstance(item, dict) or set(item) != {"id", "symbol", "qty", "basis", "date"}:
                raise ValueError("Invalid opening lot")
            ident, symbol = item["id"], item["symbol"]
            if (
                not isinstance(ident, str)
                or not ident.strip()
                or ident in ids
                or re.fullmatch(r"L[0-9]{6,}", ident)
                or not isinstance(symbol, str)
                or not re.fullmatch(r"[A-Z0-9-]+", symbol)
            ):
                raise ValueError("Invalid opening lot identity or symbol")
            ids.add(ident)
            qty, basis = item["qty"], item["basis"]
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in (qty, basis)
            ):
                raise ValueError("Invalid opening lot amounts")
            if not math.isfinite(qty) or qty <= 0 or not math.isfinite(basis) or basis < 0:
                raise ValueError("Invalid opening lot amounts")
            try:
                acquired = date.fromisoformat(item["date"])
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid lot date") from error
            if acquired.isoformat() != item["date"] or acquired >= day:
                raise ValueError("Invalid lot date")
            if (symbol, acquired) in purchase_days:
                raise ValueError("Same-day purchase order is unsupported")
            purchase_days.add((symbol, acquired))
            timestamp = pd.Timestamp(acquired)
            account._book._lots.append(_Lot(ident, symbol, qty, basis, timestamp, timestamp))
        if not math.isfinite(sum(lot.qty * lot.per_share for lot in account._book._lots)):
            raise ValueError("Nonfinite aggregate opening basis")
        _check_share_totals(account._book)
        account._book._append(
            "opening_lots",
            pd.Timestamp(day),
            {
                "lots": lots,
                "source": source_pin,
                "cash": cash,
                "complete_opening": complete_opening,
                "no_prior_tax_or_pending_wash": no_prior_tax_or_pending_wash,
                "no_prior_wash_adjustments": no_prior_wash_adjustments,
                "tax_params": asdict(account._book.params),
            },
        )
        account._date = day
        return account

    @classmethod
    def from_history(
        cls,
        cash: float,
        source_pin: str,
        history_start: str,
        window_start: str,
        lots: list[dict[str, Any]],
        fills: list[dict[str, Any]],
        attestations: dict[str, bool],
    ) -> "ResearchAccounting":
        """Replay an attested same-year history before opening the window."""
        if not isinstance(attestations, dict) or any(
            attestations.get(key) is not True
            for key in (
                "complete_history",
                "no_unrepresented_cash_movements",
                "no_earlier_same_year_taxable_activity",
            )
        ):
            raise ValueError("Complete history attestation required")
        try:
            start = date.fromisoformat(history_start)
            window = date.fromisoformat(window_start)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid history dates") from error
        if (
            start.isoformat() != history_start
            or window.isoformat() != window_start
            or window - start < timedelta(days=30)
            or start.year != window.year
        ):
            raise ValueError("History requires at least 30 days in one tax year")
        if not isinstance(fills, list):
            raise ValueError("History fills must be a list")
        account = cls.from_lots(
            cash,
            source_pin,
            history_start,
            lots,
            attestations.get("no_prior_tax_or_pending_wash", False),
            True,
            attestations.get("no_prior_wash_adjustments", False),
        )
        for item in fills:
            if not isinstance(item, dict) or set(item) != {
                "side",
                "symbol",
                "qty",
                "price",
                "date",
            }:
                raise ValueError("Invalid history fill")
            try:
                fill_date = date.fromisoformat(item["date"])
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid history fill date") from error
            if not start <= fill_date < window:
                raise ValueError("History fill falls outside replay interval")
            account.fill(
                item["side"], item["symbol"], item["qty"], item["price"], item["date"], source_pin
            )
        account._book._append(
            "history_complete",
            pd.Timestamp(window),
            {
                "start": history_start,
                "window": window_start,
                "complete": True,
                "fill_count": len(fills),
                "no_unrepresented_cash_movements": True,
                "no_earlier_same_year_taxable_activity": True,
            },
        )
        account._date = window
        return account

    def _check(self, value: str, source_pin: str, *, settlement: bool = False) -> date:
        """Reject unsupported dates and source revisions before mutation."""
        if source_pin != self._source_pin:
            raise ValueError("Mismatched source pin")
        if self._closed:
            raise ValueError("Account is closed")
        if self._terminal_pending and not settlement:
            raise ValueError("Terminal sale has sealed trading")
        if not isinstance(value, str):
            raise ValueError("Date must be ISO YYYY-MM-DD")
        try:
            day = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("Date must be ISO YYYY-MM-DD") from error
        if day.isoformat() != value or (self._date and day < self._date):
            raise ValueError("Invalid or backdated action")
        if (
            self._date
            and day.year != self._date.year
            and not (
                self._v26
                and day.year == self._date.year + 1
                and self._date.year in self._book._assessments
            )
        ):
            raise ValueError("Multiple tax years are unsupported")
        if not self._v26 and any(
            not item["received"]
            and day > item["pay_date"]
            and not (self._conservative_ric and item["issuer"] == "ric")
            for item in self._distributions.values()
        ):
            raise ValueError("A dividend payment is overdue")
        if any(
            item["issuer"] == "ric"
            and not (self._v26 or self._conservative_ric)
            and not item["received"]
            and day >= item["earliest_cash"]
            for item in self._distributions.values()
        ):
            raise ValueError("RIC settlement is required before this action")
        return day

    def enable_conservative_ric(self, day: str, source_pin: str) -> None:
        """Keep an unobserved synthetic RIC receipt nonspendable until observed."""
        parsed = self._check(day, source_pin)
        if self._conservative_ric or self._distributions:
            raise ValueError("RIC cash policy must be set once before entitlements")
        book = self._staged(parsed)
        book._append("ric_cash_policy", pd.Timestamp(parsed), {"policy": "unobserved_receivable"})
        self._book, self._date, self._conservative_ric = book, parsed, True

    def _staged(self, day: date) -> TaxLotBook:
        """Pin an empty opening at its first actual modeled action."""
        book = deepcopy(self._book)
        if not book.events:
            book._append(
                "opening_cash",
                pd.Timestamp(day),
                {"cash": book.cash, "source": self._source_pin, "tax_params": asdict(book.params)},
            )
        return book

    def entitle(  # noqa: C901, PLR0912, PLR0913
        self,
        ident: str,
        symbol: str,
        per_share: float,
        ex_date: str,
        pay_date: str,
        source_pin: str,
        *,
        issuer: str | None = None,
        ric_facts: dict[str, str] | None = None,
        economic_id: str | None = None,
    ) -> None:
        """Record an ex-date receivable before the day's trading."""
        day = self._check(ex_date, source_pin)
        if not isinstance(ident, str) or not ident.strip() or ident in self._distributions:
            raise ValueError("Invalid or duplicate distribution ID")
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
            raise ValueError("Invalid distribution symbol")
        if getattr(self, "_manifest_version", 0) >= 18:
            if (
                not isinstance(economic_id, str)
                or not economic_id.strip()
                or economic_id != economic_id.strip()
                or economic_id.strip().casefold() == "unknown"
                or any(
                    item.get("economic_id") == economic_id for item in self._distributions.values()
                )
            ):
                raise ValueError("Invalid or duplicate economic event identity")
        elif economic_id is not None or any(
            item["symbol"] == symbol and item["ex_date"] == day
            for item in self._distributions.values()
        ):
            raise ValueError("Duplicate symbol and ex-date")
        if any(
            event.date.date() == day and event.kind in ("buy", "sell", "split")
            for event in self._book.events
        ):
            raise ValueError("Entitlement must precede ex-date trading")
        try:
            payable = date.fromisoformat(pay_date)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid payable date") from error
        ordinary_january = (
            issuer == "non_ric_non_reit" and payable.year == day.year + 1 and payable.month == 1
        )
        earliest_cash = payable
        if issuer == "ric":
            if not isinstance(ric_facts, dict) or set(ric_facts) != {
                "declaration",
                "record",
                "known_date",
                "earliest_cash_date",
            }:
                raise ValueError("RIC facts are required")
            declaration, record, known, earliest_cash = (
                _calendar(ric_facts[key])
                for key in ("declaration", "record", "known_date", "earliest_cash_date")
            )
            if not (
                declaration.year == day.year == record.year
                and declaration.month in (10, 11, 12)
                and record.month in (10, 11, 12)
                and declaration <= record
                and declaration <= known <= day <= earliest_cash <= payable
                and payable.year == day.year + 1
                and payable.month == 1
            ):
                raise ValueError("Invalid or late RIC facts")
        if (
            payable.isoformat() != pay_date
            or payable < day
            or (
                (payable.year != day.year or payable.month == 1)
                and not ordinary_january
                and issuer != "ric"
                and not (self._v26 and issuer == "ric_in_year" and payable.year == day.year)
            )
        ):
            raise ValueError("January or cross-year dividend timing is unsupported")
        allowed_issuers = (None, "non_ric_non_reit", "ric")
        if getattr(self, "_manifest_version", 0) >= 20:
            allowed_issuers += ("ric_in_year",)
        if issuer not in allowed_issuers or (issuer != "ric" and ric_facts is not None):
            raise ValueError("Unsupported issuer classification")
        if (
            isinstance(per_share, bool)
            or not isinstance(per_share, (int, float))
            or not math.isfinite(per_share)
            or per_share < 0
        ):
            raise ValueError("Invalid dividend amount")
        qty = sum(lot.qty for lot in self._book._lots if lot.symbol == symbol)
        amount = qty * per_share
        if not math.isfinite(amount):
            raise ValueError("Nonfinite dividend amount")
        book = self._staged(day)
        book._append(
            "distribution_entitlement",
            pd.Timestamp(day),
            {
                "id": ident,
                "symbol": symbol,
                "qty": qty,
                "per_share": per_share,
                "amount": amount,
                "pay_date": pay_date,
                "issuer": issuer,
                **({"economic_id": economic_id} if economic_id is not None else {}),
                **({"ric_facts": ric_facts} if issuer == "ric" else {}),
            },
        )
        self._book, self._date = book, day
        self._distributions[ident] = {
            "symbol": symbol,
            "ex_date": day,
            "pay_date": payable,
            "amount": amount,
            "received": False,
            "classified": False,
            "issuer": issuer,
            "earliest_cash": earliest_cash,
            **(
                {"snapshot_seq": book.events[-1].seq}
                if getattr(self, "_manifest_version", 0) >= 22
                else {}
            ),
            **({"economic_id": economic_id} if economic_id is not None else {}),
            **({"declaration": declaration} if issuer == "ric" else {}),
            **(
                {
                    "lots": [
                        {
                            "id": lot.lot_id,
                            "qty": lot.qty,
                            "acquired": lot.acquired.date(),
                            "purchased": lot.purchased.date(),
                            "replacement_used": lot.replacement_used,
                        }
                        for lot in book._lots
                        if lot.symbol == symbol
                    ],
                }
                if issuer == "ric" or getattr(self, "_manifest_version", 0) >= 20
                else {}
            ),
        }

    def receive(
        self, ident: str, day: str, source_pin: str, *, observed_date: str | None = None
    ) -> None:
        """Credit an ordinary receivable once its cash is observed."""
        if observed_date is not None and not self._v26:
            raise ValueError("Late receipt evidence requires manifest version 26")
        parsed = self._check(
            day if observed_date is None else observed_date, source_pin, settlement=True
        )
        item = self._distributions.get(ident)
        if item is None:
            raise ValueError("Unknown distribution")
        if item["issuer"] == "ric":
            raise ValueError("RIC requires an evidenced receipt")
        if item["received"]:
            raise ValueError("Dividend already received")
        if (self._v26 and (_calendar(day) != item["pay_date"] or parsed < item["pay_date"])) or (
            not self._v26 and parsed != item["pay_date"]
        ):
            raise ValueError("Receipt must be on payable date")
        book = self._staged(parsed)
        book.cash += item["amount"]
        if not math.isfinite(book.cash):
            raise ValueError("Nonfinite dividend cash")
        book._append(
            "distribution_receipt",
            pd.Timestamp(parsed),
            {
                "id": ident,
                "amount": item["amount"],
                **({"pay_date": day, "observed_date": parsed.isoformat()} if self._v26 else {}),
            },
        )
        self._book, self._date = book, parsed
        item["received"] = True
        if self._v26:
            item["observed_date"] = parsed

    def observe_ric(
        self,
        ident: str,
        actual_date: str,
        observed_date: str,
        source_pin: str,
        *,
        observed_amount: float,
        receipt_id: str,
        revision: str,
    ) -> None:
        """Move an observed synthetic RIC receivable into spendable cash."""
        if not (self._v26 or self._conservative_ric):
            raise ValueError("Conservative RIC cash policy is required")
        observed = self._check(
            observed_date,
            source_pin,
            settlement=self._terminal_pending and getattr(self, "_manifest_version", 0) >= 17,
        )
        actual = _calendar(actual_date)
        item = self._distributions.get(ident)
        if item is None or item["issuer"] != "ric" or item["received"]:
            raise ValueError("Missing or observed RIC entitlement")
        year = item["ex_date"].year
        if not (
            item["earliest_cash"] <= actual <= observed
            and actual.month == 1
            and actual.year == year + 1
            and observed.year == year + 1
        ):
            raise ValueError("Unsupported receipt chronology")
        if any(
            not isinstance(value, str) or not value.strip() or value.strip().casefold() == "unknown"
            for value in (receipt_id, revision)
        ):
            raise ValueError("Receipt identity and revision are required")
        identity = _receipt_key(
            source_pin, receipt_id, revision, self._receipt_revision_independent
        )
        if self._enforce_receipt_unique and any(
            other is not item
            and other.get("receipt_evidence") is not None
            and _receipt_key(
                other["receipt_evidence"]["source_pin"],
                other["receipt_evidence"]["receipt_id"],
                other["receipt_evidence"]["revision"],
                self._receipt_revision_independent,
            )
            == identity
            for other in self._distributions.values()
        ):
            raise ValueError("Receipt identity already belongs to another distribution")
        _match_receipt(observed_amount, item["amount"])
        book = self._staged(observed)
        if not _assessment_scope(book, year, getattr(self, "_manifest_version", 0)) or (
            not self._v26 and book.unpaid_tax != 0
        ):
            raise ValueError("A fully funded prior-year assessment is required")
        book.cash += item["amount"]
        if not math.isfinite(book.cash):
            raise ValueError("Nonfinite receipt cash")
        book._append(
            "ric_receipt_observed",
            pd.Timestamp(observed),
            {
                "id": ident,
                "actual_date": actual_date,
                "amount": item["amount"],
                "receipt_id": receipt_id,
                "revision": revision,
                "source": source_pin,
            },
        )
        self._book, self._date = book, observed
        item["received"] = True
        item["observed_date"] = observed
        item["receipt_evidence"] = {
            "actual_date": actual_date,
            "observed_date": observed_date,
            "observed_amount": observed_amount,
            "receipt_id": receipt_id,
            "revision": revision,
            "source_pin": source_pin,
        }

    def classify_ric(  # noqa: C901, PLR0912, PLR0913
        self,
        ident: str,
        available_date: str,
        payment_date: str,
        source_pin: str,
        *,
        character: str,
        classification_source: str,
        revision: str,
        classification: dict[str, Any] | None = None,
        sales: list[dict[str, Any]] | None = None,
    ) -> None:
        """Post a later synthetic RIC classification under the selected funding policy."""
        payment = self._check(
            payment_date,
            source_pin,
            settlement=self._terminal_pending and getattr(self, "_manifest_version", 0) >= 17,
        )
        available = _calendar(available_date)
        item = self._distributions.get(ident)
        if item is None or item["issuer"] != "ric" or not item["received"] or item["classified"]:
            raise ValueError("Missing, unobserved or classified RIC entitlement")
        if not (self._v26 or self._conservative_ric) or character not in (
            "unqualified",
            "qualified",
        ):
            raise ValueError("Unsupported RIC character or cash policy")
        if self._date is None or not (
            item["observed_date"] <= self._date <= payment and available <= payment
        ):
            raise ValueError("Unsupported classification chronology")
        if any(
            not isinstance(value, str) or not value.strip() or value.strip().casefold() == "unknown"
            for value in (classification_source, revision)
        ):
            raise ValueError("Classification source and revision are required")
        year = item["ex_date"].year
        book = self._staged(available)
        if (
            not _assessment_scope(book, year, getattr(self, "_manifest_version", 0))
            or (not self._v26 and book.unpaid_tax != 0)
            or (not self._c8_accounting and (book.cf_st or book.cf_lt))
        ):
            raise ValueError("A fully funded prior-year assessment is required")
        prior_adjustments = [
            index for index, event in enumerate(book.events) if event.kind == "tax_adjustment"
        ]
        recognized_adjustments = (
            getattr(self, "_manifest_version", 0) >= 24
            and _ric_adjustments_only(book, allow_wash=self._v26)
            or getattr(self, "_manifest_version", 0) >= 8
            and all(
                index > 0 and book.events[index - 1].kind == "ric_classification_observed"
                for index in prior_adjustments
            )
        )
        if (not self._c8_accounting and any(sale.realization.gain < 0 for sale in book._sales)) or (
            prior_adjustments and not recognized_adjustments
        ):
            raise ValueError("Losses and earlier amendments are unsupported")
        if self._v26:
            if not isinstance(classification, dict) or (
                character == "unqualified" and not _zero_eligible(classification)
            ):
                raise ValueError("Verified ordinary classification evidence is required")
            if sales != []:
                raise ValueError("v26 classification requires sales=[]; use settle_tax")
        elif (character == "qualified") != (classification is not None):
            raise ValueError("Qualified classification evidence is required")
        qualified, revision_date = 0.0, max(item["observed_date"], available)
        if classification is not None:
            if not isinstance(classification, dict):
                raise ValueError("Invalid classification evidence")
            if (
                classification.get("available") != available_date
                or classification.get("source") != classification_source
                or classification.get("revision") != revision
            ):
                raise ValueError("Conflicting classification evidence")
            qualified, revision_date = _qualified_ric(
                book,
                item,
                classification,
                item["observed_date"],
                payment,
                allow_splits=self._c8_accounting,
                ordinary_shortcut=self._v26,
            )
        if not self._v26 and revision_date < self._date:
            raise ValueError("Classification predates the last account action")
        if sales is not None and not isinstance(sales, list):
            raise ValueError("Funding sales must be a list")
        book._income.append(
            (pd.Timestamp(date(year, 12, 31)), "unqualified_dividend", item["amount"] - qualified)
        )
        if classification is not None:
            book._income.append((pd.Timestamp(date(year, 12, 31)), "qualified_dividend", qualified))
        _check_tax_totals(book)
        book._append(
            "ric_classification_observed",
            pd.Timestamp(revision_date),
            {
                "id": ident,
                "amount": item["amount"],
                "tax_year": year,
                "character": character,
                "source": classification_source,
                "revision": revision,
                **(
                    {
                        "qualified_amount": qualified,
                        "unqualified_amount": item["amount"] - qualified,
                        "classification": classification,
                    }
                    if classification is not None
                    else {}
                ),
            },
        )
        book._refresh_assessments(pd.Timestamp(revision_date))
        if not self._v26:
            _fund_classification(
                book,
                sales or [],
                revision_date,
                payment,
                strict_cost=getattr(self, "_manifest_version", 11) >= 11,
            )
        _check_tax_totals(book)
        self._book, self._date = book, payment
        item["classified"] = True

    def settle_ric(  # noqa: PLR0913
        self,
        ident: str,
        actual_date: str,
        observed_date: str,
        payment_date: str,
        source_pin: str,
        *,
        observed_amount: float,
        as_of: str,
        classification: dict[str, Any] | None = None,
    ) -> None:
        """Atomically book an evidenced synthetic January RIC payment and revision."""
        if self._closed or source_pin != self._source_pin:
            raise ValueError("Closed account or mismatched source pin")
        item = self._distributions.get(ident)
        if item is None or item["issuer"] != "ric" or item["received"]:
            raise ValueError("Missing or settled RIC entitlement")
        actual, observed, payment, cutoff = map(
            _calendar, (actual_date, observed_date, payment_date, as_of)
        )
        year = item["ex_date"].year
        if not (
            item["earliest_cash"] <= actual <= observed <= payment <= cutoff
            and actual.year == year + 1
            and actual.month == 1
            and cutoff.year == year + 1
            and self._date is not None
            and self._date < item["earliest_cash"]
            and self._date <= actual
        ):
            raise ValueError("Unsupported RIC settlement chronology")
        _match_receipt(observed_amount, item["amount"])
        if any(
            other is not item and not other["classified"] for other in self._distributions.values()
        ):
            raise ValueError("Other unsettled distributions are unsupported")
        book = self._staged(actual)
        if set(book._assessments) != {year} or book.unpaid_tax != 0 or book.cf_st or book.cf_lt:
            raise ValueError("A fully funded prior-year assessment is required")
        if any(sale.realization.gain < 0 for sale in book._sales) or any(
            event.kind == "tax_adjustment" for event in book.events
        ):
            raise ValueError("Losses and earlier amendments are unsupported")
        qualified, revision = (0.0, observed)
        if classification is not None:
            qualified, revision = _qualified_ric(book, item, classification, observed, payment)
        book.cash += item["amount"]
        if not math.isfinite(book.cash):
            raise ValueError("Nonfinite dividend cash")
        receipt = {"id": ident, "amount": item["amount"]}
        if classification is not None:
            receipt["observed_date"] = observed_date
        book._append("distribution_receipt", pd.Timestamp(actual), receipt)
        book._income.append(
            (pd.Timestamp(date(year, 12, 31)), "unqualified_dividend", item["amount"] - qualified)
        )
        if classification is not None:
            book._income.append((pd.Timestamp(date(year, 12, 31)), "qualified_dividend", qualified))
        _check_tax_totals(book)
        details = {
            "id": ident,
            "character": "unqualified" if classification is None else "mixed",
            "amount": item["amount"],
            "tax_year": year,
            "actual_date": actual_date,
            "observed_amount": observed_amount,
        }
        if classification is not None:
            details.update(
                {
                    "qualified_amount": qualified,
                    "unqualified_amount": item["amount"] - qualified,
                    "classification": classification,
                }
            )
        book._append("distribution_classification", pd.Timestamp(revision), details)
        book._refresh_assessments(pd.Timestamp(revision))
        due = book.unpaid_tax
        if not math.isfinite(due):
            raise ValueError("Nonfinite RIC tax adjustment")
        book.pay_tax(due, pd.Timestamp(payment))
        _check_tax_totals(book)
        self._book, self._date = book, cutoff
        item["received"] = item["classified"] = True

    def classify(
        self,
        ident: str,
        character: str,
        day: str,
        source_pin: str,
        *,
        classification: dict[str, Any] | None = None,
    ) -> None:
        """Record later dividend character without crediting cash again."""
        parsed = self._check(day, source_pin, settlement=True)
        item = self._distributions.get(ident)
        if item is None or not item["received"] or item["classified"]:
            raise ValueError("Dividend receipt is missing or already classified")
        if item["issuer"] == "ric":
            raise ValueError("RIC requires prior-year classification")
        if (
            getattr(self, "_manifest_version", 0) >= 21
            and item["pay_date"].year in self._book._assessments
        ):
            raise ValueError("An assessed year requires a tax revision")
        qualified = 0.0
        book = self._staged(parsed)
        verify_ordinary = self._v26 and item["issuer"] == "ric_in_year"
        if verify_ordinary and (
            not isinstance(classification, dict)
            or (
                character != "qualified"
                and not (character == "unqualified" and _zero_eligible(classification))
            )
        ):
            raise ValueError("Verified ordinary classification evidence is required")
        if verify_ordinary or (
            character == "qualified" and getattr(self, "_manifest_version", 0) >= 20
        ):
            qualified, _ = _qualified_ric(
                book,
                item,
                classification,
                item.get("observed_date", item["pay_date"]),
                parsed,
                allow_splits=self._c8_accounting,
                ordinary_shortcut=self._v26,
            )
        elif character != "unqualified" or classification is not None:
            raise ValueError("Unsupported dividend character or classification")
        book._income.append(
            (pd.Timestamp(item["pay_date"]), "unqualified_dividend", item["amount"] - qualified)
        )
        if character == "qualified" or verify_ordinary:
            book._income.append((pd.Timestamp(item["pay_date"]), "qualified_dividend", qualified))
        _check_tax_totals(book)
        book._append(
            "distribution_classification",
            pd.Timestamp(parsed),
            {
                "id": ident,
                "character": character,
                "amount": item["amount"],
                "tax_year": item["pay_date"].year,
                **(
                    {"qualified_amount": qualified, "classification": classification}
                    if classification is not None
                    else {}
                ),
            },
        )
        self._book, self._date = book, parsed
        item["classified"] = True

    def classify_in_year_ric(  # noqa: C901
        self,
        ident: str,
        classification: dict[str, Any],
        payment_date: str,
        source_pin: str,
        sales: list[dict[str, Any]],
    ) -> None:
        """Revise a provisional prior year after in-year RIC classification."""
        payment = self._check(
            payment_date,
            source_pin,
            settlement=self._terminal_pending and getattr(self, "_manifest_version", 0) >= 23,
        )
        item = self._distributions.get(ident)
        if (
            item is None
            or item["issuer"] != "ric_in_year"
            or not item["received"]
            or item["classified"]
        ):
            raise ValueError("Missing or already classified in-year RIC")
        year = item["pay_date"].year
        if (payment.year <= year if self._v26 else payment.year != year + 1) or not isinstance(
            sales, list
        ):
            raise ValueError("Invalid classification payment year or funding sales")
        if self._v26 and sales:
            raise ValueError("v26 classification requires sales=[]; use settle_tax")
        book = self._staged(payment)
        if (
            not _assessment_scope(book, year, getattr(self, "_manifest_version", 0))
            or (not self._v26 and book.unpaid_tax != 0)
            or (not self._c8_accounting and (book.cf_st or book.cf_lt))
        ):
            raise ValueError("A fully funded provisional prior-year assessment is required")
        if (not self._c8_accounting and any(sale.realization.gain < 0 for sale in book._sales)) or (
            any(event.kind == "tax_adjustment" for event in book.events)
            and not (
                getattr(self, "_manifest_version", 0) >= 24
                and _ric_adjustments_only(book, allow_wash=self._v26)
            )
        ):
            raise ValueError("Losses and earlier amendments are unsupported")
        qualified, revision = _qualified_ric(
            book,
            item,
            classification,
            item.get("observed_date", item["pay_date"]),
            payment,
            allow_splits=self._c8_accounting,
            ordinary_shortcut=self._v26,
        )
        if self._date is None or (not self._v26 and revision < self._date):
            raise ValueError("Classification predates the last account action")
        book._income.extend(
            [
                (
                    pd.Timestamp(item["pay_date"]),
                    "unqualified_dividend",
                    item["amount"] - qualified,
                ),
                (pd.Timestamp(item["pay_date"]), "qualified_dividend", qualified),
            ]
        )
        _check_tax_totals(book)
        book._append(
            "in_year_ric_classification",
            pd.Timestamp(revision),
            {
                "id": ident,
                "qualified_amount": qualified,
                "unqualified_amount": item["amount"] - qualified,
                "tax_year": year,
                "classification": classification,
            },
        )
        book._refresh_assessments(pd.Timestamp(revision))
        if not self._v26:
            _fund_classification(book, sales, revision, payment, strict_cost=True)
        _check_tax_totals(book)
        self._book, self._date = book, payment
        item["classified"] = True

    def mark(
        self, prices: dict[str, float], day: str, source_pin: str, *, price_basis: str = "raw"
    ) -> float:
        """Value cash, current shares and unpaid receivables using attested raw prices."""
        self._check(day, source_pin)
        symbols = {lot.symbol for lot in self._book._lots}
        if price_basis != "raw" or not isinstance(prices, dict) or set(prices) != symbols:
            raise ValueError("Complete raw price marks are required")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in prices.values()
        ):
            raise ValueError("Invalid raw price mark")
        total = (
            self._book.cash
            + sum(lot.qty * prices[lot.symbol] for lot in self._book._lots)
            + sum(item["amount"] for item in self._distributions.values() if not item["received"])
        )
        if not math.isfinite(total):
            raise ValueError("Nonfinite account value")
        return total

    def fill(
        self,
        side: str,
        symbol: str,
        qty: float,
        price: float,
        day: str,
        source_pin: str,
        *,
        cost: float | None = None,
    ) -> Any:
        """Stage a same-year synthetic trade and retain its realized lot identity."""
        parsed = self._check(day, source_pin)
        if isinstance(qty, bool) or isinstance(price, bool):
            raise ValueError("Quantity and price must be numeric, not boolean")
        if (
            side not in ("buy", "sell")
            or not isinstance(symbol, str)
            or not re.fullmatch(r"[A-Z0-9-]+", symbol)
        ):
            raise ValueError("Unsupported side or noncanonical symbol")
        if self._c8_accounting and cost is None:
            raise ValueError("An explicit execution cost is required")
        book = self._staged(parsed)
        actual_price = price
        if cost is not None:
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in (qty, price, cost)
            ) or (
                qty <= 0
                or price < 0
                or cost < 0
                or not math.isfinite(qty * price)
                or (side == "sell" and cost > qty * price)
            ):
                raise ValueError("Invalid execution cost")
            actual_price = (qty * price + (cost if side == "buy" else -cost)) / qty
            if not math.isfinite(actual_price):
                raise ValueError("Invalid costed price")
            if getattr(self, "_manifest_version", 10) >= 10:
                _check_cost_precision(qty, price, cost, actual_price, side)
        cash_before = book.cash
        result = getattr(book, side)(symbol, qty, actual_price, pd.Timestamp(parsed))
        if cost is not None:
            if getattr(self, "_manifest_version", 10) >= 10:
                _check_cost_cash(cash_before, book.cash, qty, price, cost, side)
            book._append(
                "execution_cost",
                pd.Timestamp(parsed),
                {"side": side, "symbol": symbol, "qty": qty, "gross": qty * price, "cost": cost},
            )
        if side == "sell" and sum(item.qty for item in result) != qty:
            raise ValueError("Sale underfill is unsupported")
        _check_share_totals(book)
        _check_tax_totals(book)
        if (
            not math.isfinite(book.cash)
            or any(
                not math.isfinite(value)
                for lot in book._lots
                for value in (lot.qty, lot.per_share, lot.qty * lot.per_share)
            )
            or any(
                not math.isfinite(value)
                for sale in book._sales
                for value in (
                    sale.realization.qty,
                    sale.realization.proceeds,
                    sale.realization.basis,
                    sale.realization.gain,
                    sale.disallowed,
                    sale.matched_qty,
                    sale.remaining,
                )
            )
        ):
            raise ValueError("Fill would produce nonfinite account state")
        self._book, self._date = book, parsed
        return result

    def split(self, symbol: str, ratio: float, day: str, source_pin: str) -> None:
        """Stage a split when its share units are unambiguous."""
        parsed = self._check(day, source_pin)
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
            raise ValueError("Invalid split symbol")
        if any(
            item["symbol"] == symbol and item["ex_date"] == parsed
            for item in self._distributions.values()
        ):
            raise ValueError("Same-day split and dividend are unsupported")
        if self._v26 and any(
            event.kind == "split"
            and event.date.date() == parsed
            and event.payload["symbol"] == symbol
            for event in self._book.events
        ):
            raise ValueError("Duplicate split for symbol and session")
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            raise ValueError("Invalid split ratio")
        book = self._staged(parsed)
        book.split(symbol, ratio, pd.Timestamp(parsed))
        _check_share_totals(book)
        if self._v26 and any(
            lot.symbol == symbol and not float(lot.qty).is_integer() for lot in book._lots
        ):
            raise ValueError("A split producing fractional shares is unsupported")
        if any(lot.qty <= 0 for lot in book._lots):
            raise ValueError("Split would underflow a holding")
        if any(
            old.per_share > 0 and new.per_share == 0
            for old, new in zip(self._book._lots, book._lots, strict=True)
        ):
            raise ValueError("Split would underflow per-share basis")
        if any(
            old.remaining > 0 and new.remaining == 0
            for old, new in zip(self._book._sales, book._sales, strict=True)
        ):
            raise ValueError("Split would underflow an unresolved sale")
        if any(
            not math.isfinite(value)
            for lot in book._lots
            for value in (lot.qty, lot.per_share, lot.qty * lot.per_share)
        ) or any(not math.isfinite(sale.remaining) for sale in book._sales):
            raise ValueError("Split would produce nonfinite account state")
        self._book, self._date = book, parsed

    def interest(self, amount: float, day: str, source_pin: str) -> None:
        """Credit synthetic interest on its taxable and available date."""
        parsed = self._check(day, source_pin)
        if isinstance(amount, bool):
            raise ValueError("Interest must not be boolean")
        book = self._staged(parsed)
        book.interest(amount, pd.Timestamp(parsed))
        _check_tax_totals(book)
        total = sum(
            value
            for when, kind, value in book._income
            if kind == "interest" and when.year == parsed.year
        )
        if not math.isfinite(book.cash) or not math.isfinite(total):
            raise ValueError("Interest would produce nonfinite account state")
        self._book, self._date = book, parsed

    def close_and_fund(  # noqa: PLR0912
        self, year: int, payment_date: str, source_pin: str, sales: list[dict[str, Any]]
    ) -> dict[str, float]:
        """Close a modeled year, stage costed gain-only sales and pay its tax."""
        if self._v26:
            raise ValueError("v26 requires assess_year and settle_tax")
        if type(year) is not int or not 1 <= year <= 9998:
            raise ValueError("Invalid close year")
        self._check(
            f"{year:04d}-12-31",
            source_pin,
            settlement=self._terminal_pending and getattr(self, "_manifest_version", 0) >= 17,
        )
        try:
            payment = date.fromisoformat(payment_date)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid payment date") from error
        if payment.isoformat() != payment_date or payment.year != year + 1:
            raise ValueError("Payment must be in the following year")
        if any(
            not item["classified"]
            and not (
                getattr(self, "_manifest_version", 0) >= 21
                and item["issuer"] == "ric_in_year"
                and item["received"]
                and item["pay_date"].year == year
            )
            and not (
                item["issuer"] in ("non_ric_non_reit", "ric")
                and not item["received"]
                and item["pay_date"].year == year + 1
                and item["earliest_cash"] > payment
            )
            for item in self._distributions.values()
        ):
            raise ValueError("Outstanding distribution classification or receipt")
        if not isinstance(sales, list):
            raise ValueError("Funding sales must be a list")
        close = pd.Timestamp(date(year, 12, 31))
        book = self._staged(close.date())
        if not (self._c8_accounting and self._terminal_pending) and any(
            sale.realization.gain < 0
            and sale.remaining > REL_TOL * sale.realization.qty
            and close - sale.realization.date <= WASH_WINDOW
            for sale in book._sales
        ):
            raise ValueError("Unresolved wash window")
        tax = book.year_end(year, close)
        for ident, item in self._distributions.items():
            if item["issuer"] == "ric" and not item["received"]:
                book._append(
                    "ric_provisional",
                    close,
                    {"id": ident, "year": year, "policy": "exclude_pending_receipt"},
                )
        if getattr(self, "_manifest_version", 0) >= 21:
            for ident, item in self._distributions.items():
                if item["issuer"] == "ric_in_year" and item["received"] and not item["classified"]:
                    book._append("in_year_dividend_provisional", close, {"id": ident, "year": year})
        _check_tax_totals(book)
        if not self._c8_accounting and (book.cf_st or book.cf_lt):
            raise ValueError("Loss carry is unsupported")
        previous = date(year + 1, 1, 1)
        for sale in sales:
            previous = _fund_sale(
                book,
                sale,
                previous,
                payment,
                strict_cost=getattr(self, "_manifest_version", 11) >= 11,
            )
        book.pay_tax(tax, pd.Timestamp(payment))
        _check_tax_totals(book)
        self._book, self._date = book, payment
        return {"tax": tax, "cash": book.cash}

    def assess_year(self, year: int, day: str, source_pin: str) -> dict[str, float]:
        """Assess December 31 tax while leaving pending dividends and washes open."""
        if not self._v26:
            raise ValueError("Annual assessment requires manifest version 26")
        parsed = self._check(day, source_pin, settlement=True)
        if type(year) is not int or parsed != date(parsed.year, 12, 31) or parsed.year != year:
            raise ValueError("Assessment must be on December 31 of the modeled year")
        if year in self._book._assessments:
            raise ValueError("The tax year is already assessed")
        book = self._staged(parsed)
        timestamp = pd.Timestamp(parsed)
        tax = book.year_end(year, timestamp)
        _check_tax_totals(book)
        book._append(
            "year_end_provisional",
            timestamp,
            {
                "year": year,
                "pending_distributions": sorted(
                    ident for ident, item in self._distributions.items() if not item["classified"]
                ),
                "open_wash_windows": any(
                    sale.realization.gain < 0
                    and sale.remaining > REL_TOL * sale.realization.qty
                    and timestamp - sale.realization.date <= WASH_WINDOW
                    for sale in book._sales
                ),
            },
        )
        self._book, self._date = book, parsed
        return {"tax": tax, "cash": book.cash}

    def settle_tax(
        self, day: str, source_pin: str, sales: list[dict[str, Any]]
    ) -> dict[str, float]:
        """Sell the frozen funding shares and pay the full assessed balance atomically."""
        if not self._v26:
            raise ValueError("Tax settlement requires manifest version 26")
        parsed = self._check(day, source_pin, settlement=True)
        if not isinstance(sales, list):
            raise ValueError("Funding sales must be a list")
        if self._book.unpaid_tax <= PAYMENT_TOLERANCE:
            raise ValueError("Assessed tax must be unpaid")
        if any(
            event.date.date() == parsed
            and event.kind in ("buy", "sell", "tax_assessment", "tax_payment")
            for event in self._book.events
        ):
            raise ValueError("Tax settlement must precede the session's fills and close")
        book = self._staged(parsed)
        for sale in sales:
            _fund_sale(book, sale, parsed, parsed, strict_cost=True, allow_loss=True)
        tax = book.unpaid_tax
        book.pay_tax(tax, pd.Timestamp(parsed))
        _check_tax_totals(book)
        if not math.isfinite(book.cash) or book.unpaid_tax > PAYMENT_TOLERANCE:
            raise ValueError("Tax settlement must leave finite cash and no unpaid tax")
        self._book, self._date = book, parsed
        return {"tax": tax, "cash": book.cash}

    def close_year(self, year: int, day: str, source_pin: str) -> dict[str, float]:
        """Assess and pay the final year once all positions and wash windows close."""
        parsed = self._check(day, source_pin)
        if any(not item["classified"] for item in self._distributions.values()):
            raise ValueError("Outstanding distribution classification or receipt")
        if type(year) is not int or parsed != date(parsed.year, 12, 31) or parsed.year != year:
            raise ValueError("Close must be on December 31 of the modeled year")
        book = self._staged(parsed)
        if book._lots:
            raise ValueError("Liquidate every lot before final close")
        if not self._c8_accounting and any(
            sale.realization.gain < 0
            and sale.remaining > REL_TOL * sale.realization.qty
            and pd.Timestamp(parsed) - sale.realization.date <= WASH_WINDOW
            for sale in book._sales
        ):
            raise ValueError("Unresolved wash window")
        tax = book.year_end(year, pd.Timestamp(parsed))
        _check_tax_totals(book)
        if not self._c8_accounting and (book.cf_st or book.cf_lt):
            raise ValueError("Loss carry is unsupported")
        if self._v26:
            tax = book.unpaid_tax
        book.pay_tax(tax, pd.Timestamp(parsed))
        _check_tax_totals(book)
        self._book, self._date, self._closed = book, parsed, True
        return {"tax": tax, "cash": book.cash}

    def begin_terminal(
        self, prices: dict[str, float], day: str, source_pin: str, *, costs: dict[str, float]
    ) -> None:
        """Sell the portfolio and seal trading while ordinary receipts settle."""
        parsed = self._check(day, source_pin)
        if not self._v26 and (
            not self._distributions
            or any(
                not (
                    item["issuer"] != "ric"
                    and item["pay_date"].year == parsed.year
                    or getattr(self, "_manifest_version", 0) >= 17
                    and item["issuer"] == "ric"
                    and self._conservative_ric
                    and item["pay_date"].year == parsed.year + 1
                )
                for item in self._distributions.values()
                if not item["classified"]
            )
            or not any(not item["classified"] for item in self._distributions.values())
        ):
            raise ValueError("Only pending same-year ordinary distributions are supported")
        symbols = {lot.symbol for lot in self._book._lots}
        if (
            (not self._v26 and not symbols)
            or not isinstance(prices, dict)
            or set(prices) != symbols
        ):
            raise ValueError("Complete terminal prices are required")
        if not isinstance(costs, dict) or set(costs) != symbols:
            raise ValueError("Complete terminal costs are required")
        book = self._staged(parsed)
        if not self._c8_accounting and any(sale.realization.gain < 0 for sale in book._sales):
            raise ValueError("Terminal loss history is unsupported")
        for symbol in sorted(symbols):
            quantity = sum(lot.qty for lot in book._lots if lot.symbol == symbol)
            price, cost = prices[symbol], costs[symbol]
            if (
                any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in (price, cost)
                )
                or price < 0
                or cost < 0
                or cost > quantity * price
            ):
                raise ValueError("Invalid terminal execution cost")
            actual_price = (quantity * price - cost) / quantity
            _check_cost_precision(quantity, price, cost, actual_price, "sell")
            before = book.cash
            sales = book.sell(symbol, quantity, actual_price, pd.Timestamp(parsed))
            if sum(sale.qty for sale in sales) != quantity or (
                not self._c8_accounting and any(sale.gain < 0 for sale in sales)
            ):
                raise ValueError("Terminal underfill or loss is unsupported")
            _check_cost_cash(before, book.cash, quantity, price, cost, "sell")
            book._append(
                "execution_cost",
                pd.Timestamp(parsed),
                {
                    "side": "sell",
                    "symbol": symbol,
                    "qty": quantity,
                    "gross": quantity * price,
                    "cost": cost,
                },
            )
        _check_tax_totals(book)
        book._append("terminal_sale_pending", pd.Timestamp(parsed), {"source": source_pin})
        self._book, self._date, self._terminal_pending = book, parsed, True
        self._terminal_sale_date = parsed

    def terminal_liquidate(  # noqa: C901, PLR0912
        self,
        prices: dict[str, float],
        day: str,
        source_pin: str,
        *,
        costs: dict[str, float] | None = None,
    ) -> float:
        """Sell all positions, assess and pay tax atomically, then seal the book."""
        parsed = self._check(day, source_pin, settlement=True)
        if any(not item["classified"] for item in self._distributions.values()):
            raise ValueError("Outstanding distribution classification or receipt")
        symbols = {lot.symbol for lot in self._book._lots}
        if not isinstance(prices, dict) or set(prices) != symbols:
            raise ValueError("Complete terminal prices are required")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in prices.values()
        ):
            raise ValueError("Invalid terminal prices")
        if (self._c8_accounting or costs is not None) and (
            not isinstance(costs, dict) or set(costs) != symbols
        ):
            raise ValueError("Complete terminal costs are required")
        book = self._staged(parsed)
        if not self._c8_accounting and any(
            sale.realization.gain < 0
            and sale.remaining > REL_TOL * sale.realization.qty
            and pd.Timestamp(parsed) - sale.realization.date <= WASH_WINDOW
            for sale in book._sales
        ):
            raise ValueError("Unresolved wash window")
        terminal_sales = []
        for symbol in sorted(symbols):
            quantity = sum(lot.qty for lot in book._lots if lot.symbol == symbol)
            price = prices[symbol]
            if costs is not None:
                cost = costs[symbol]
                gross = quantity * price
                if (
                    isinstance(cost, bool)
                    or not isinstance(cost, (int, float))
                    or not math.isfinite(cost)
                    or not math.isfinite(gross)
                    or cost < 0
                    or cost > gross
                ):
                    raise ValueError("Invalid terminal execution cost")
                price = (gross - cost) / quantity
                if getattr(self, "_manifest_version", 10) >= 10:
                    _check_cost_precision(quantity, prices[symbol], cost, price, "sell")
            cash_before = book.cash
            sales = book.sell(symbol, quantity, price, pd.Timestamp(parsed))
            if costs is not None:
                if getattr(self, "_manifest_version", 10) >= 10:
                    _check_cost_cash(cash_before, book.cash, quantity, prices[symbol], cost, "sell")
                book._append(
                    "execution_cost",
                    pd.Timestamp(parsed),
                    {
                        "side": "sell",
                        "symbol": symbol,
                        "qty": quantity,
                        "gross": gross,
                        "cost": cost,
                    },
                )
            if sum(sale.qty for sale in sales) != quantity:
                raise ValueError("Terminal sale underfill is unsupported")
            terminal_sales.extend(sales)
        _check_tax_totals(book)
        book.year_end(parsed.year, pd.Timestamp(parsed))
        _check_tax_totals(book)
        book.pay_tax(book.unpaid_tax, pd.Timestamp(parsed))
        if not self._c8_accounting and (
            any(sale.gain < 0 for sale in terminal_sales) or book.cf_st or book.cf_lt
        ):
            raise ValueError("Terminal losses and carry are unsupported")
        if not math.isfinite(book.cash):
            raise ValueError("Nonfinite terminal cash")
        if self._v26 and book.unpaid_tax > PAYMENT_TOLERANCE:
            raise ValueError("Terminal liquidation left unpaid tax")
        self._book, self._date, self._closed = book, parsed, True
        if self._terminal_sale_date is None:
            self._terminal_sale_date = parsed
        return book.cash

    def snapshot(self) -> dict[str, Any]:
        """Return limited balances and event identity for rollback checks."""
        return {"cash": self._book.cash, "events": tuple(event.hash for event in self._book.events)}

    def audit_events(self) -> tuple[LedgerEvent, ...]:
        """Return immutable dated ledger events for reconciliation."""
        return self._book.events


class PairedWashResearchAccounting(ResearchAccounting):
    """Use the paired wash sensitivity selected by a C8 manifest."""

    _book_type = PairedWashTaxLotBook
