"""Model one isolated synthetic ordinary RIC assessment revision in cents."""

from dataclasses import dataclass

from ric_dividend_timeline import _date, timeline


def _source(value: str) -> bool:
    """Accept only explicitly synthetic, identifiable source labels."""
    return isinstance(value, str) and value.startswith("synthetic:") and bool(value[10:].strip())


def _tax(cents: int) -> int:
    """Calculate the illustrative 24 percent tax rounded half up to cents."""
    return (cents * 24 + 50) // 100


@dataclass(frozen=True)
class RevisionState:
    """Immutable point-in-time balances and evidence dates."""

    cash_cents: int
    assessed_cents: int
    paid_cents: int
    cash_date: str | None = None
    recognition_date: str | None = None
    known_date: str | None = None
    funding_gain_cents: int = 0
    payment_source: str | None = None
    sale_date: str | None = None
    sale_proceeds_cents: int = 0
    payment_date: str | None = None


class RicRevision:
    """Stage one ordinary-income receipt, flat-rate revision and full payment.

    This isolated model is not a position ledger, source verifier or comparison API.
    """

    def __init__(
        self,
        *,
        issuer: str,
        declaration: str,
        ex_date: str,
        record: str,
        scheduled: str,
        shares: int,
        cents_per_share: int,
        character: str,
        source: str,
        facts_available: str,
        ordinary_income_cents: int,
        assessed_cents: int,
        paid_cents: int,
        cash_cents: int,
    ) -> None:
        """Validate an already-paid flat-rate annual assessment and known facts."""
        values = (ordinary_income_cents, assessed_cents, paid_cents, cash_cents)
        if (
            any(type(value) is not int or value < 0 for value in values)
            or assessed_cents != _tax(ordinary_income_cents)
            or paid_cents != assessed_cents
        ):
            raise ValueError("Initial assessment must be exact and fully paid; refunds unsupported")
        if (
            character != "ordinary"
            or not _source(source)
            or not _date(declaration) <= _date(facts_available) <= _date(ex_date)
        ):
            raise ValueError("Unsupported character or source availability")
        self._facts = dict(
            issuer=issuer,
            declaration=declaration,
            ex_date=ex_date,
            record=record,
            scheduled=scheduled,
            shares=shares,
            cents_per_share=cents_per_share,
            character="unclassified",
            source=source,
        )
        timeline(**self._facts, as_of=ex_date, actual_payment=None, payment_observed=None)
        self._income = ordinary_income_cents
        self._state = RevisionState(cash_cents, assessed_cents, paid_cents)

    def snapshot(self) -> RevisionState:
        """Return a frozen state; no later evidence is present until settlement."""
        return self._state

    def settle(
        self,
        *,
        actual_payment: str,
        payment_observed: str,
        payment_source: str,
        as_of: str,
        payment_date: str,
        sale_date: str | None = None,
        sale_proceeds_cents: int | None = None,
        sale_gain_cents: int | None = None,
    ) -> None:
        """Atomically recognize, revise and fully fund after payment evidence exists."""
        current = self._state
        if current.known_date is not None or not _source(payment_source):
            raise ValueError("Duplicate settlement or unsupported payment source")
        observed, now, paid_on = map(_date, (payment_observed, as_of, payment_date))
        if sale_date is not None and (sale_proceeds_cents is None or sale_gain_cents is None):
            raise ValueError("Funding sale needs explicit proceeds and gain")
        if sale_date is None and (sale_proceeds_cents is not None or sale_gain_cents is not None):
            raise ValueError("Funding sale needs a date")
        if sale_date is None:
            sale_proceeds_cents = sale_gain_cents = 0
        if (
            not observed <= paid_on <= now
            or paid_on.year != _date(self._facts["declaration"]).year + 1
        ):
            raise ValueError("Settlement is unavailable or payment chronology is invalid")
        if (
            type(sale_proceeds_cents) is not int
            or sale_proceeds_cents < 0
            or type(sale_gain_cents) is not int
            or sale_gain_cents < 0
        ):
            raise ValueError("Only nonnegative integer funding proceeds and gains are supported")
        if sale_date is not None and (
            not observed < _date(sale_date) < paid_on or _date(sale_date).year != paid_on.year
        ):
            raise ValueError("Ambiguous funding sale chronology")
        if sale_gain_cents > sale_proceeds_cents:
            raise ValueError("Funding gain exceeds proceeds")
        result = timeline(
            **self._facts,
            as_of=payment_observed,
            actual_payment=actual_payment,
            payment_observed=payment_observed,
        )
        amount = result["cash_cents"]
        if type(amount) is not int or result["recognized_date"] is None:
            raise ValueError("Payment evidence does not establish recognition")
        revised = _tax(self._income + amount)
        due = revised - current.paid_cents
        available = current.cash_cents + amount + sale_proceeds_cents
        if due < 0 or due > available:
            raise ValueError("Refund or insufficient funding is unsupported")
        self._state = RevisionState(
            cash_cents=available - due,
            assessed_cents=revised,
            paid_cents=revised,
            cash_date=actual_payment,
            recognition_date=result["recognized_date"],
            known_date=payment_observed,
            funding_gain_cents=sale_gain_cents,
            payment_source=payment_source,
            sale_date=sale_date,
            sale_proceeds_cents=sale_proceeds_cents,
            payment_date=payment_date,
        )
