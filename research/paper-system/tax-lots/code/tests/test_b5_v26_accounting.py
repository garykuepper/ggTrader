"""Reconcile v26 journal accounting against the precommitted B5 hand cases."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.research_accounting_caller import DurableCaller

pytestmark = pytest.mark.study
PIN = "b5-v26-hand-cases"
DEC_END = "2026-12-31"
JAN_OPEN = "2027-01-04"


def _usd(expected: float) -> Any:
    return pytest.approx(expected, abs=1e-9, rel=0)


def _command(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"kind": kind, "inputs": {"source_pin": PIN, **inputs}}


def _lot(ident: str, symbol: str, qty: int, basis: float, day: str) -> dict[str, Any]:
    return {"id": ident, "symbol": symbol, "qty": qty, "basis": basis, "date": day}


def _caller(
    root: Path, cash: float, start: str, *lots: dict[str, Any], explicit_wash: bool = False
) -> DurableCaller:
    opening = {
        "kind": "lots",
        "cash": cash,
        "source_pin": PIN,
        "start": start,
        "lots": list(lots),
        "complete_opening": True,
        "no_prior_tax_or_pending_wash": True,
        "no_prior_wash_adjustments": True,
        "tax_rates": {"st_rate": 0.37, "lt_rate": 0.20},
    }
    manifest = {"version": 26, "events": [], "cost_required": True, "dynamic_actions": True}
    if explicit_wash:
        manifest["wash_scope"] = "same_symbol"
    return DurableCaller.create(
        root / "caller.json", root / "journal.json", journal, opening, manifest
    )


def _session(
    caller: DurableCaller, day: str, *commands: dict[str, Any], kind: str = "etf_session"
) -> dict[str, Any]:
    """Submit journal commands as the fixture's already-verified adapter output."""
    commands = [dict(command, inputs=dict(command["inputs"])) for command in commands]
    bindings = []
    for command in commands:
        inputs = command["inputs"]
        binding = inputs.pop("_binding", None)
        bindings.append({"event_id": inputs["ident"], **binding} if binding is not None else None)
    return caller.transact(
        f"fixture-session:{day}",
        {
            "kind": kind,
            "inputs": {
                "day": day,
                "decision_at": f"{day}T20:30:00-05:00",
                "ledger_pin": {"fixture": PIN},
                "commands": commands,
                "settlements": bindings,
            },
        },
        preflight=journal.validate_c8_session,
    )


def _trade(side: str, symbol: str, qty: int, price: float, day: str, cost: float) -> dict[str, Any]:
    return _command("fill", side=side, symbol=symbol, qty=qty, price=price, day=day, cost=cost)


def _mark(day: str, **prices: float) -> dict[str, Any]:
    return _command("mark", day=day, prices=prices)


def _annual(day: str = DEC_END) -> dict[str, Any]:
    return _command("assess_year", day=day, year=int(day[:4]))


def _settle(day: str, *sales: dict[str, Any]) -> dict[str, Any]:
    return _command("settle_tax", day=day, sales=list(sales))


def _entitle(
    ident: str, symbol: str, day: str, pay: str, per_share: float, **facts: Any
) -> dict[str, Any]:
    return _command(
        "entitle",
        ident=ident,
        symbol=symbol,
        per_share=per_share,
        ex_date=day,
        pay_date=pay,
        **{"issuer": "ric_in_year", "economic_id": ident, **facts},
    )


def _receive(
    ident: str, symbol: str, pay: str, *, observed: str | None = None, receipt_id: str | None = None
) -> dict[str, Any]:
    return _command(
        "receive",
        ident=ident,
        day=pay,
        **({"observed_date": observed} if observed is not None else {}),
        _binding={"instrument": symbol, "receipt_id": receipt_id or f"{ident}-receipt"},
    )


def _classify(
    ident: str,
    symbol: str,
    day: str,
    *,
    available: str | None = None,
    year: int = 2026,
    fraction: float = 0,
    holding: bool = False,
    january_receipt: bool = False,
    current_year: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    facts = {
        "eligible_fraction": fraction,
        "available": available or day,
        "source": "state_street",
        "revision": f"{ident}-character",
        "ordinary": True,
        "complete_holding_history": holding,
        "no_diminished_risk": holding,
        **extra,
    }
    fields = {}
    if january_receipt:
        fields = {
            "available_date": facts["available"],
            "character": "qualified",
            "classification_source": facts["source"],
            "revision": facts["revision"],
        }
    if current_year:
        return _command(
            "classify",
            ident=ident,
            day=day,
            character="qualified",
            classification=facts,
            _binding={"instrument": symbol, "tax_year": year},
        )
    return _command(
        "classify_ric" if january_receipt else "classify_in_year_ric",
        ident=ident,
        payment_date=day,
        classification=facts,
        sales=[],
        _binding={"instrument": symbol, "tax_year": year},
        **fields,
    )


def _audit(day: str) -> dict[str, Any]:
    return _command("audit", day=day)


def _events(state: dict[str, Any], kind: str, day: str | None = None) -> list[dict[str, Any]]:
    return [
        row["payload"]
        for row in state["audit"]
        if row["kind"] == kind and (day is None or row["date"] == day)
    ]


def _assert_amounts(row: dict[str, Any], **amounts: float) -> None:
    for key, expected in amounts.items():
        assert row[key] == _usd(expected), key


def _assert_order(state: dict[str, Any], day: str, kinds: Sequence[str]) -> None:
    actual = iter(row["kind"] for row in state["audit"] if row["date"] == day)
    for kind in kinds:
        assert kind in actual, kind


def _assert_terminal(state: dict[str, Any], scored: float, settled: float) -> None:
    assert state["scoring_mark"]["value"] == _usd(scored)
    _assert_amounts(state, cash=settled, settled_terminal_cash=settled, unpaid_tax=0)
    assert state["terminal_pending"] is False


def test_v26_rejects_bare_entitle_or_split_outside_session_bundle(tmp_path: Path) -> None:
    caller = _caller(tmp_path, 0, "2026-12-01", _lot("one", "BIL", 1, 100, "2025-10-01"))
    day = "2026-12-03"
    before = caller.read()
    first = _entitle("one-event", "BIL", day, "2026-12-07", 2)
    split = _command("split", symbol="BIL", ratio=2, day=day)
    for command in (first, split):
        with pytest.raises(ValueError, match="session"):
            journal.transact(
                tmp_path / "journal.json", f"bare-{command['kind']}", command, before["head"]
            )
        assert caller.read() == before

    second = _entitle("distinct-event", "BIL", day, "2026-12-07", 3)
    invalid = (
        (first, first),
        (first, _entitle("conflict", "BIL", day, "2026-12-07", 3, economic_id="one-event")),
    )
    for commands in invalid:
        with pytest.raises(ValueError):
            _session(caller, day, *commands)
        assert caller.read() == before
    state = _session(caller, day, first, second, _mark(day, BIL=100), kind="c8_session")
    assert state["mark"]["gross_value"] == _usd(105)
    pay = "2026-12-07"
    with pytest.raises(ValueError, match="Duplicate"):
        _session(
            caller,
            pay,
            _receive("one-event", "BIL", pay, receipt_id="shared"),
            _receive("distinct-event", "BIL", pay, receipt_id="shared"),
        )
    assert caller.read() == state
    split_day = "2026-12-08"
    split = _command("split", symbol="BIL", ratio=0.5, day=split_day)
    with pytest.raises(ValueError, match="fractional"):
        _session(caller, split_day, split)
    assert caller.read() == state
    split = _command("split", symbol="BIL", ratio=2, day=split_day)
    with pytest.raises(ValueError, match="Duplicate"):
        _session(caller, split_day, split, split)
    assert caller.read() == state


def test_v26_jan_4_simultaneous_entitle_split_morning_ric_and_settle_tax(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        0,
        "2026-12-22",
        _lot("spy", "SPY", 3, 80, "2026-12-01"),
        _lot("bil", "BIL", 2, 80, "2025-10-01"),
        explicit_wash=True,
    )
    day = "2026-12-23"
    state = _session(
        caller,
        day,
        _command("enable_conservative_ric", day=day),
        _trade("sell", "SPY", 1, 100, day, 0.099975),
        _audit(day),
    )
    _assert_amounts(state, cash=99.900025)
    _assert_amounts(_events(state, "sell", day)[0], proceeds=99.900025, basis=80, gain=19.900025)
    ex_date = "2026-12-24"
    _session(
        caller,
        ex_date,
        _entitle(
            "a-dec",
            "SPY",
            ex_date,
            JAN_OPEN,
            5,
            issuer="ric",
            ric_facts={
                "declaration": "2026-12-18",
                "record": ex_date,
                "known_date": "2026-12-18",
                "earliest_cash_date": JAN_OPEN,
            },
        ),
    )
    closed = _session(caller, DEC_END, _annual(), _mark(DEC_END, SPY=100, BIL=100), _audit(DEC_END))
    _assert_amounts(_events(closed, "tax_assessment", DEC_END)[0], amount=7.36300925)
    _assert_amounts(closed["mark"], gross_value=509.900025, value=502.53701575)
    day, pay = JAN_OPEN, "2027-02-01"
    sale = {"symbol": "BIL", "qty": 2, "price": 50, "cost": 0.099975, "date": day}
    character = _classify("a-dec", "SPY", day, january_receipt=True)
    del character["inputs"]["classification"]["complete_holding_history"]
    del character["inputs"]["classification"]["no_diminished_risk"]
    morning = (
        _entitle("a-jan", "SPY", day, pay, 2),
        _command("split", symbol="BIL", ratio=2, day=day),
        _command(
            "observe_ric",
            ident="a-dec",
            actual_date=day,
            observed_date=day,
            observed_amount=10,
            receipt_id="a-dec-receipt",
            revision="a-receipt",
            _binding={"instrument": "SPY", "receipt_id": "a-dec-receipt"},
        ),
        character,
    )
    for invalid_sale in ({**sale, "qty": 5}, {**sale, "date": "2027-01-05"}):
        with pytest.raises(ValueError):
            _session(caller, day, *morning, _settle(day, invalid_sale))
        assert caller.read() == closed
    state = _session(
        caller,
        day,
        *morning,
        _settle(day, sale),
        _trade("buy", "SPY", 1, 100, day, 0.100025),
        _mark(day, SPY=100, BIL=50),
        _command(
            "begin_terminal",
            day=day,
            prices={"SPY": 100, "BIL": 50},
            costs={"SPY": 0.299925, "BIL": 0.099975},
        ),
        _audit(day),
    )
    _assert_order(
        state,
        day,
        (
            "distribution_entitlement",
            "split",
            "ric_receipt_observed",
            "ric_classification_observed",
            "tax_adjustment",
            "funding_cost",
            "tax_payment",
            "buy",
            "terminal_sale_pending",
        ),
    )
    assert _events(state, "distribution_entitlement", day)[0]["qty"] == 2
    _assert_amounts(_events(state, "distribution_entitlement", day)[0], amount=4)
    _assert_amounts(_events(state, "ric_receipt_observed", day)[0], amount=10)
    _assert_amounts(
        _events(state, "ric_classification_observed", day)[0],
        qualified_amount=0,
        unqualified_amount=10,
    )
    _assert_amounts(_events(state, "tax_adjustment", day)[0], revised_tax=11.06300925)
    _assert_amounts(_events(state, "tax_payment", day)[0], amount=11.06300925)
    sales = _events(state, "sell", day)
    _assert_amounts(sales[0], proceeds=99.900025, basis=80, gain=19.900025)
    assert sales[0]["term"] == "LT"
    _assert_amounts(sales[1], proceeds=99.900025, basis=80, gain=19.900025)
    assert [sale["qty"] for sale in sales[2:]] == [1, 2]
    _assert_amounts(sales[2], basis=100.100025, gain=-0.20)
    _assert_amounts(sales[3], basis=160, gain=39.80005)
    _assert_amounts(state, cash=498.23711575)
    _assert_amounts(
        state["scoring_mark"],
        gross_value=502.63701575,
        tax_liability=3.980005,
        value=498.65701075,
    )
    final = _session(
        caller,
        pay,
        _receive("a-jan", "SPY", pay),
        _classify("a-jan", "SPY", pay, year=2027, current_year=True),
        _command("terminal_liquidate", day=pay, prices={}, costs={}),
        _audit(pay),
    )
    _assert_amounts(_events(final, "tax_assessment", pay)[0], amount=24.09202850)
    _assert_amounts(
        _events(final, "distribution_classification", pay)[0], amount=4, qualified_amount=0
    )
    _assert_amounts(_events(final, "tax_payment", pay)[0], amount=24.09202850)
    _assert_terminal(final, 498.65701075, 478.14508725)
    assert DurableCaller(caller.path, journal).read() == final


def test_v26_provisional_dec31_wash_and_jan_wash_only_tax_adjustment(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        0,
        "2026-12-21",
        _lot("bil", "BIL", 1, 20, "2026-12-01"),
        _lot("spy", "SPY", 1, 100, "2026-12-01"),
    )
    day = "2026-12-22"
    _session(caller, day, _trade("sell", "BIL", 1, 100, day, 0.099975))
    day = "2026-12-30"
    before = _session(caller, day, _trade("sell", "SPY", 1, 80, day, 0.07998))
    with pytest.raises(ValueError, match="Multiple tax years"):
        _session(caller, JAN_OPEN, _mark(JAN_OPEN))
    assert caller.read() == before
    closed = _session(caller, DEC_END, _annual(), _mark(DEC_END), _audit(DEC_END))
    _assert_amounts(_events(closed, "tax_assessment", DEC_END)[0], amount=22.13341665)
    _assert_amounts(closed["mark"], gross_value=179.820045, value=157.68662835)
    _assert_amounts(closed, unpaid_tax=22.13341665)
    (provisional,) = _events(closed, "year_end_provisional", DEC_END)
    assert provisional["year"] == 2026
    assert provisional["open_wash_windows"] is True
    assert closed["mark"]["provisional"] is True
    day = JAN_OPEN
    buy = _trade("buy", "SPY", 1, 80, day, 0.08002)
    with pytest.raises(ValueError, match="opening|precede"):
        _session(caller, day, _settle(day), buy, _settle(day))
    assert caller.read() == closed
    state = _session(
        caller,
        day,
        _settle(day),
        buy,
        _mark(day, SPY=90),
        _audit(day),
    )
    _assert_order(state, day, ("tax_payment", "buy", "wash_adjustment", "tax_adjustment"))
    _assert_amounts(_events(state, "tax_payment", day)[0], amount=22.13341665)
    (wash,) = _events(state, "wash_adjustment", day)
    assert wash["acquired"] == "2026-12-06T00:00:00"
    _assert_amounts(wash, disallowed=20.07998, basis_per_share=100.16)
    _assert_amounts(
        _events(state, "tax_adjustment", day)[0], amount=7.42959260, revised_tax=29.56300925
    )
    _assert_amounts(state, cash=77.60660835, unpaid_tax=7.42959260)
    _assert_amounts(
        state["mark"], gross_value=167.60660835, tax_liability=7.42959260, value=160.17701575
    )
    day = "2027-01-05"
    final = _session(
        caller,
        day,
        _settle(day),
        _mark(day, SPY=90),
        _command("terminal_liquidate", day=day, prices={"SPY": 90}, costs={"SPY": 0.08997750}),
        _audit(day),
    )
    _assert_amounts(_events(final, "tax_payment", day)[0], amount=7.42959260)
    _assert_amounts(_events(final, "sell", day)[0], proceeds=89.91002250, gain=-10.24997750)
    _assert_amounts(final["scoring_mark"], gross_value=160.17701575, tax_liability=0)
    _assert_terminal(final, 160.17701575, 160.08703825)


def test_v26_dec_wash_jan_ici_and_bil_funding_loss_and_wash(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        30,
        "2026-12-17",
        _lot("spy", "SPY", 1, 100, "2026-10-01"),
        _lot("bil", "BIL", 1, 150, "2025-10-01"),
    )
    ex, pay, sell, buy = "2026-12-18", "2026-12-21", "2026-12-29", "2026-12-30"
    _session(caller, ex, _entitle("c-bil", "BIL", ex, pay, 60))
    _assert_amounts(_session(caller, pay, _receive("c-bil", "BIL", pay)), cash=90)
    _assert_amounts(
        _session(caller, sell, _trade("sell", "SPY", 1, 80, sell, 0.07998)), cash=169.92002
    )
    bought = _session(
        caller,
        buy,
        _trade("buy", "SPY", 1, 75, buy, 0.07501875),
        _trade("buy", "BIL", 1, 90, buy, 0.09002250),
        _audit(buy),
    )
    _assert_amounts(bought, cash=4.75497875)
    (wash,) = _events(bought, "wash_adjustment", buy)
    assert wash["acquired"] == "2026-10-02T00:00:00"
    _assert_amounts(wash, basis_per_share=95.15499875, disallowed=20.07998)
    closed = _session(caller, DEC_END, _annual(), _mark(DEC_END, SPY=80, BIL=45), _audit(DEC_END))
    _assert_amounts(closed["mark"], gross_value=174.75497875, value=174.75497875)
    _assert_amounts(_events(closed, "tax_assessment", DEC_END)[0], amount=0)
    day = JAN_OPEN
    classify = _classify("c-bil", "BIL", day)
    sale = {"symbol": "BIL", "qty": 1, "price": 90, "cost": 0.08997750, "date": day}
    bad_classification = {**classify, "inputs": {**classify["inputs"], "sales": [sale]}}
    for commands in (
        (bad_classification,),
        (classify, _settle(day)),
        (classify, _settle(day, {**sale, "price": 10})),
    ):
        with pytest.raises(ValueError):
            _session(caller, day, *commands)
        assert caller.read() == closed
    final = _session(
        caller,
        day,
        classify,
        _settle(day, sale),
        _mark(day, SPY=90, BIL=100),
        _command(
            "terminal_liquidate",
            day=day,
            prices={"SPY": 90, "BIL": 100},
            costs={"SPY": 0.08997750, "BIL": 0.099975},
        ),
        _audit(day),
    )
    _assert_amounts(_events(final, "tax_adjustment", day)[0], revised_tax=22.20)
    _assert_amounts(_events(final, "tax_payment", day)[0], amount=22.20)
    sales = _events(final, "sell", day)
    assert sales[0]["lot_id"] == "bil"
    assert sales[0]["term"] == "LT"
    _assert_amounts(sales[0], proceeds=89.91002250, gain=-60.08997750, basis=150)
    (wash,) = _events(final, "wash_adjustment", day)
    assert wash["acquired"] == "2025-09-26T00:00:00"
    _assert_amounts(wash, basis_per_share=150.18, disallowed=60.08997750)
    _assert_amounts(sales[1], gain=-50.279975, proceeds=99.900025)
    _assert_amounts(sales[2], gain=-5.24497625, proceeds=89.91002250)
    _assert_amounts(final["scoring_mark"], gross_value=262.46500125, tax_liability=0)
    _assert_terminal(final, 262.46500125, 262.27504875)


@pytest.mark.parametrize(("symbol", "washed"), [("BIL", True), ("SPY", True), ("SPY", False)])
def test_v26_zero_eligible_ordinary_skips_holding_wash_and_60d_wait_while_spy_enforces(
    tmp_path: Path, symbol: str, washed: bool
) -> None:
    caller = _caller(
        tmp_path,
        0,
        "2026-12-02",
        _lot("old", symbol, 1, 110, "2025-10-01"),
        _lot("new", symbol, 1, 90, "2026-12-01"),
    )
    ex, pay = "2026-12-03", "2026-12-07"
    _session(caller, ex, _entitle("d", symbol, ex, pay, 1))
    _assert_amounts(_session(caller, pay, _receive("d", symbol, pay)), cash=2)
    if washed:
        day = "2026-12-08"
        state = _session(caller, day, _trade("sell", symbol, 1, 90, day, 0.08997750), _audit(day))
        _assert_amounts(state, cash=91.91002250)
        _assert_amounts(_events(state, "sell", day)[0], proceeds=89.91002250, gain=-20.08997750)
        (wash,) = _events(state, "wash_adjustment", day)
        assert wash["acquired"] == "2025-09-24T00:00:00"
        _assert_amounts(wash, basis_per_share=110.08997750, disallowed=20.08997750)
    closed = _session(caller, DEC_END, _annual(), _mark(DEC_END, **{symbol: 100}), _audit(DEC_END))
    _assert_amounts(_events(closed, "tax_assessment", DEC_END)[0], amount=0)
    _assert_amounts(closed["mark"], value=191.91002250 if washed else 202)
    if symbol == "SPY":
        with pytest.raises(ValueError, match="wash adjustment|not yet available"):
            _session(caller, JAN_OPEN, _classify("d", symbol, JAN_OPEN, fraction=1, holding=True))
        assert caller.read() == closed
    day = JAN_OPEN if symbol == "BIL" else "2027-02-01"
    classify = _classify(
        "d", symbol, day, available=JAN_OPEN, fraction=int(symbol == "SPY"), holding=symbol == "SPY"
    )
    if symbol == "SPY" and washed:
        with pytest.raises(ValueError, match="wash adjustment"):
            _session(caller, day, classify)
        assert caller.read() == closed
        assert "scoring_mark" not in closed and "settled_terminal_cash" not in closed
        return
    final = _session(
        caller,
        day,
        classify,
        _settle(day),
        _mark(day, **{symbol: 100}),
        _command(
            "terminal_liquidate",
            day=day,
            prices={symbol: 100},
            costs={symbol: 0.099975 if washed else 0.19995},
        ),
        _audit(day),
    )
    tax = 0.74 if washed else 0.40
    _assert_amounts(_events(final, "tax_payment", day)[0], amount=tax)
    (classification,) = _events(final, "in_year_ric_classification", day)
    _assert_amounts(
        classification, qualified_amount=0 if washed else 2, unqualified_amount=2 if washed else 0
    )
    if washed:
        _assert_amounts(_events(final, "sell", day)[0], gain=-10.18995250)
        _assert_terminal(final, 191.17002250, 191.07004750)
    else:
        first, second = _events(final, "sell", day)
        _assert_amounts(first, gain=-10.099975)
        _assert_amounts(second, gain=9.900025)
        _assert_terminal(final, 201.60, 201.40005)


def test_v26_late_ordinary_receive_allows_intervening_fill_with_nonspendable_receivable(
    tmp_path: Path,
) -> None:
    caller = _caller(tmp_path, 8, "2027-09-27", _lot("bil", "BIL", 1, 90, "2026-09-20"))
    ex, pay, trade, observed = "2027-09-28", "2027-09-29", "2027-09-30", "2027-10-01"
    entitlement = _entitle("late", "BIL", ex, pay, 5)
    before = caller.read()
    with pytest.raises(ValueError, match="payable date"):
        _session(caller, ex, entitlement, _receive("late", "BIL", pay, observed=ex))
    assert caller.read() == before
    first = _session(caller, ex, entitlement, _mark(ex, BIL=100))
    with pytest.raises(ValueError, match="cash"):
        _session(caller, trade, _trade("buy", "SPY", 1, 10, trade, 0.0100025))
    assert caller.read() == first
    state = _session(
        caller,
        trade,
        _trade("buy", "SPY", 1, 5, trade, 0.00500125),
        _mark(trade, BIL=100, SPY=5),
    )
    _assert_amounts(state, cash=2.99499875)
    _assert_amounts(state["mark"], gross_value=112.99499875)
    with pytest.raises(ValueError, match="saved mark"):
        _session(caller, pay, _receive("late", "BIL", pay))
    assert caller.read() == state
    posted = _session(
        caller, observed, _receive("late", "BIL", pay, observed=observed), _audit(observed)
    )
    _assert_amounts(posted, cash=7.99499875)
    (receipt,) = _events(posted, "distribution_receipt", observed)
    assert receipt["pay_date"] == pay
    assert receipt["observed_date"] == observed
    with pytest.raises(ValueError, match="Duplicate|already received"):
        _session(caller, "2027-10-04", _receive("late", "BIL", pay, observed="2027-10-04"))
    assert caller.read() == posted


def test_v26_later_ric_revision_accepts_prior_wash_tax_adjustment(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        0,
        "2026-12-21",
        _lot("bil", "BIL", 1, 20, "2026-12-01"),
        _lot("spy", "SPY", 1, 100, "2026-12-01"),
    )
    ex, pay = "2026-12-22", "2026-12-23"
    _session(
        caller,
        ex,
        _entitle("prior", "BIL", ex, pay, 2),
        _trade("sell", "BIL", 1, 100, ex, 0.099975),
    )
    _session(caller, pay, _receive("prior", "BIL", pay))
    day = "2026-12-30"
    _session(caller, day, _trade("sell", "SPY", 1, 80, day, 0.07998))
    _session(caller, DEC_END, _annual(), _mark(DEC_END))
    _session(
        caller,
        JAN_OPEN,
        _settle(JAN_OPEN),
        _trade("buy", "SPY", 1, 80, JAN_OPEN, 0.08002),
        _mark(JAN_OPEN, SPY=90),
    )
    day = "2027-01-05"
    classified = _session(
        caller, day, _classify("prior", "BIL", day), _mark(day, SPY=90), _audit(day)
    )
    _assert_amounts(classified, unpaid_tax=8.16959260)
    _assert_amounts(_events(classified, "tax_adjustment", day)[0], amount=0.74)
    _assert_amounts(classified["mark"], tax_liability=8.16959260, value=161.43701575)


def test_v26_presale_scoring_mark_preserved_across_terminal_liquidation_costs(
    tmp_path: Path,
) -> None:
    caller = _caller(
        tmp_path,
        150,
        "2027-09-27",
        _lot("spy", "SPY", 2, 80, "2025-10-01"),
        _lot("bil", "BIL", 1, 90, "2026-09-20"),
    )
    ex, pay, sale, observed = "2027-09-28", "2027-09-29", "2027-09-30", "2027-10-01"
    first = _session(caller, ex, _entitle("g", "BIL", ex, pay, 2), _mark(ex, SPY=100, BIL=100))
    second = _session(caller, pay, _mark(pay, SPY=100, BIL=100))
    for state in (first, second):
        _assert_amounts(state, cash=150)
        _assert_amounts(state["mark"], value=452)
    marked = _session(
        caller,
        sale,
        _trade("buy", "SPY", 1, 100, sale, 0.100025),
        _mark(sale, SPY=110, BIL=100),
    )
    _assert_amounts(marked, cash=49.899975)
    _assert_amounts(marked["mark"], gross_value=481.899975, tax_liability=0, value=481.899975)
    assert marked["mark"]["provisional"] is True
    terminal = caller.transact(
        "terminal-sales",
        _command(
            "begin_terminal",
            day=sale,
            prices={"SPY": 110, "BIL": 100},
            costs={"SPY": 0.32991750, "BIL": 0.099975},
        ),
    )
    assert terminal["terminal_pending"] is True
    assert terminal["scoring_mark"] == marked["mark"]
    _assert_amounts(terminal, cash=479.47008250)
    receipt = _session(caller, observed, _receive("g", "BIL", pay, observed=observed))
    _assert_amounts(receipt, cash=481.47008250)
    december = "2027-12-31"
    closed = _session(caller, december, _annual(december), _audit(december))
    bil, new_spy, old_spy = _events(closed, "sell", sale)
    _assert_amounts(bil, gain=9.900025, proceeds=99.900025)
    _assert_amounts(new_spy, gain=9.79000250, basis=100.100025)
    _assert_amounts(old_spy, gain=59.780055, basis=160)
    _assert_amounts(_events(closed, "tax_assessment", december)[0], amount=17.558316925)
    jan = "2028-01-03"
    settled = _session(caller, jan, _settle(jan), _audit(jan))
    _assert_amounts(settled, cash=463.911765575)
    _assert_amounts(_events(settled, "tax_payment", jan)[0], amount=17.558316925)
    day = "2028-01-10"
    final = _session(
        caller,
        day,
        _classify("g", "BIL", day, year=2027),
        _command("terminal_liquidate", day=day, prices={}, costs={}),
        _audit(day),
    )
    _assert_amounts(_events(final, "tax_adjustment", day)[0], revised_tax=18.298316925)
    _assert_amounts(_events(final, "tax_payment", day)[0], amount=0.74)
    _assert_terminal(final, 481.899975, 463.171765575)
    assert final["scoring_mark"] == marked["mark"]
    assert final["scoring_mark"]["value"] - final["cash"] == _usd(18.728209425)


@pytest.mark.parametrize(
    "invalid",
    [
        {"ordinary": False},
        {"nondividend_distribution": 0.01},
        {"capital_gain_distribution": 0.01},
        {"source": ""},
        {"revision": "unknown"},
        {"available": "2026-12-02"},
    ],
)
def test_v26_unmodeled_ici_component_fails_closed(tmp_path: Path, invalid: dict[str, Any]) -> None:
    caller = _caller(tmp_path, 0, "2026-12-02", _lot("bil", "BIL", 1, 90, "2026-12-01"))
    ex, pay = "2026-12-03", "2026-12-07"
    _session(caller, ex, _entitle("ici", "BIL", ex, pay, 2))
    _session(caller, pay, _receive("ici", "BIL", pay))
    before = _session(caller, DEC_END, _annual(), _mark(DEC_END, BIL=100))
    classification = _classify("ici", "BIL", JAN_OPEN)
    classification["inputs"]["classification"].update(invalid)
    with pytest.raises(ValueError, match="[Cc]lassification|qualification"):
        _session(caller, JAN_OPEN, classification)
    assert caller.read() == before


def test_v26_ulp_residual_clears_settle_tax_and_terminal_liquidate(tmp_path: Path) -> None:
    def _seed(root: Path) -> DurableCaller:
        root.mkdir()
        caller = _caller(
            root,
            100,
            "2026-12-01",
            _lot("y1", "SPY", 1, 10, "2026-11-01"),
            _lot("y2", "BIL", 1, 10, "2026-11-01"),
        )
        _session(caller, "2026-12-03", _entitle("d", "BIL", "2026-12-03", "2026-12-07", 0.33))
        _session(caller, "2026-12-07", _receive("d", "BIL", "2026-12-07"))
        _session(caller, "2026-12-10", _trade("sell", "SPY", 1, 13.33, "2026-12-10", 0.0))
        _session(caller, DEC_END, _annual(DEC_END))
        _session(caller, JAN_OPEN, _settle(JAN_OPEN))
        return caller

    term_caller = _seed(tmp_path / "term")
    final = _session(
        term_caller,
        "2027-01-11",
        _classify("d", "BIL", "2027-01-11"),
        _command("terminal_liquidate", day="2027-01-11", prices={"BIL": 31.70}, costs={"BIL": 0.0}),
    )
    assert final["unpaid_tax"] == 0.0
    _assert_amounts(final, cash=145.36 - 8.1511 - 1.2321)

    settle_caller = _seed(tmp_path / "settle")
    _session(
        settle_caller,
        "2027-01-11",
        _classify("d", "BIL", "2027-01-11"),
        _trade("sell", "BIL", 1, 31.70, "2027-01-11", 0.0),
    )
    _session(settle_caller, "2027-12-31", _annual("2027-12-31"))
    settled = _session(settle_caller, "2028-01-03", _settle("2028-01-03"))
    assert settled["unpaid_tax"] == 0.0
    _assert_amounts(settled, cash=145.36 - 8.1511 - 1.2321)


def test_v26_friday_cutoff_classification_and_assessed_2026_revision_in_2028(
    tmp_path: Path,
) -> None:
    (tmp_path / "fri").mkdir()
    caller = _caller(
        tmp_path / "fri",
        500,
        "2026-12-01",
        _lot("spy", "SPY", 1, 100, "2026-06-01"),
        _lot("bil", "BIL", 1, 100, "2026-06-01"),
    )
    _session(
        caller,
        "2026-12-03",
        _entitle("bil-26", "BIL", "2026-12-03", "2026-12-07", 2.0),
    )
    _session(caller, "2026-12-07", _receive("bil-26", "BIL", "2026-12-07"))
    _session(caller, "2026-12-31", _annual("2026-12-31"), _mark("2026-12-31", SPY=100, BIL=100))
    _session(caller, "2027-02-26", _mark("2027-02-26", SPY=105, BIL=100))
    # Revision published Friday 2027-02-26 after cutoff first enters replay on Monday 2027-03-01,
    # even after a Monday fill advances the account date before evening classification.
    classified = _session(
        caller,
        "2027-03-01",
        _trade("buy", "SPY", 1, 100, "2027-03-01", 0.100025),
        _classify("bil-26", "BIL", "2027-03-01", available="2027-02-26", year=2026),
        _mark("2027-03-01", SPY=105, BIL=100),
    )
    _assert_amounts(classified, unpaid_tax=0.74)

    # Also verify a 2026 in-year dividend can still be revised in 2028 after 2027 is assessed.
    (tmp_path / "multi").mkdir()
    multi = _caller(tmp_path / "multi", 500, "2026-12-01", _lot("bil", "BIL", 1, 100, "2026-06-01"))
    _session(multi, "2026-12-03", _entitle("d26", "BIL", "2026-12-03", "2026-12-07", 2.0))
    _session(multi, "2026-12-07", _receive("d26", "BIL", "2026-12-07"))
    _session(multi, "2026-12-31", _annual("2026-12-31"), _mark("2026-12-31", BIL=100))
    _session(multi, "2027-12-31", _annual("2027-12-31"), _mark("2027-12-31", BIL=100))
    revised = _session(
        multi,
        "2028-01-10",
        _classify("d26", "BIL", "2028-01-10", available="2028-01-10", year=2026),
        _audit("2028-01-10"),
    )
    _assert_amounts(revised, unpaid_tax=0.74)


def test_v25_caller_clears_pending_when_command_kind_is_unhashable(tmp_path: Path) -> None:
    opening = {
        "kind": "cash",
        "cash": 500,
        "source_pin": PIN,
        "tax_rates": {"st_rate": 0.37, "lt_rate": 0.2},
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "journal.json",
        journal,
        opening,
        {"version": 25, "events": [], "cost_required": True, "wash_scope": "same_symbol"},
    )
    with pytest.raises(ValueError):
        caller.transact("bad-kind", {"kind": ["c8_session"], "inputs": {}})
    ok = caller.transact("mark-1", _command("mark", day="2026-12-01", prices={}))
    assert ok["mark"]["day"] == "2026-12-01"
