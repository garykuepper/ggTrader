"""Exercise the shared research owner against the precommitted wash example."""

import importlib
import importlib.util

import pytest

pytestmark = pytest.mark.study


@pytest.mark.parametrize(("date", "basis"), [("2025-03-03", 900.0), ("2025-03-04", 700.0)])
def test_owner_wash_boundary(date: str, basis: float) -> None:
    """Record loss, replacement and settlement through one owner."""
    name = "ggTrader.lab.research_accounting"
    assert importlib.util.find_spec(name) is not None, "Shared owner is missing"
    owner = importlib.import_module(name).ResearchAccounting(cash=2000.0, source_pin="fixture-v1")
    owner.fill("buy", "XYZ", 10, 100, "2025-01-01", "fixture-v1")
    owner.fill("sell", "XYZ", 10, 80, "2025-02-01", "fixture-v1")
    owner.fill("buy", "XYZ", 10, 70, date, "fixture-v1")
    sale = owner.fill("sell", "XYZ", 10, 100, "2025-06-01", "fixture-v1")
    assert sale[0].basis == pytest.approx(basis)
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result["tax"] == pytest.approx(24.0)
    assert result["cash"] == pytest.approx(2076.0)


def test_owner_pin_mismatch_and_insolvency_are_atomic() -> None:
    """Rejected input and an unfunded fill leave the journal and cash intact."""
    name = "ggTrader.lab.research_accounting"
    assert importlib.util.find_spec(name) is not None, "Shared owner is missing"
    owner = importlib.import_module(name).ResearchAccounting(cash=100.0, source_pin="fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="source"):
        owner.fill("buy", "X", 1, 10, "2025-01-01", "other")
    assert owner.snapshot() == before
    with pytest.raises(ValueError):
        owner.fill("buy", "X", 1, 101, "2025-01-02", "fixture-v1")
    assert owner.snapshot() == before


def test_owner_rejects_overflow_and_does_not_advance_chronology() -> None:
    """A finite fill whose proceeds overflow cannot corrupt the owned account."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=2e200, source_pin="fixture-v1")
    owner.fill("buy", "X", 2, 1, "2025-01-01", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError):
        owner.fill("sell", "X", 2, 1e308, "2025-01-03", "fixture-v1")
    assert owner.snapshot() == before
    owner.fill("sell", "X", 2, 1, "2025-01-02", "fixture-v1")


def test_close_stops_on_unresolved_december_loss() -> None:
    """An unexpired wash window cannot be finalized as a loss carry."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-01", "fixture-v1")
    owner.fill("sell", "X", 1, 50, "2025-12-02", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="wash window"):
        owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert owner.snapshot() == before


def test_boolean_trade_values_are_rejected() -> None:
    """Boolean values are not valid share counts, prices or starting cash."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    with pytest.raises(ValueError):
        module.ResearchAccounting(cash=True, source_pin="fixture-v1")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    with pytest.raises(ValueError):
        owner.fill("buy", "X", True, 10, "2025-01-01", "fixture-v1")
    with pytest.raises(ValueError):
        owner.fill("buy", "X", 1, True, "2025-01-01", "fixture-v1")


def test_opening_lots_preserve_identity_and_mixed_term_tax() -> None:
    """The hand case sells two distinct terms for $280.50 after tax."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[
            {"id": "long", "symbol": "X", "qty": 1, "basis": 100, "date": "2023-01-01"},
            {"id": "short", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"},
        ],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    sales = owner.fill("sell", "X", 2, 150, "2025-10-01", "fixture-v1")
    assert {(sale.lot_id, sale.term, sale.qty) for sale in sales} == {
        ("long", "LT", 1),
        ("short", "ST", 1),
    }
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result == {"tax": pytest.approx(19.5), "cash": pytest.approx(280.5)}


def test_opening_requires_explicit_prior_history_attestation() -> None:
    """Missing prior tax or wash facts cannot silently become zero."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    with pytest.raises(ValueError, match="attestation"):
        module.ResearchAccounting.from_lots(
            cash=0,
            source_pin="fixture-v1",
            start="2025-01-01",
            lots=[],
            no_prior_tax_or_pending_wash=False,
            complete_opening=True,
            no_prior_wash_adjustments=True,
        )


def test_opening_same_day_purchases_and_wash_adjustments_fail_closed() -> None:
    """Unrepresented purchase ordering and prior wash slices cannot be inferred."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    arguments = {
        "cash": 0,
        "source_pin": "fixture-v1",
        "start": "2025-01-01",
        "lots": [
            {"id": "a", "symbol": "X", "qty": 1, "basis": 80, "date": "2024-12-01"},
            {"id": "b", "symbol": "X", "qty": 1, "basis": 90, "date": "2024-12-01"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    with pytest.raises(ValueError, match="order"):
        module.ResearchAccounting.from_lots(**arguments)
    arguments["lots"] = []
    arguments["no_prior_wash_adjustments"] = False
    with pytest.raises(ValueError, match="attestation"):
        module.ResearchAccounting.from_lots(**arguments)


def test_opening_rejects_nonfinite_aggregate_basis() -> None:
    """Individually finite lots must not create an infinite starting basis."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    with pytest.raises(ValueError, match="basis"):
        module.ResearchAccounting.from_lots(
            cash=0,
            source_pin="fixture-v1",
            start="2025-01-01",
            lots=[
                {"id": "a", "symbol": "X", "qty": 1, "basis": 1e308, "date": "2024-01-01"},
                {"id": "b", "symbol": "Y", "qty": 1, "basis": 1e308, "date": "2024-01-01"},
            ],
            no_prior_tax_or_pending_wash=True,
            complete_opening=True,
            no_prior_wash_adjustments=True,
        )


def test_tax_funding_sale_gain_belongs_to_new_year() -> None:
    """Close 2024, fund tax in January, and settle the new year's gain."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2024-10-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-09-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.interest(100, "2024-10-10", "fixture-v1")
    funding = owner.close_and_fund(
        2024,
        "2025-01-02",
        "fixture-v1",
        [{"symbol": "X", "qty": 1, "price": 150, "cost": 15, "date": "2025-01-02"}],
    )
    assert funding == {"tax": pytest.approx(24), "cash": pytest.approx(211)}
    terminal = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert terminal == {"tax": pytest.approx(8.4), "cash": pytest.approx(202.6)}
    events = owner.audit_events()
    sequence = [(event.kind, event.date.date().isoformat()) for event in events]
    assert (
        sequence.index(("tax_assessment", "2024-12-31"))
        < sequence.index(("sell", "2025-01-02"))
        < sequence.index(("tax_payment", "2025-01-02"))
    )
    cost = next(event for event in events if event.kind == "funding_cost")
    assert cost.payload == {"gross": 150, "cost": 15}


def test_tax_funding_insolvency_rolls_back() -> None:
    """An underfunded close preserves state and permits a correctly dated retry."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=0, source_pin="fixture-v1")
    owner.interest(100, "2024-06-01", "fixture-v1")
    owner.fill("buy", "X", 1, 100, "2024-07-01", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError):
        owner.close_and_fund(2024, "2025-01-02", "fixture-v1", [])
    assert owner.snapshot() == before
    assert owner.close_and_fund(
        2024,
        "2025-01-02",
        "fixture-v1",
        [{"symbol": "X", "qty": 1, "price": 100, "cost": 0, "date": "2025-01-02"}],
    )["cash"] == pytest.approx(76)


def test_finite_cash_does_not_hide_annual_gain_overflow() -> None:
    """The aggregate tax bucket remains finite after separately finite sales."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[
            {"id": "x", "symbol": "X", "qty": 1, "basis": 0, "date": "2024-12-01"},
            {"id": "y", "symbol": "Y", "qty": 1, "basis": 0, "date": "2024-12-01"},
        ],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.fill("sell", "X", 1, 1e308, "2025-01-02", "fixture-v1")
    owner.fill("buy", "Z", 1, 1e308, "2025-01-03", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="nonfinite"):
        owner.fill("sell", "Y", 1, 1e308, "2025-01-04", "fixture-v1")
    assert owner.snapshot() == before


def test_unpaid_dividend_remains_valued_after_sale_until_classification() -> None:
    """Ex-date entitlement survives a sale, pays once, and receives later character."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.entitle("d1", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    assert owner.mark({"X": 99}, "2025-05-01", "fixture-v1") == pytest.approx(100)
    owner.fill("sell", "X", 1, 99, "2025-05-02", "fixture-v1")
    assert owner.mark({}, "2025-05-02", "fixture-v1") == pytest.approx(100)
    owner.receive("d1", "2025-05-15", "fixture-v1")
    assert owner.mark({}, "2025-05-15", "fixture-v1") == pytest.approx(100)
    with pytest.raises(ValueError, match="already"):
        owner.receive("d1", "2025-05-15", "fixture-v1")
    owner.classify("d1", "unqualified", "2025-05-20", "fixture-v1")
    events = owner.audit_events()
    assert [
        event.date.date().isoformat()
        for event in events
        if event.kind == "distribution_classification"
    ] == ["2025-05-20"]
    assert (
        next(
            event.payload["tax_year"]
            for event in events
            if event.kind == "distribution_classification"
        )
        == 2025
    )


def test_mark_rejects_missing_or_adjusted_prices_and_unknown_character() -> None:
    """Inputs cannot be silently treated as raw or final classification."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-01", "fixture-v1")
    with pytest.raises(ValueError):
        owner.mark({}, "2025-01-02", "fixture-v1")
    with pytest.raises(ValueError):
        owner.mark({"X": 100}, "2025-01-02", "fixture-v1", price_basis="adjusted")
    owner.entitle("d1", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    owner.receive("d1", "2025-05-15", "fixture-v1")
    with pytest.raises(ValueError, match="classification"):
        owner.close_and_fund(2025, "2026-01-02", "fixture-v1", [])


def test_classified_dividend_enters_tax_once_at_payment_year() -> None:
    """The owner pays $0.24 tax on the one-dollar nonqualified receipt."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-02", "fixture-v1")
    owner.entitle("d1", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    owner.receive("d1", "2025-05-15", "fixture-v1")
    owner.classify("d1", "unqualified", "2025-05-20", "fixture-v1")
    owner.fill("sell", "X", 1, 100, "2025-06-01", "fixture-v1")
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result == {"tax": pytest.approx(0.24), "cash": pytest.approx(100.76)}


def test_january_receipts_and_duplicate_distributions_fail_closed() -> None:
    """Unsupported January tax recognition and ambiguous duplicate IDs stop."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-02", "fixture-v1")
    with pytest.raises(ValueError, match="January"):
        owner.entitle("jan", "X", 1, "2025-01-03", "2025-01-10", "fixture-v1")
    owner.entitle("d1", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    before = owner.snapshot()
    with pytest.raises(ValueError, match="Duplicate"):
        owner.entitle("d2", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    assert owner.snapshot() == before


def test_fictional_non_ric_non_reit_january_distribution_and_sale() -> None:
    """The precommitted ordinary-income scenario taxes 2025 and ends at $145.60."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2024-11-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.entitle(
        "d1", "X", 10, "2024-12-02", "2025-01-02", "fixture-v1", issuer="non_ric_non_reit"
    )
    assert owner.close_and_fund(2024, "2025-01-01", "fixture-v1", []) == {"tax": 0, "cash": 0}
    owner.receive("d1", "2025-01-02", "fixture-v1")
    owner.classify("d1", "unqualified", "2025-01-02", "fixture-v1")
    owner.fill("sell", "X", 1, 150, "2025-01-02", "fixture-v1")
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result == {"tax": pytest.approx(14.4), "cash": pytest.approx(145.6)}
    years = [
        (e.payload["year"], e.payload["amount"])
        for e in owner.audit_events()
        if e.kind == "tax_assessment"
    ]
    assert years == [(2024, 0), (2025, pytest.approx(14.4))]


def test_empty_opening_records_cash_source_and_rates_on_first_action() -> None:
    """The first event pins the opening facts without an invented earlier date."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 10, "2025-01-02", "fixture-v1")
    opening_event = owner.audit_events()[0]
    assert opening_event.kind == "opening_cash"
    assert opening_event.date.date().isoformat() == "2025-01-02"
    assert opening_event.payload == {
        "cash": 100,
        "source": "fixture-v1",
        "tax_params": {"st_rate": 0.24, "lt_rate": 0.15},
    }


def test_split_preserves_basis_and_daily_value() -> None:
    """A two-for-one split doubles shares without creating cash or basis."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.split("X", 2, "2025-02-01", "fixture-v1")
    assert owner.mark({"X": 50}, "2025-02-01", "fixture-v1") == pytest.approx(100)
    sale = owner.fill("sell", "X", 2, 75, "2025-03-01", "fixture-v1")
    assert sale[0].basis == pytest.approx(100)
    assert owner.close_year(2025, "2025-12-31", "fixture-v1")["cash"] == pytest.approx(138)


def test_split_and_ex_date_same_day_are_rejected_in_both_orders() -> None:
    """Unspecified corporate-action share units cannot change entitlement."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 100, "2025-01-02", "fixture-v1")
    owner.entitle("d", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")
    with pytest.raises(ValueError, match="split"):
        owner.split("X", 2, "2025-05-01", "fixture-v1")
    other = module.ResearchAccounting(cash=100, source_pin="fixture-v1")
    other.fill("buy", "X", 1, 100, "2025-01-02", "fixture-v1")
    other.split("X", 2, "2025-05-01", "fixture-v1")
    with pytest.raises(ValueError, match="Entitlement"):
        other.entitle("d", "X", 1, "2025-05-01", "2025-05-15", "fixture-v1")


def test_split_cannot_underflow_an_owned_lot() -> None:
    """Finite split inputs cannot silently turn a positive holding into zero."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1e-200, "basis": 1e-200, "date": "2024-12-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    before = owner.snapshot()
    with pytest.raises(ValueError, match="split|Split"):
        owner.split("X", 1e-200, "2025-02-01", "fixture-v1")
    assert owner.snapshot() == before


def test_pre_window_replacement_keeps_adjusted_purchase_basis() -> None:
    """The 16-day replacement gains $30 of basis before terminal sale."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_history(
        cash=80,
        source_pin="fixture-v1",
        history_start="2024-10-01",
        window_start="2024-11-01",
        lots=[{"id": "old", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-08-01"}],
        fills=[{"side": "buy", "symbol": "X", "qty": 1, "price": 80, "date": "2024-10-20"}],
        attestations={
            "complete_history": True,
            "no_unrepresented_cash_movements": True,
            "no_earlier_same_year_taxable_activity": True,
            "no_prior_tax_or_pending_wash": True,
            "no_prior_wash_adjustments": True,
        },
    )
    first = owner.fill("sell", "X", 1, 70, "2024-11-05", "fixture-v1")
    assert first[0].disallowed == pytest.approx(30)
    second = owner.fill("sell", "X", 1, 120, "2024-12-02", "fixture-v1")
    assert second[0].basis == pytest.approx(110)
    result = owner.close_year(2024, "2024-12-31", "fixture-v1")
    assert result == {"tax": pytest.approx(2.4), "cash": pytest.approx(187.6)}


def test_pre_window_replay_rejects_incomplete_history() -> None:
    """The importer cannot infer omitted prior actions or a short wash window."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    with pytest.raises(ValueError, match="history"):
        module.ResearchAccounting.from_history(
            cash=0,
            source_pin="fixture-v1",
            history_start="2024-10-01",
            window_start="2024-11-01",
            lots=[],
            fills=[],
            attestations={
                "complete_history": False,
                "no_prior_tax_or_pending_wash": True,
                "no_prior_wash_adjustments": True,
            },
        )


def test_split_cannot_underflow_positive_basis() -> None:
    """A finite ratio cannot erase the cost basis of a retained lot."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2025-01-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1e8, "basis": 1e-40, "date": "2024-12-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    before = owner.snapshot()
    with pytest.raises(ValueError, match="Split"):
        owner.split("X", 1e300, "2025-02-01", "fixture-v1")
    assert owner.snapshot() == before


def test_fictional_ric_january_receipt_revises_previous_tax_year() -> None:
    """A $10 January RIC receipt produces $2.40 tax in the preceding year."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2024-11-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.entitle(
        "d1",
        "X",
        10,
        "2024-12-02",
        "2025-01-02",
        "fixture-v1",
        issuer="ric",
        ric_facts={
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-02",
        },
    )
    assert owner.close_and_fund(2024, "2025-01-01", "fixture-v1", [])["tax"] == 0
    before = owner.snapshot()
    with pytest.raises(ValueError, match="settlement"):
        owner.fill("sell", "X", 1, 150, "2025-01-02", "fixture-v1")
    assert owner.snapshot() == before
    owner.settle_ric(
        "d1",
        "2025-01-02",
        "2025-01-02",
        "2025-01-02",
        "fixture-v1",
        observed_amount=10,
        as_of="2025-01-02",
    )
    owner.fill("sell", "X", 1, 150, "2025-01-02", "fixture-v1")
    result = owner.close_year(2025, "2025-12-31", "fixture-v1")
    assert result == {"tax": pytest.approx(12), "cash": pytest.approx(145.6)}
    adjustment = next(e for e in owner.audit_events() if e.kind == "tax_adjustment")
    assert adjustment.payload["year"] == 2024
    assert adjustment.payload["amount"] == pytest.approx(2.4)


def test_ric_receipt_requires_available_matching_evidence() -> None:
    """A mismatch or an as-of before evidence leaves the prior close intact."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting.from_lots(
        cash=0,
        source_pin="fixture-v1",
        start="2024-11-01",
        lots=[{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        no_prior_tax_or_pending_wash=True,
        complete_opening=True,
        no_prior_wash_adjustments=True,
    )
    owner.entitle(
        "d",
        "X",
        10,
        "2024-12-02",
        "2025-01-10",
        "fixture-v1",
        issuer="ric",
        ric_facts={
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-08",
        },
    )
    owner.close_and_fund(2024, "2025-01-01", "fixture-v1", [])
    provisional = next(event for event in owner.audit_events() if event.kind == "ric_provisional")
    assert provisional.payload["id"] == "d"
    assert provisional.payload["year"] == 2024
    before = owner.snapshot()
    with pytest.raises(ValueError):
        owner.settle_ric(
            "d",
            "2025-01-10",
            "2025-01-15",
            "2025-01-16",
            "fixture-v1",
            observed_amount=9,
            as_of="2025-01-16",
        )
    assert owner.snapshot() == before
    with pytest.raises(ValueError):
        owner.settle_ric(
            "d",
            "2025-01-10",
            "2025-01-15",
            "2025-01-16",
            "fixture-v1",
            observed_amount=10,
            as_of="2025-01-12",
        )
    assert owner.snapshot() == before
    with pytest.raises(ValueError):
        owner.settle_ric(
            "d",
            "2025-01-10",
            "2025-01-15",
            "2025-01-16",
            "fixture-v1",
            observed_amount=10,
            as_of="2026-01-01",
        )
    assert owner.snapshot() == before
    owner.settle_ric(
        "d",
        "2025-01-10",
        "2025-01-15",
        "2025-01-16",
        "fixture-v1",
        observed_amount=10,
        as_of="2025-01-16",
    )
    assert owner.snapshot()["cash"] == pytest.approx(7.6)


def test_delayed_ric_qualification_uses_each_lot_holding_period() -> None:
    """The precommitted partial sale case qualifies three of four shares."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=12, source_pin="fixture-v1")
    owner.fill("buy", "X", 4, 3, "2024-11-02", "fixture-v1")
    owner.entitle(
        "d",
        "X",
        5,
        "2024-12-02",
        "2025-01-10",
        "fixture-v1",
        issuer="ric",
        ric_facts={
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    )
    owner.close_and_fund(2024, "2025-01-01", "fixture-v1", [])
    owner.fill("sell", "X", 1, 3, "2025-01-01", "fixture-v1")
    owner.fill("sell", "X", 1, 3, "2025-01-02", "fixture-v1")
    classification = {
        "eligible_fraction": 0.5,
        "available": "2025-02-01",
        "source": "synthetic-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    before = owner.snapshot()
    with pytest.raises(ValueError, match="not yet available"):
        owner.settle_ric(
            "d",
            "2025-01-10",
            "2025-01-15",
            "2025-01-31",
            "fixture-v1",
            observed_amount=20,
            as_of="2025-01-31",
            classification=classification,
        )
    assert owner.snapshot() == before
    owner.settle_ric(
        "d",
        "2025-01-10",
        "2025-01-15",
        "2025-02-02",
        "fixture-v1",
        observed_amount=20,
        as_of="2025-02-02",
        classification=classification,
    )
    assert owner.snapshot()["cash"] == pytest.approx(21.875)
    event = next(
        event for event in owner.audit_events() if event.kind == "distribution_classification"
    )
    assert event.date.date().isoformat() == "2025-02-01"
    assert event.payload["qualified_amount"] == pytest.approx(7.5)
    assert event.payload["unqualified_amount"] == pytest.approx(12.5)
    receipt = next(event for event in owner.audit_events() if event.kind == "distribution_receipt")
    assert receipt.date.date().isoformat() == "2025-01-10"
    assert receipt.payload["observed_date"] == "2025-01-15"


def test_qualified_ric_rejects_post_entitlement_split() -> None:
    """Changed share units cannot be mistaken for original entitlement shares."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=3, source_pin="fixture-v1")
    owner.fill("buy", "X", 1, 3, "2024-11-02", "fixture-v1")
    owner.entitle(
        "d",
        "X",
        5,
        "2024-12-02",
        "2025-01-10",
        "fixture-v1",
        issuer="ric",
        ric_facts={
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    )
    owner.split("X", 2, "2024-12-03", "fixture-v1")
    owner.close_and_fund(2024, "2025-01-01", "fixture-v1", [])
    before = owner.snapshot()
    with pytest.raises(ValueError, match="split"):
        owner.settle_ric(
            "d",
            "2025-01-10",
            "2025-01-15",
            "2025-02-02",
            "fixture-v1",
            observed_amount=5,
            as_of="2025-02-02",
            classification={
                "eligible_fraction": 0.5,
                "available": "2025-02-01",
                "source": "tax",
                "revision": "r1",
                "ordinary": True,
                "complete_holding_history": True,
                "no_diminished_risk": True,
            },
        )
    assert owner.snapshot() == before


def test_zero_share_ric_entitlement_can_settle_without_tax() -> None:
    """An expected event remains auditable even with no shares on the ex-date."""
    module = importlib.import_module("ggTrader.lab.research_accounting")
    owner = module.ResearchAccounting(cash=0, source_pin="fixture-v1")
    owner.entitle(
        "d",
        "X",
        5,
        "2024-12-02",
        "2025-01-10",
        "fixture-v1",
        issuer="ric",
        ric_facts={
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    )
    owner.close_and_fund(2024, "2025-01-01", "fixture-v1", [])
    owner.settle_ric(
        "d",
        "2025-01-10",
        "2025-01-15",
        "2025-02-02",
        "fixture-v1",
        observed_amount=0,
        as_of="2025-02-02",
        classification={
            "eligible_fraction": 0.5,
            "available": "2025-02-01",
            "source": "tax",
            "revision": "r1",
            "ordinary": True,
            "complete_holding_history": True,
            "no_diminished_risk": True,
        },
    )
    assert owner.snapshot()["cash"] == 0
