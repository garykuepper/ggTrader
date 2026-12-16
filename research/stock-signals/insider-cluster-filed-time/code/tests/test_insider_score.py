"""Check the registered portfolio and input gates against hand-computable examples."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import insider_amended_inputs as inputs
import insider_score as driver
import insider_score_book as score_book
import pandas as pd
import pytest
from insider_amended_inputs import SpyInputs, VerifiedStockInputs
from insider_score_book import (
    FEE,
    SLIPPAGE,
    START_CASH,
    Account,
    Distribution,
    Entry,
    Market,
    StudyBook,
    _fill_price,
    _fund,
    score,
)

from ggTrader.lab.research_tax_lots_v1 import TaxParams
from ggTrader.utils.manifest import file_record
from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


def test_preflight_cli_preserves_dates_and_refuses_to_replace_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish dated blocker evidence through the actual CLI output path."""
    target = tmp_path / "preflight.json"
    timestamp = pd.Timestamp("2024-12-31", tz="UTC")
    monkeypatch.setattr(
        driver,
        "run_score",
        lambda args, _: {
            "status": "blocked_before_scoring",
            "preflight_only": args.preflight_only,
            "session": timestamp,
            "scoring_runs": 0,
        },
    )
    args = [
        "--eval-start",
        inputs.EVAL_START,
        "--eval-end",
        inputs.EVAL_END,
        "--spy-distributions",
        str(tmp_path / "workbook.xlsx"),
        "--preflight-only",
        "--out",
        str(target),
    ]
    assert driver.main(args) == 1
    record = json.loads(target.read_text())
    assert record["session"] == timestamp.isoformat()
    assert record["preflight_only"] and record["scoring_runs"] == 0
    with pytest.raises(FileExistsError, match="Output already exists"):
        driver.main(args)
    assert json.loads(target.read_text()) == record


def _market(*symbols: str, size: int = 260, start: str = "2020-01-02") -> Market:
    """Build a flat tape with a known first open and enough sessions for full holds."""
    dates = pd.bdate_range(start, periods=size, tz="UTC")
    prices = pd.DataFrame(100.0, index=dates, columns=["SPY", *symbols])
    return Market(prices.copy(), prices.copy(), {})


def _event(day: pd.Timestamp, symbol: str, issuer: int, *, minutes: int = 1) -> Entry:
    """Construct an event accepted a precise interval before its scheduled open."""
    opening = day + pd.Timedelta(hours=14, minutes=30)
    return Entry(
        day,
        opening - pd.Timedelta(minutes=minutes),
        issuer,
        str(issuer),
        issuer,
        day.date().isoformat(),
        symbol,
        opening,
    )


def test_spy_has_one_round_trip_and_hand_checked_long_term_tax() -> None:
    """Use both charges on each fill and tax net gain at the long-term rate."""
    market = _market(size=280)
    last = market.closes.index[-1]
    assert (last - market.closes.index[0]).days > 365
    market.closes.at[last, "SPY"] = 150.0
    result = score(market, [])["spy"]
    bought = START_CASH / (100 * (1 + SLIPPAGE) * (1 + FEE))
    proceeds = bought * 150 * (1 - SLIPPAGE) * (1 - FEE)
    tax = (proceeds - START_CASH) * 0.20
    assert result["fills_total"] == 2
    assert result["tax_paid"] == pytest.approx(tax)
    assert result["metrics"]["after_costs_and_taxes"]["terminal_value"] == pytest.approx(
        proceeds - tax
    )
    assert result["metrics"]["after_costs_and_taxes"]["max_drawdown"] == pytest.approx(
        bought * 100 / START_CASH - 1
    )
    assert result["metrics"]["before_taxes"]["terminal_value"] == pytest.approx(proceeds)
    assert result["metrics"]["before_costs_and_taxes"]["terminal_value"] == pytest.approx(
        START_CASH + bought * 50
    )


def test_target_is_same_at_one_open_and_tenth_entry_cannot_borrow() -> None:
    """Order by acceptance and issuer and skip without partial fills when charges exhaust cash."""
    symbols = tuple(f"A{i:02}" for i in range(11))
    market = _market(*symbols)
    first = market.opens.index[0]
    signals = [_event(first, symbol, i) for i, symbol in enumerate(symbols)]
    result = Account(market, strategy=True).run(reversed(signals))
    buys = [fill for fill in result["fills"] if fill["reason"] == "insider_entry"]
    assert [fill["symbol"] for fill in buys] == list(symbols[:9])
    assert [fill["quantity"] for fill in buys] == [100.0] * 9
    assert result["decisions_summary"] == {"entered": 9, "insufficient_funding": 2}
    assert any(fill["reason"] == "idle_cash" and fill["day"] == first for fill in result["fills"])


def test_cap_blocks_even_a_funded_entry_until_the_close() -> None:
    """A later tenth entry can fit after prices drift, but an eleventh cannot."""
    symbols = tuple(f"A{i:02}" for i in range(11))
    market = _market(*symbols)
    days = market.opens.index
    market.opens.loc[days[1] :, list(symbols[:9])] = 40.0
    market.closes.loc[days[1] :, list(symbols[:9])] = 40.0
    signals = [_event(days[0], symbol, i) for i, symbol in enumerate(symbols[:9])]
    signals.extend([_event(days[1], symbols[9], 9), _event(days[125], symbols[10], 10)])
    result = Account(market, strategy=True).run(signals)
    assert result["decisions_summary"] == {"entered": 10, "position_cap": 1}


def test_close_day_remains_occupied_and_hold_counts_entry_session() -> None:
    """The same issuer can re-enter only after the 126th close, never at that open."""
    market = _market("ABC")
    days = market.opens.index
    signals = [_event(days[i], "ABC", 1) for i in (1, 126, 127, 135)]
    result = Account(market, strategy=True).run(reversed(signals))
    assert [row["status"] for row in result["decisions"]] == [
        "entered",
        "issuer_already_held",
        "entered",
        "hold_beyond_window",
    ]
    sales = [fill for fill in result["fills"] if fill["reason"] == "scheduled_exit"]
    assert [fill["day"] for fill in sales] == [days[126], days[252]]


def test_missing_open_is_cancelled_and_missing_exit_is_a_failure() -> None:
    """A different session's price cannot rescue either execution."""
    market = _market("ABC")
    days = market.opens.index
    market.opens.at[days[1], "ABC"] = float("nan")
    event = _event(days[1], "ABC", 1)
    result = Account(market, strategy=True).run([event])
    assert result["decisions_summary"] == {"missing_entry_open": 1}
    market.opens.at[days[1], "ABC"] = 100.0
    market.closes.at[days[126], "ABC"] = float("nan")
    with pytest.raises(ValueError, match="Missing required exit close"):
        Account(market, strategy=True).run([event])


def test_ended_series_realizes_full_loss_on_last_bar() -> None:
    """Use a zero-proceeds sale, keep its basis and prevent later purchases."""
    market = _market("ABC")
    days = market.opens.index
    market.ended["ABC"] = days[10]
    account = Account(market, strategy=True)
    result = account.run([_event(days[1], "ABC", 1), _event(days[11], "ABC", 1)])
    dead = next(fill for fill in result["fills"] if fill["reason"] == "ended_series")
    entry = next(fill for fill in result["fills"] if fill["reason"] == "insider_entry")
    assert dead["day"] == days[10]
    assert dead["quote"] == 0.0
    loss = next(
        event.payload["gain"]
        for event in account.book.events
        if event.kind == "sell" and event.payload["symbol"] == "ABC"
    )
    assert loss == pytest.approx(-entry["quantity"] * _fill_price(100, buy=True))
    assert result["decisions_summary"] == {"entered": 1, "series_ended": 1}


def test_reserve_includes_tax_caused_by_the_spy_funding_sale() -> None:
    """Raise more than the share purchase alone and leave the original book untouched."""
    day = pd.Timestamp("2020-02-03", tz="UTC")
    book = StudyBook(TaxParams(0.37, 0.20), cash=1_000.0)
    book.buy("SPY", 100, 10.0, day - pd.Timedelta(days=1))
    price = _fill_price(20, buy=True)
    funded = _fund(book, day, 20.0, ("ABC", 10.0, price))
    assert funded is not None
    staged, sold = funded
    spy_fill = _fill_price(20, buy=False)
    expected = 10 * price / (spy_fill - 0.37 * (spy_fill - 10))
    assert sold == pytest.approx(expected)
    assert staged.reserve() == pytest.approx(staged.cash, abs=1e-8)
    assert book.quantity("SPY") == 100
    assert book.quantity("ABC") == 0


def test_reserve_counts_a_later_wash_and_nets_an_existing_loss() -> None:
    """Apply the same netting and loss deferral as the repo's tax lots."""
    day = pd.Timestamp("2020-07-09", tz="UTC")
    book = StudyBook(TaxParams(0.37, 0.20), cash=1_000.0)
    book.buy("ABC", 1, 100.0, day)
    book.buy("SPY", 1, 100.0, day)
    book.sell("ABC", 1, 80.0, day + pd.Timedelta(days=1))
    book.sell("SPY", 1, 160.0, day + pd.Timedelta(days=1))
    assert book.reserve() == pytest.approx(0.37 * 40)
    book.buy("ABC", 1, 80.0, day + pd.Timedelta(days=2))
    assert book.reserve() == pytest.approx(0.37 * 60)


def test_distribution_entitlement_survives_sale_without_early_cash_or_double_credit() -> None:
    """Use the prior holding for entitlement and the payment date for spendable cash."""
    market = _market("ABC")
    days = market.opens.index
    action = Distribution("ABC", days[126], days[128], 2.0, False)
    market = Market(market.opens, market.closes, {}, (action,))
    account = Account(market, strategy=True)
    result = account.run([_event(days[1], "ABC", 1)])
    income = [event for event in account.book.events if event.kind == "unqualified_dividend"]
    entry = next(fill for fill in result["fills"] if fill["reason"] == "insider_entry")
    assert len(income) == 1
    assert income[0].date == days[128]
    assert income[0].payload["amount"] == pytest.approx(entry["quantity"] * 2)
    assert result["daily"][126]["cash_receivable"] == pytest.approx(income[0].payload["amount"])
    assert result["daily"][128]["cash_receivable"] == 0.0


def _spin_off_market(parent_qty: float = 100.0) -> Market:
    """Set the initial target to a known GE quantity and the WAB tape to $80."""
    market = _market("GE", "WAB")
    days = market.opens.index
    market.opens.at[days[0], "GE"] = 10_000.0 / parent_qty
    market.closes["GE"] = market.opens.at[days[0], "GE"]
    market.opens["WAB"] = market.closes["WAB"] = 80.0
    action = score_book.SpinOff("GE", "WAB", days[5], 0.02, 80.0, 72.0, days[8])
    return replace(market, spin_offs=(action,))


def test_spin_off_whole_shares_open_a_lot_and_add_income_without_cash() -> None:
    """Receive two shares at $80 basis and reserve $32 tax without a cash receipt."""
    day = pd.Timestamp("2020-01-09", tz="UTC")
    book = StudyBook(TaxParams(0.37, 0.20), cash=10.0)
    book.receive_in_kind("WAB", 2.0, 80.0, day)
    assert book.quantity("WAB") == 2.0
    assert book.cash == 10.0
    assert book.reserve() == pytest.approx(32.0)
    income = [event for event in book.events if event.kind == "qualified_dividend"]
    assert [event.payload["amount"] for event in income] == [160.0]
    (sale,) = book.sell("WAB", 2.0, 80.0, day + pd.Timedelta(days=1))
    assert sale.basis == 160.0
    assert sale.gain == 0.0


def test_fraction_cash_is_a_receivable_until_its_pay_day() -> None:
    """Count the fraction in capital before payment and record its $4.80 loss at payment."""
    market = _spin_off_market(130.0)
    days = market.opens.index
    account = Account(market, strategy=True)
    result = account.run([_event(days[0], "GE", 1)])
    daily = result["daily"]
    for idx in range(5, 8):
        assert daily[idx]["cash_receivable"] == pytest.approx(43.20)
        assert daily[idx]["exposure_capital"] - daily[idx]["insider_value"] == pytest.approx(
            daily[idx]["spy_value"] + 41.60 + 43.20
        )
        assert daily[idx]["tax_reserve"] == pytest.approx(41.60)
    assert daily[8]["cash_receivable"] == 0.0
    income = [event for event in account.book.events if event.kind == "qualified_dividend"]
    assert sum(event.payload["amount"] for event in income) == pytest.approx(208.0)
    (cash_sale,) = [
        event for event in account.book.events if event.kind == "sell" and event.date == days[8]
    ]
    assert cash_sale.payload["proceeds"] == pytest.approx(43.20)
    assert cash_sale.payload["gain"] == pytest.approx(-4.80)
    assert cash_sale.payload["term"] == "ST"


def test_unopened_parent_position_gets_nothing() -> None:
    """A missing GE open cancels the signal and earns no Wabtec entitlement."""
    market = _spin_off_market()
    days = market.opens.index
    market.opens.at[days[0], "GE"] = float("nan")
    account = Account(market, strategy=True)
    result = account.run([_event(days[0], "GE", 1)])
    baseline = Account(replace(market, spin_offs=()), strategy=True).run([])
    assert result["decisions_summary"] == {"missing_entry_open": 1}
    assert result["daily"] == baseline["daily"]
    assert result["tax_ledger_events"] == baseline["tax_ledger_events"]


def test_child_shares_leave_with_the_parent_exit_and_use_no_slot() -> None:
    """Sell exactly two delivered shares at the same close as GE with both charges."""
    market = _spin_off_market()
    days = market.opens.index
    account = Account(market, strategy=True)
    result = account.run([_event(days[0], "GE", 1)])
    (child,) = [fill for fill in result["fills"] if fill["symbol"] == "WAB"]
    (parent,) = [
        fill for fill in result["fills"] if fill["symbol"] == "GE" and fill["side"] == "sell"
    ]
    assert child["side"] == "sell"
    assert child["day"] == parent["day"] == days[125]
    assert child["quantity"] == 2.0
    assert child["cost"] == pytest.approx(0.15996)
    assert result["daily"][4]["positions"] == result["daily"][5]["positions"] == 1
    assert account.book.quantity("WAB") == 0.0


def test_child_dividend_after_exit_arrives_once() -> None:
    """Earn $0.24 on the two shares and collect it once after their exit."""
    market = _spin_off_market()
    days = market.opens.index
    action = Distribution("WAB", days[123], days[128], 0.12, True)
    account = Account(replace(market, distributions=(action,)), strategy=True)
    result = account.run([_event(days[0], "GE", 1)])
    (cash,) = [
        event
        for event in account.book.events
        if event.kind == "qualified_dividend" and event.date >= days[123]
    ]
    assert cash.date == days[128]
    assert cash.payload["amount"] == pytest.approx(0.24)
    assert result["daily"][127]["cash_receivable"] == pytest.approx(0.24)
    assert result["daily"][128]["cash_receivable"] == 0.0


def test_wash_sale_defers_loss_for_a_child_buy_eight_days_after_exit() -> None:
    """A $20 loss offsets short-term gains until a replacement purchase restores the tax."""
    day = pd.Timestamp("2020-02-06", tz="UTC")
    book = StudyBook(TaxParams(0.37, 0.20), cash=1_000.0)
    book.buy("SPY", 1.0, 100.0, day)
    book.sell("SPY", 1.0, 200.0, day + pd.Timedelta(days=1))
    book.receive_in_kind("WAB", 2.0, 80.0, day + pd.Timedelta(days=2))
    assert book.reserve() == pytest.approx(69.0)
    exit_day = day + pd.Timedelta(days=60)
    book.sell("WAB", 2.0, 70.0, exit_day)
    assert book.reserve() == pytest.approx(61.60)
    book.buy("WAB", 2.0, 70.0, exit_day + pd.Timedelta(days=8))
    assert book.reserve() == pytest.approx(69.0)
    (wash,) = [event for event in book.events if event.kind == "wash_adjustment"]
    assert wash.payload["disallowed"] == pytest.approx(20.0)


def test_child_value_is_not_counted_before_the_ex_day() -> None:
    """The prior GE close carries the entitlement and the ex-day close adds $160 of WAB."""
    market = _spin_off_market()
    days = market.opens.index
    market.closes.loc[: days[4], "WAB"] = 999.0
    account = Account(market, strategy=True)
    result = account.run([_event(days[0], "GE", 1)])
    assert result["daily"][4]["insider_value"] == pytest.approx(10_000.0)
    assert result["daily"][5]["insider_value"] == pytest.approx(10_160.0)


def test_spy_arm_never_sells_spy_for_spin_off_reserve_funding() -> None:
    """Buy-and-hold SPY never triggers a spin-off tax-funding sale even if reserve exceeds cash."""
    market = _market("GE", "WAB", size=10)
    days = market.opens.index
    action = score_book.SpinOff("GE", "WAB", days[5], 0.02, 80.0, 72.0, days[8])
    market = replace(market, spin_offs=(action,))
    account = Account(market, strategy=False)
    prior = days[0] - pd.Timedelta(days=1)
    account.book.buy("SPY", 1000.0, 100.0, prior)
    account.book.receive_in_kind("PRE", 1.0, 100.0, prior)
    result = account.run(())
    assert [fill for fill in result["fills"] if fill["reason"] == "fund_tax"] == []
    assert [fill["reason"] for fill in result["fills"]] == ["terminal_sale"]


def test_final_value_includes_preclose_entitlement_paid_after_last_sale() -> None:
    """Settle an earned distribution without adding a price or fill beyond the end."""
    market = _market(size=2)
    first, last = market.opens.index
    action = Distribution("SPY", last, last + pd.Timedelta(days=10), 2.0, False)
    market = Market(market.opens, market.closes, {}, (action,))
    result = Account(market, strategy=False).run([])
    quantity = START_CASH / _fill_price(100, buy=True)
    assert [fill["day"] for fill in result["fills"]] == [first, last]
    assert result["daily"][-1]["date"] == last
    assert result["metrics"]["after_costs_and_taxes"]["terminal_value"] == pytest.approx(
        quantity * (_fill_price(100, buy=False) + 2 * (1 - 0.37))
    )


def test_near_open_counts_only_admitted_entries() -> None:
    """Report accepted entries at or within 30 minutes without a second run."""
    market = _market("ABC", "DEF")
    days = market.opens.index
    result = Account(market, strategy=True).run(
        [
            _event(days[1], "ABC", 1, minutes=30),
            _event(days[2], "ABC", 1, minutes=1),
            _event(days[3], "DEF", 2, minutes=31),
        ]
    )
    assert [row["symbol"] for row in result["near_open_entries"]] == ["ABC"]
    assert result["near_open_entry_share"] == 0.5


def test_real_input_gate_does_not_call_a_book_without_distribution_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use only the retained event records, with database readers replaced by fixture objects."""
    folder = study_dir(__file__)
    symbols = _symbols(folder)
    calendar = _coverage(folder)["spy_coverage"]["combined"]
    monkeypatch.setattr(driver, "_historical_price_schema", lambda _: {"yahoo_observations": {}})
    monkeypatch.setattr(
        driver,
        "stock_coverage",
        lambda *_: {"verified_exact_as_traded_opens": 0, "verified_cash_distribution_coverage": 0},
    )
    monkeypatch.setattr(
        driver, "verify_spy", lambda *_: SpyInputs(pd.DataFrame(), [], {"passed": False})
    )
    monkeypatch.setattr(
        driver,
        "membership_source",
        lambda *_, **__: SimpleNamespace(
            provenance=lambda: {"membership_sha256": driver.MEMBERSHIP_SHA},
            members_asof=lambda _: symbols,
        ),
    )
    monkeypatch.setattr(driver, "load_bars", lambda *_, **__: _bars(folder))
    monkeypatch.setattr(driver, "spy_coverage", lambda *_, **__: calendar)
    monkeypatch.setattr(driver, "ended_spans", lambda _: {})

    def stop(*_: Any) -> None:
        """Raise if the price-basis check lets the real scoring function run."""
        pytest.fail("Ledger was called without distribution evidence")

    monkeypatch.setattr(driver, "_score_verified", stop)
    monkeypatch.setattr(driver, "verified_stock_inputs", lambda *_: _verification(120, 120))
    args: Namespace = driver.build_parser().parse_args(
        [
            "--eval-start",
            driver.EVAL_START,
            "--eval-end",
            driver.EVAL_END,
            "--spy-distributions",
            "synthetic.xlsx",
        ]
    )
    record = driver.run_score(args, folder)
    assert record["status"] == "blocked_before_scoring"
    assert record["performance"] is None
    assert record["scoring_runs"] == 0
    assert len(record["failed_checks"]) == 2
    assert len(record["input_checks"]["coverage_near_open_possible_entries"]) == 4


def _coverage(folder: Path) -> dict[str, Any]:
    """Load the small pinned filing artifact, with no live data access."""
    return json.loads((folder / "_event_coverage.json").read_text(encoding="utf-8"))


def _symbols(folder: Path) -> set[str]:
    """Stand in for the pinned membership reader using the recorded eligible tickers."""
    return {event["symbol"] for event in _coverage(folder)["events"]}


def _bars(folder: Path) -> SimpleNamespace:
    """Provide the pinned provenance and one synthetic source flag, without market prices."""
    provenance = _coverage(folder)["provenance"]["prices"]["combined"]
    index = pd.MultiIndex.from_tuples([(date(2015, 1, 2), "SPY")], names=["date", "symbol"])
    return SimpleNamespace(
        provenance=provenance,
        flags=pd.DataFrame({"source": ["yfinance"]}, index=index),
        symbols=["SPY"],
    )


def _verification(prices: int, unverified_actions: int = 0) -> VerifiedStockInputs:
    """Make a measured synthetic gate result for the scorer dispatch tests."""
    document = json.loads((study_dir(__file__) / "_stock_price_gap_recovery.json").read_text())
    rows = [row for row in document["events"] if row["execution_price_pair_verified"]][:prices]
    return VerifiedStockInputs(
        pd.DataFrame(),
        pd.DataFrame(),
        rows,
        [],
        {
            "possible_entries": 146,
            "verified_execution_price_pairs": prices,
            "unresolved_exits": 0,
            "action_bundle_error": None,
            "unverified_holding_action_coverage": unverified_actions,
            "passed": prices >= 120 and not unverified_actions,
        },
    )


@pytest.mark.parametrize(
    ("prices", "unverified_actions", "preflight_only", "expected"),
    [
        (119, 0, False, "blocked_before_scoring"),
        (120, 1, False, "blocked_before_scoring"),
        (120, 0, True, "preflight_passed"),
        (120, 0, False, "scored"),
    ],
)
def test_only_passing_inputs_outside_preflight_reach_score(
    monkeypatch: pytest.MonkeyPatch,
    prices: int,
    unverified_actions: int,
    preflight_only: bool,
    expected: str,
) -> None:
    """Exercise the production gate with synthetic verification and a scoring spy."""
    folder = study_dir(__file__)
    symbols = _symbols(folder)
    calendar = _coverage(folder)["spy_coverage"]["combined"]
    monkeypatch.setattr(driver, "_historical_price_schema", lambda _: {"yahoo_observations": {}})
    monkeypatch.setattr(driver, "stock_coverage", lambda *_: {"verified_exact_as_traded_opens": 0})
    monkeypatch.setattr(driver, "ended_spans", lambda _: {})
    monkeypatch.setattr(driver, "spy_coverage", lambda *_, **__: calendar)
    monkeypatch.setattr(
        driver,
        "verify_spy",
        lambda *_: SpyInputs(pd.DataFrame({"open": [], "close": []}), [], {"passed": True}),
    )
    monkeypatch.setattr(
        driver,
        "membership_source",
        lambda *_, **__: SimpleNamespace(
            provenance=lambda: {"membership_sha256": driver.MEMBERSHIP_SHA},
            members_asof=lambda _: symbols,
        ),
    )
    monkeypatch.setattr(driver, "load_bars", lambda *_, **__: _bars(folder))
    calls = []
    spin_off = _spin_off_market().spin_offs[0]
    spin_off_path = Path("synthetic-spin-offs.json")

    def verified_inputs(*args: Any) -> VerifiedStockInputs:
        """Check the parsed bundle path reaches input verification."""
        assert args[-1] == (spin_off_path if expected == "scored" else None)
        result = _verification(prices, unverified_actions)
        return replace(result, spin_offs=(spin_off,)) if args[-1] is not None else result

    monkeypatch.setattr(driver, "verified_stock_inputs", verified_inputs)

    def score_spy(market: Market, entries: list[Entry]) -> dict[str, Any]:
        """Record dispatch without executing the strategy."""
        calls.append((market, entries))
        assert len(entries) == 120
        assert market.spin_offs == (spin_off,)
        return {}

    monkeypatch.setattr(score_book, "score", score_spy)
    args = driver.build_parser().parse_args(
        [
            "--eval-start",
            driver.EVAL_START,
            "--eval-end",
            driver.EVAL_END,
            "--spy-distributions",
            "synthetic.xlsx",
            *(["--preflight-only"] if preflight_only else []),
            *(["--spin-offs", str(spin_off_path)] if expected == "scored" else []),
        ]
    )
    record = driver.run_score(args, folder)
    assert record["status"] == expected
    assert record["scoring_runs"] == len(calls) == (expected == "scored")
    if expected != "scored":
        assert record["performance"] is None


@pytest.mark.parametrize(
    ("missing", "reason", "disposition"),
    [
        ("entry", "yahoo_exact_open_missing", "cancelled_open"),
        ("exit", "yahoo_exact_exit_close_missing", "unresolved_exit"),
    ],
)
def test_missing_execution_prices_use_exact_sessions(
    monkeypatch: pytest.MonkeyPatch, missing: str, reason: str, disposition: str
) -> None:
    """A verified open without its planned close prevents a clean score."""
    dates = pd.bdate_range("2020-03-19", periods=126, tz="UTC")
    event, row = _price_row(dates)
    if missing == "entry":
        row["entry"].update(yahoo_open=None, candidate_as_traded_open=None)
    else:
        row["exit"]["yahoo_close"] = None
    row.update(exclusion_reason=reason, execution_price_pair_verified=False)
    monkeypatch.setattr(inputs, "POSSIBLE_ENTRIES", 1)
    verified, exclusions = inputs._price_rows(
        {"events": [row], "checks": {"execution_price_pairs_verified": 0}},
        [event],
        dates,
        {},
    )
    assert verified == []
    assert exclusions[0]["disposition"] == disposition


def _price_row(dates: pd.DatetimeIndex) -> tuple[dict[str, Any], dict[str, Any]]:
    """Make an identity and endpoint record on a nominal unit-share basis."""
    entry, exit_day = dates[0].date().isoformat(), dates[-1].date().isoformat()
    opening = (dates[0] + pd.Timedelta(hours=14)).isoformat()
    event = {
        "issuer_cik": 1,
        "symbol": "ABC",
        "public_day": entry,
        "purchases": [{"accession": "abc"}],
        "entry_day": entry,
        "entry_open_utc": opening,
        "scheduled_exit_day": exit_day,
        "exit_day": exit_day,
        "ended_day_no_successor": None,
    }
    quote = {
        "yahoo_close": 100.0,
        "yahoo_chart_timestamp": opening,
        "share_adjustment_factor": 1.0,
        "yahoo_close_in_candidate_traded_units": 100.0,
        "crsp_close": 100.0,
        "basis_adjusted_relative_difference": 0.0,
    }
    return event, {
        **inputs.entry_identity(event, event),
        "index": 0,
        "crsp_permno": 12,
        "entry": {**quote, "yahoo_open": 100.0, "candidate_as_traded_open": 100.0},
        "exit": {**quote, "yahoo_chart_timestamp": dates[-1].isoformat()},
        "both_linked_closes": True,
        "basis_adjusted_closes_match": True,
        "yahoo_later_share_adjustments": [],
        "exclusion_reason": None,
        "execution_price_pair_verified": True,
    }


@pytest.mark.parametrize(
    "invalid", ["reused_ticker", "duplicate", "unknown_source", "missing_pay_date", "source_hash"]
)
def test_cash_evidence_requires_the_dated_security_source_and_payment(
    tmp_path: Path, invalid: str
) -> None:
    """Reject a duplicate or unverified payment even if its ticker and ex-date match."""
    source = tmp_path / "issuer.txt"
    source.write_text("fixture: March 20 ex-date, May 4 payment date, USD 1.00 per share")
    dates = pd.bdate_range("2020-03-19", periods=3, tz="UTC")
    _, row = _price_row(dates)
    action = {
        "issuer_cik": 1,
        "crsp_permno": 12,
        "symbol": "ABC",
        "kind": "cash",
        "ex_day": "2020-03-20",
        "pay_day": "2020-05-04",
        "per_share": 1.0,
        "source_id": "issuer",
        "locator": "row 1",
    }
    evidence = {
        "price_recovery_sha256": "price-hash",
        "sources": [
            {
                **file_record(source),
                "id": "issuer",
                "url": "https://issuer.example/payouts",
            }
        ],
        "holdings": [],
        "actions": [action],
    }
    assert inputs._accounting_bundle(evidence, [row], "price-hash")[1][(1, 12, "ABC")] == [action]
    if invalid == "reused_ticker":
        action["crsp_permno"] = 13
    elif invalid == "duplicate":
        evidence["actions"].append(dict(action))
    elif invalid == "unknown_source":
        action["source_id"] = "missing"
    elif invalid == "missing_pay_date":
        action.pop("pay_day")
    else:
        source.write_text("changed after capture")
    with pytest.raises(ValueError, match="unmatched|payment date|fingerprint"):
        inputs._accounting_bundle(evidence, [row], "price-hash")


def test_known_price_only_spin_off_stays_blocked_and_cash_reconciles() -> None:
    """A matched price factor cannot account for the shares received in a spin-off."""
    dates = pd.bdate_range("2020-03-19", periods=3, tz="UTC")
    _, row = _price_row(dates)
    first, middle, last = dates.strftime("%Y-%m-%d")
    adjustment = {
        "date": last,
        "ratio": 1.25,
        "independent_price_adjustment": {"event_type": "spin_off"},
    }
    row["yahoo_later_share_adjustments"] = [adjustment]
    row["entry"].update(
        share_adjustment_factor=1.25,
        crsp_close=125.0,
        yahoo_close_in_candidate_traded_units=125.0,
        candidate_as_traded_open=125.0,
    )
    bars = {
        day: {
            "open": 100.0,
            "close": 100.0,
            "adjusted_close": 99.0 if day == first else 100.0,
            "chart_timestamp": row["entry"]["yahoo_chart_timestamp"]
            if day == first
            else row["exit"]["yahoo_chart_timestamp"],
            "cash_dividend": 1.0 if day == middle else 0.0,
            "chart_cash_dividend": 1.0 if day == middle else 0.0,
        }
        for day in (first, middle, last)
    }
    marks, issues, observations = inputs._verify_holding(
        row,
        dates,
        bars,
        [adjustment],
        [{"ex_day": middle, "kind": "cash", "per_share": 1.0}],
    )
    assert marks[first] == (125.0, 125.0)
    assert marks[last] == (100.0, 100.0)
    assert issues == [f"{last}: spin_off (provider price factor 1.25)"]
    assert observations[0]["provider_cash_basis"] == "as_traded"
    _, issues, _ = inputs._verify_holding(row, dates, bars, [adjustment], [])
    assert f"{middle}: independent cash amount and payable date unverified" in issues


def test_lot_split_changes_shares_and_preserves_total_basis() -> None:
    """Use the shared tax-lot operation for an actual 2-for-1 share split."""
    day = pd.Timestamp("2020-02-03", tz="UTC")
    book = StudyBook(TaxParams(0.37, 0.20), cash=1_000.0)
    book.buy("ABC", 10, 100.0, day)
    book.split("ABC", 2.0, day + pd.Timedelta(days=1))
    assert book.quantity("ABC") == 20
    book.sell("ABC", 20, 50.0, day + pd.Timedelta(days=2))
    assert book.events[-1].payload["gain"] == pytest.approx(0.0)


def test_cash_basis_uses_provider_mills_only_where_observed() -> None:
    """Keep the independently sourced amount when the provider rounds to mills."""
    assert inputs._provider_cash_basis(0.468, 0.4675, 1.0) == "as_traded_rounded"
    assert inputs._provider_cash_basis(0.468, 0.4674, 1.0) is None
    assert inputs._provider_cash_basis(1.558317, 1.63, 1.046) == "share_restated"


def test_ended_holding_requires_the_exact_combined_last_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early sale must use the combined marker for an ended security with no successor."""
    dates = pd.bdate_range("2020-03-19", periods=126, tz="UTC")
    event, row = _price_row(dates)
    ended = dates[50].date()
    for item in (event, row):
        item.update(exit_day=ended.isoformat(), ended_day_no_successor=ended.isoformat())
    document = {"events": [row], "checks": {"execution_price_pairs_verified": 1}}
    monkeypatch.setattr(inputs, "POSSIBLE_ENTRIES", 1)
    assert inputs._price_rows(document, [event], dates, {"ABC": ended}) == ([row], [])
    with pytest.raises(ValueError, match="exact session differs"):
        inputs._price_rows(document, [event], dates, {})
