"""Check the registered portfolio and input gates against hand-computable examples."""

from __future__ import annotations

import json
from argparse import Namespace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import insider_score as driver
import pandas as pd
import pytest
from insider_amended_inputs import SpyInputs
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
from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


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


def test_verified_price_factors_must_cover_every_stored_quote() -> None:
    """A raw-basis claim without the actual date-level conversion blocks scoring."""
    market = _market(size=2)
    sessions = market.opens.index
    bars = SimpleNamespace(
        provenance={"bars_sha256": "quote-sha"},
        symbols=["ABC"],
        open=market.opens.rename(columns={"SPY": "ABC"}),
        close=market.closes.rename(columns={"SPY": "ABC"}),
    )
    evidence: dict[str, Any] = {
        "eval_start": driver.EVAL_START,
        "eval_end": driver.EVAL_END,
        "combined_bars_sha256": "quote-sha",
        "price_basis": "as_traded_excluding_cash_distributions",
        "distribution_coverage": "complete",
        "sources": ["synthetic source"],
        "verification": "hand checked",
        "symbols": ["ABC"],
        "price_factors": {"ABC": {sessions[0].isoformat(): 2.0}},
    }
    with pytest.raises(ValueError, match="1 price rows"):
        driver._cash_basis(bars, sessions, evidence)
    evidence["price_factors"]["ABC"][sessions[1].isoformat()] = 1.5
    opens, closes = driver._cash_basis(bars, sessions, evidence)
    assert opens["ABC"].tolist() == closes["ABC"].tolist() == [200.0, 150.0]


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

    def stop(*_: Any) -> None:
        """Raise if the price-basis check lets the real scoring function run."""
        pytest.fail("Ledger was called without distribution evidence")

    monkeypatch.setattr(driver, "_score_verified", stop)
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
    assert len(record["failed_checks"]) == 3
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
