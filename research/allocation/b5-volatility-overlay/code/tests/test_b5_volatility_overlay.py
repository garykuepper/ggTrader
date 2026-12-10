"""Tests for the b5-volatility-overlay study: write the failing test first."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from volatility_signal import EASTERN, DatedReturn, build_frozen_prefix, nyse_sessions_between

from ggTrader.engine import stats as engine_stats
from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import _verify_ledger, capture_raw, ledger_pin, select_revision
from ggTrader.lab.etf_provider_adapter import (
    B5SessionBundle,
    SessionActions,
    apply_b5_session_to_caller,
    resolve_b5_session_bundle,
)
from ggTrader.lab.research_accounting_caller import DurableCaller
from ggTrader.utils.study import load_driver, study_dir

pytestmark = pytest.mark.study

MODULE = importlib.import_module("b5_volatility_overlay")


def test_run_study_is_defined() -> None:
    assert callable(MODULE.run_study)


def _at(day: str, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime.combine(date.fromisoformat(day), time(hour, minute, second), EASTERN)


def _decision(day: str, spy: str, bil: str) -> Any:
    return MODULE.CloseDecision(
        date.fromisoformat(day), _at(day, 20, 30), (Decimal(spy), Decimal(bil)), _at(day, 20, 15)
    )


def _bundle(
    day: str,
    spy: tuple[float, float] = (100, 100),
    bil: tuple[float, float] = (100, 100),
    morning: SessionActions = SessionActions((), (), (), ()),
) -> B5SessionBundle:
    return B5SessionBundle(
        date.fromisoformat(day),
        _at(day, 9),
        _at(day, 20, 30),
        {"fixture": "b5-hand-cases"},
        {"SPY": spy, "BIL": bil},
        morning,
        SessionActions((), (), (), ()),
    )


def _caller(
    root: Path, day: str, cash: float, lots: list[dict[str, Any]] | None = None
) -> DurableCaller:
    opening = {
        "kind": "cash",
        "cash": cash,
        "source_pin": "b5-hand-cases",
        "tax_rates": {"st_rate": 0.37, "lt_rate": 0.20},
    }
    if lots is not None:
        opening.update(
            kind="lots",
            start=day,
            lots=lots,
            complete_opening=True,
            no_prior_tax_or_pending_wash=True,
            no_prior_wash_adjustments=True,
        )
    return DurableCaller.create(
        root / "caller.json",
        root / "journal.json",
        journal,
        opening,
        {"version": 26, "events": [], "cost_required": True, "dynamic_actions": True},
    )


def _command(kind: str, **values: Any) -> dict[str, Any]:
    return {"kind": kind, "inputs": {"source_pin": "b5-hand-cases", **values}}


def _usd(value: float) -> Any:
    return pytest.approx(value, abs=1e-9, rel=0)


def test_b5_three_arm_fixture_reconciles_to_precommitted_hand_case_h(tmp_path: Path) -> None:
    result = MODULE.run_fixture_study(tmp_path, "2027-07-29", "2027-09-30", "2028-06-30")
    assert result["pair"] == ["SPY", "BIL"]
    assert result["manifest_version"] == 26
    assert result["eval_start"] == "2027-07-29"
    assert result["eval_end"] == "2027-09-30"
    assert result["settlement_cutoff"] == "2028-06-30T23:59:59-04:00"
    expected = {
        "overlay": (999.14978750, 1139.92255630, 1097.02486079, 2.531967, 56.44317221),
        "monthly_75_25": (999.099775, 1238.04976250, 1150.42443465, 2.119945, 86.45562035),
        "spy_buy_hold": (999.099775, 1287.099775, 1181.665942525, 2.06993250, 104.264124975),
    }
    sessions = nyse_sessions_between(date(2027, 7, 29), date(2027, 9, 30))
    assert set(result["arms"]) == set(expected)
    for name, (initial, score, settled, costs, tax) in expected.items():
        arm = result["arms"][name]
        assert [row["day"] for row in arm["daily_marks"]] == [day.isoformat() for day in sessions]
        assert arm["daily_marks"][0]["value"] == _usd(initial)
        assert arm["scoring_mark"]["value"] == _usd(score)
        assert arm["settled_terminal_cash"] == _usd(settled)
        assert arm["metrics"]["costs"] == _usd(costs)
        assert arm["metrics"]["taxes"] == _usd(tax)
        assert arm["unpaid_tax"] == 0
        assert arm["settlement_day"] == "2028-01-10"
    assert result["descriptive_only"] is True


def test_b5_causal_preopen_freeze_and_gap_shortfall_cancels_buys_or_fails_closed(
    tmp_path: Path,
) -> None:
    # Case (e): change only the BIL open across the three independently opened books.
    for opening, marked, settled in (
        (101, 194.8993384525, 190.7990196975),
        (50.25, 101.499525125, 101.398550375),
        (49.95, None, None),
    ):
        root = tmp_path / str(opening)
        root.mkdir()
        caller = _caller(root, "2026-12-30", 0.27006750)
        day = "2026-12-30"
        caller.transact("interest", _command("interest", day=day, amount=270))
        caller.transact(
            "buy",
            _command("fill", day=day, symbol="BIL", qty=3, side="buy", price=90, cost=0.27006750),
        )
        previous = "2026-12-31"
        apply_b5_session_to_caller(
            caller,
            _bundle(previous, (0.05, 0.05), (101, 101)),
            [
                _command("assess_year", day=previous, year=2026),
                _command("mark", day=previous, prices={"BIL": 101}),
            ],
        )
        before = caller.read()
        assert before["unpaid_tax"] == _usd(99.90)
        day = "2027-01-04"
        decisions = _decision(previous, "0.05", "101")
        bundle = _bundle(day, (0.05, 0.05), (opening, 101))
        if marked is None:
            with pytest.raises(ValueError, match="unpaid tax"):
                MODULE.execute_session(
                    caller, bundle, decisions, spy_weight=Decimal("0.0003"), liquidate=True
                )
            assert caller.read() == before
            continue
        result = MODULE.execute_session(
            caller, bundle, decisions, spy_weight=Decimal("0.0003"), liquidate=True
        )
        assert result["frozen_quantities"] == {"SPY": 1, "BIL": -2}
        assert result["opening_quantities"] == {"SPY": int(opening == 101), "BIL": -2}
        assert result["scoring_mark"]["value"] == _usd(marked)
        assert result["settled_terminal_cash"] == _usd(settled)


def test_b5_netting_never_buys_and_sells_same_ticker_at_one_open(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        "2026-12-30",
        0,
        [{"id": "bil", "symbol": "BIL", "qty": 3, "basis": 90, "date": "2026-12-29"}],
    )
    day = "2026-12-30"
    caller.transact("interest", _command("interest", day=day, amount=270))
    caller.transact(
        "buy",
        _command("fill", day=day, symbol="SPY", qty=27, side="buy", price=9.99, cost=0.2697974325),
    )
    previous = "2026-12-31"
    distribution = {
        "event_id": "unobserved",
        "instrument": "BIL",
        "per_share": 200,
        "ex_date": previous,
        "pay_date": previous,
    }
    bundle = _bundle(
        previous,
        (0.15, 0.15),
        (101, 101),
        SessionActions((), (distribution,), (), ()),
    )
    apply_b5_session_to_caller(
        caller,
        bundle,
        [
            _command(
                "entitle",
                ident="unobserved",
                economic_id="unobserved",
                issuer="ric_in_year",
                symbol="BIL",
                per_share=200,
                ex_date=previous,
                pay_date=previous,
            ),
            _command("assess_year", day=previous, year=2026),
            _command("mark", day=previous, prices={"SPY": 0.15, "BIL": 101}),
        ],
    )
    # The receivable increases the BIL target. One BIL funds tax plus reserve
    # at the prior closes. The SPY opening gap leaves enough cash to rebuy BIL.
    result = MODULE.execute_session(
        caller,
        _bundle("2027-01-04", (20, 0.15), (101, 101)),
        _decision(previous, "0.15", "101"),
        spy_weight=Decimal("0"),
    )
    assert result["frozen_quantities"] == {"SPY": -27, "BIL": -1}
    assert result["opening_quantities"] == {"SPY": -27, "BIL": -1}
    assert result["cash"] > 2 * 101 * 1.00100025
    assert result["unpaid_tax"] == 0
    assert [row["payload"]["symbol"] for row in result["audit"] if row["kind"] == "buy"] == ["SPY"]


def test_b5_stale_opening_orders_cannot_append_to_a_new_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prior, day = "2027-09-27", "2027-09-28"
    caller = _caller(tmp_path, prior, 1000)

    def intervene(
        pinned: DurableCaller, bundle: B5SessionBundle, commands: list[dict[str, Any]]
    ) -> Any:
        caller.transact("intervening", _command("interest", day=prior, amount=10))
        return apply_b5_session_to_caller(pinned, bundle, commands)

    monkeypatch.setattr(MODULE, "apply_b5_session_to_caller", intervene)
    with pytest.raises(ValueError, match="journal changed"):
        MODULE.execute_session(
            caller, _bundle(day), _decision(prior, "100", "100"), spy_weight=Decimal("0.5")
        )
    assert caller.read()["cash"] == 1010
    assert "mark" not in caller.read()


def _record_prices(root: Path, day: str, available: datetime, spy_close: int = 102) -> None:
    for symbol, close in (("SPY", spy_close), ("BIL", 100)):
        capture_raw(
            root,
            instrument=symbol,
            record_kind="price",
            source="massive",
            source_id=day,
            observed_at=available,
            raw=json.dumps({"session_date": day, "adjusted": False, "o": 100, "c": close}).encode(),
        )


def _no_actions(capture: Path, day: str) -> None:
    for symbol in ("SPY", "BIL"):
        for stream in ("split", "distribution"):
            claim = {
                "stream": stream,
                "start_date": day,
                "end_date": day,
                "complete": True,
                "events": [],
            }
            capture_raw(
                capture,
                instrument=symbol,
                record_kind="action_coverage",
                source="massive",
                source_id=f"{stream}:{day}",
                observed_at=_at(day, 8),
                raw=json.dumps(claim).encode(),
            )


def test_b5_early_close_and_0900_fallback_signal_to_open(tmp_path: Path) -> None:
    prior, day = "2027-11-26", "2027-11-29"
    sessions = nyse_sessions_between(date(2026, 10, 26), date(2027, 11, 24))
    prefix = build_frozen_prefix(
        sessions, [0.01 if index % 21 == 0 else 0.0 for index in range(1, 273)]
    )
    for available, cutoff in (
        (_at(day, 9), _at(day, 9)),
        (_at(prior, 13, 1), _at(prior, 20, 30)),
        (_at(day, 9, 0, 1), None),
        (_at(prior, 12, 59, 59), None),
    ):
        root = tmp_path / available.isoformat()
        root.mkdir()
        caller = _caller(root, prior, 1000)
        capture = root / "capture"
        _record_prices(capture, prior, available)
        _no_actions(capture, prior)
        pin = ledger_pin(_verify_ledger(capture))
        before = caller.read()
        if available == _at(day, 9):
            # Check the late prior-session close when that session was itself scored.
            assert select_revision(
                capture,
                instrument="SPY",
                source="massive",
                source_id=prior,
                record_kind="price",
                decision_at=available,
                expected_pin=pin,
                prospective=True,
            )
            common = {
                "expected_pin": pin,
                "instruments": ("SPY", "BIL"),
                "session_date": date.fromisoformat(prior),
                "open_decision_at": _at(prior, 9),
            }
            with pytest.raises(ValueError, match="no matching revision"):
                resolve_b5_session_bundle(capture, close_decision_at=_at(prior, 20, 30), **common)
            with pytest.raises(ValueError, match="B5 cutoff must be 20:30"):
                resolve_b5_session_bundle(capture, close_decision_at=available, **common)
            with pytest.raises(ValueError, match="B5 cutoff must be 20:30"):
                apply_b5_session_to_caller(
                    caller,
                    replace(_bundle(prior), close_decision_at=available),
                    [_command("mark", day=prior, prices={})],
                )
            assert caller.read() == before
            scored = MODULE.resolve_scoring_bundles(capture, pin, (date.fromisoformat(prior),))[0]
            assert scored.price_decision_at == _at(day, 9)
            assert scored.close_decision_at == _at(prior, 20, 30)
            prior_decision = _decision("2027-11-24", "100", "100")
            marked = MODULE.execute_session(caller, scored, prior_decision, spy_weight=None)
            assert marked["mark"]["value"] == 1000
        if cutoff is None:
            with pytest.raises(ValueError):
                MODULE.resolve_close_decision(capture, pin, date.fromisoformat(prior))
            assert caller.read() == before
            continue
        decision = MODULE.resolve_close_decision(capture, pin, date.fromisoformat(prior))
        assert decision.cutoff == cutoff
        assert decision.available_at == available
        weight = MODULE.overlay_weight(
            prefix,
            [DatedReturn(date.fromisoformat(prior), available, 0.02)],
            decision,
            {},
        )
        assert float(weight) == pytest.approx(0.25)
        split = {"instrument": "BIL", "ratio": 2, "available_at": available}
        bundle = _bundle(day, (100, 100), (50, 50), SessionActions((split,), (), (), ()))
        result = MODULE.execute_session(caller, bundle, decision, spy_weight=weight, liquidate=True)
        assert result["opening_quantities"] == {"SPY": 2, "BIL": 14}
        assert result["scoring_mark"]["value"] == _usd(999.099775)
        assert result["settled_terminal_cash"] == _usd(998.20)


def test_b5_presale_scoring_mark_separated_from_settled_terminal_cash(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        "2027-09-27",
        150,
        [
            {"id": "spy", "symbol": "SPY", "qty": 2, "basis": 80, "date": "2025-10-01"},
            {"id": "bil", "symbol": "BIL", "qty": 1, "basis": 90, "date": "2026-09-20"},
        ],
    )
    ex, pay, end = "2027-09-28", "2027-09-29", "2027-09-30"
    entitlement = {
        "event_id": "g",
        "instrument": "BIL",
        "per_share": 2,
        "ex_date": ex,
        "pay_date": pay,
    }
    bundles = (
        _bundle(ex, morning=SessionActions((), (entitlement,), (), ())),
        _bundle(pay),
        _bundle(end, (100, 110)),
    )
    for bundle, previous in zip(bundles, ("2027-09-27", ex, pay), strict=True):
        day = bundle.session_date.isoformat()
        result = MODULE.execute_session(
            caller,
            bundle,
            _decision(previous, "100", "100"),
            spy_weight=Decimal("0.70") if day == end else None,
            liquidate=day == end,
        )
        if day != end:
            assert result["mark"]["value"] == _usd(452)
            assert result["cash"] == 150
    score = result["scoring_mark"]
    assert score["value"] == _usd(481.899975)
    assert score["provisional"] is True
    assert result["cash"] == _usd(479.47008250)
    observed = "2027-10-01"
    receipt = {
        "event_id": "g",
        "instrument": "BIL",
        "actual_date": pay,
        "receipt_id": "g-deposit",
        "available_at": _at(observed, 8, 45),
    }
    day = "2028-01-10"
    facts = {
        "source": "state_street",
        "revision": "g-ici",
        "available": day,
        "eligible_fraction": 0.0,
        "ordinary": True,
    }
    classification = {
        "event_id": "g",
        "instrument": "BIL",
        "source": "state_street",
        "revision": "g-ici",
        "available_at": _at(day, 8, 45),
        "tax_year": 2027,
        "classification": facts,
    }
    final = MODULE.settle_terminal(
        caller,
        (
            _bundle(observed, morning=SessionActions((), (), (receipt,), ())),
            _bundle("2027-12-31"),
            _bundle("2028-01-03"),
            _bundle(day, morning=SessionActions((), (), (), (classification,))),
        ),
    )
    assert final["scoring_mark"] == score
    assert final["settled_terminal_cash"] == _usd(463.171765575)
    assert score["value"] - final["settled_terminal_cash"] == _usd(18.728209425)


def test_b5_exposure_mismatch_beyond_5pp_sets_descriptive_only_flag() -> None:
    metrics = load_driver(study_dir(__file__) / "code" / "b5_overlay_metrics.py")
    at_boundary = metrics.summarize_arm(
        [99.0, 101.0], [0.50, 0.50], opening_wealth=100.0, comparator_exposure=0.55
    )
    beyond = metrics.summarize_arm(
        [99.0, 101.0], [0.49, 0.49], opening_wealth=100.0, comparator_exposure=0.55
    )
    assert at_boundary["descriptive_only"] is False
    assert at_boundary["max_drawdown"] == _usd(-0.01)
    assert at_boundary["total_return"] == _usd(0.01)
    wealth = pd.Series([100.0, 99.0, 101.0], dtype=float)
    returns = wealth.pct_change(fill_method=None).fillna(0.0).iloc[1:]
    assert at_boundary["sharpe_252"] == _usd(float(engine_stats.sharpe(returns)))
    assert at_boundary["annualized_return"] == _usd(float(engine_stats.cagr(returns)))
    assert beyond["exposure_mismatch_pp"] == _usd(-6)
    assert beyond["descriptive_only"] is True


def test_b5_cli_help() -> None:
    path = study_dir(__file__) / "code" / "run.py"
    result = subprocess.run(
        [sys.executable, str(path), "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--eval-start",
        "--eval-end",
        "--settlement-cutoff",
        "--fixture",
        "--ledger-root",
        "--pin-file",
        "--frozen-prefix-file",
        "--opening-wealth",
        "--out",
    ):
        assert flag in result.stdout

    # CLI must require either --fixture or capture inputs and reject missing --out.
    bad_no_mode = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_no_mode.returncode != 0
    assert "--fixture" in bad_no_mode.stderr


def test_b5_cli_replays_pinned_prices_and_writes_provenance(tmp_path: Path) -> None:
    previous, start, end = "2027-11-24", "2027-11-26", "2027-11-29"
    capture = tmp_path / "capture"
    for day, available, close in (
        (previous, _at(previous, 20, 15), 100),
        (start, _at(end, 9), 102),
        (end, _at(end, 20, 15), 103),
    ):
        _no_actions(capture, day)
        _record_prices(capture, day, available, close)
    pin = ledger_pin(_verify_ledger(capture))
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin))
    sessions = nyse_sessions_between(date(2026, 10, 26), date.fromisoformat(previous))
    prefix = build_frozen_prefix(
        sessions, [0.01 if index % 21 == 0 else 0.0 for index in range(1, 273)]
    )
    prefix_path = tmp_path / "prefix.json"
    prefix_path.write_text(
        json.dumps(
            {
                "sessions": [str(day) for day in sessions],
                "returns": prefix.returns,
                "sha256": prefix.sha256,
            }
        )
    )
    output = tmp_path / "results.json"
    path = study_dir(__file__) / "code" / "run.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            start,
            "--eval-end",
            end,
            "--settlement-cutoff",
            end,
            "--ledger-root",
            str(capture),
            "--pin-file",
            str(pin_path),
            "--frozen-prefix-file",
            str(prefix_path),
            "--out",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text())
    assert payload["provenance"]["git_sha"]
    result = payload["result"]
    assert result["input_provenance"]["ledger_pin"] == pin
    assert result["input_provenance"]["frozen_prefix_sha256"] == prefix.sha256
    assert result["price_cutoffs"][start] == _at(end, 9).isoformat()
    for arm in result["arms"].values():
        assert [mark["day"] for mark in arm["daily_marks"]] == [start, end]
        assert arm["scoring_mark"]["day"] == end
        assert arm["settlement_day"] == end


def test_b5_bad_primary_price_cannot_be_hidden_by_fallback(tmp_path: Path) -> None:
    day, next_session = "2027-11-26", "2027-11-29"
    capture_raw(
        tmp_path,
        instrument="SPY",
        record_kind="price",
        source="massive",
        source_id=day,
        observed_at=_at(day, 20, 15),
        raw=json.dumps({"session_date": day, "adjusted": True, "o": 100, "c": 102}).encode(),
    )
    _record_prices(tmp_path, day, _at(next_session, 9))
    with pytest.raises(ValueError, match="adjusted=false"):
        MODULE.resolve_close_decision(
            tmp_path, ledger_pin(_verify_ledger(tmp_path)), date.fromisoformat(day)
        )


def _record_cross_year_spy_event(
    capture: Path,
    *,
    ex_day: str,
    pay_day: str,
    classify_day: str,
    declaration_day: str = "2023-12-20",
    record_day: str = "2023-12-29",
) -> None:
    ident = "spy-2023-dec"
    distribution_row = {
        "effective_date": ex_day,
        "ex_dividend_date": ex_day,
        "declaration_date": declaration_day,
        "record_date": record_day,
        "amount": 2.0,
        "cash_amount": 2.0,
        "tax_character": "unknown",
        "pay_date": pay_day,
    }
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="distribution",
        source="massive",
        source_id=ident,
        observed_at=_at(ex_day, 8),
        raw=json.dumps(distribution_row).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="payable_date",
        source="massive",
        source_id=ident,
        observed_at=_at(ex_day, 8),
        raw=json.dumps(
            {
                "event_id": ident,
                "payable_date": pay_day,
                "declaration_date": declaration_day,
                "record_date": record_day,
            }
        ).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="action_coverage",
        source="massive",
        source_id=f"distribution:{ex_day}",
        observed_at=_at(ex_day, 8),
        raw=json.dumps(
            {
                "stream": "distribution",
                "start_date": ex_day,
                "end_date": ex_day,
                "complete": True,
                "events": [ident],
            }
        ).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="action_coverage",
        source="massive",
        source_id=f"split:{ex_day}",
        observed_at=_at(ex_day, 8),
        raw=json.dumps(
            {
                "stream": "split",
                "start_date": ex_day,
                "end_date": ex_day,
                "complete": True,
                "events": [],
            }
        ).encode(),
    )
    for stream in ("split", "distribution"):
        capture_raw(
            capture,
            instrument="BIL",
            record_kind="action_coverage",
            source="massive",
            source_id=f"{stream}:{ex_day}",
            observed_at=_at(ex_day, 8),
            raw=json.dumps(
                {
                    "stream": stream,
                    "start_date": ex_day,
                    "end_date": ex_day,
                    "complete": True,
                    "events": [],
                }
            ).encode(),
        )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="receipt",
        source="state_street",
        source_id=f"{ident}-receipt",
        observed_at=_at(pay_day, 8, 45),
        raw=json.dumps(
            {
                "event_id": ident,
                "actual_date": pay_day,
                "receipt_id": f"{ident}-deposit",
                "revision": f"{ident}-rec-v1",
                "observed_per_share": 2.0,
            }
        ).encode(),
    )
    facts = {
        "source": "state_street",
        "revision": f"{ident}-ici-v1",
        "available": classify_day,
        "eligible_fraction": 0.80,
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="classification",
        source="state_street",
        source_id=f"{ident}-ici",
        observed_at=_at(classify_day, 8, 45),
        raw=json.dumps(
            {
                "event_id": ident,
                "character": "qualified",
                "revision": f"{ident}-ici-v1",
                "tax_year": 2023,
                "classification": facts,
            }
        ).encode(),
    )


def test_b5_run_study_capture_cross_year_ric_weekend_yearend_and_settlement(tmp_path: Path) -> None:
    prefix_end = date(2023, 12, 27)
    eval_start, eval_end_2023, eval_end_2024 = "2023-12-28", "2023-12-29", "2024-01-02"
    ex_day, pay_day, classify_day = "2023-12-29", "2024-01-05", "2024-02-27"
    capture = tmp_path / "capture"
    sessions = nyse_sessions_between(date(2022, 11, 25), prefix_end)
    assert len(sessions) == 273
    prefix = build_frozen_prefix(
        sessions, [0.01 if index % 10 == 0 else 0.0 for index in range(1, 273)]
    )
    all_days = nyse_sessions_between(prefix_end, date(2024, 2, 28))
    for index, session in enumerate(all_days):
        day = session.isoformat()
        _record_prices(capture, day, _at(day, 20, 15), 100 + (index % 2))
        if day == ex_day:
            _record_cross_year_spy_event(
                capture, ex_day=ex_day, pay_day=pay_day, classify_day=classify_day
            )
        else:
            _no_actions(capture, day)
    pin = ledger_pin(_verify_ledger(capture))

    # Case A: eval_end precedes weekend Dec 31 (2023-12-31 is Sunday); settlement crosses
    # year boundary, runs observe_ric on 2024-01-05, waits out 60-day holding window until
    # 2024-02-27 for classify_ric, and settles cleanly in CapturedSettlement.
    settle_result = MODULE.run_study(
        tmp_path / "settle_run",
        eval_start,
        eval_end_2023,
        "2024-02-28",
        ledger_root=capture,
        pin=pin,
        frozen_prefix=prefix,
    )
    for arm_name, arm in settle_result["arms"].items():
        assert arm["unpaid_tax"] == 0, arm_name
        assert arm["settlement_day"] == classify_day
        assert arm["metrics"]["taxes"] > 0

    # Case B: eval window crosses weekend Dec 31 (2023-12-29 -> 2024-01-02) inside _run_arm.
    bridge_result = MODULE.run_study(
        tmp_path / "bridge_run",
        eval_start,
        eval_end_2024,
        "2024-02-28",
        ledger_root=capture,
        pin=pin,
        frozen_prefix=prefix,
    )
    for arm_name, arm in bridge_result["arms"].items():
        assert arm["unpaid_tax"] == 0, arm_name
        assert arm["settlement_day"] == classify_day
        assert [row["day"] for row in arm["daily_marks"]] == [
            eval_start,
            eval_end_2023,
            eval_end_2024,
        ]

    # Non-session helper must reject real NYSE trading days and exercise all preflight guards.
    bad_dir = tmp_path / "bad_assess"
    bad_dir.mkdir()
    bad_caller = _caller(bad_dir, "2023-12-29", 100.0)
    with pytest.raises(ValueError, match="scheduled session"):
        MODULE._assess_non_session_year_end(bad_caller, date(2027, 12, 31))
    journal_path = str(bad_dir / "journal.json")
    valid_head = bad_caller.read()["head"]
    assess_cmd = _command("assess_year", year=2023, day="2023-12-31")
    with pytest.raises(ValueError, match="head mismatch"):
        MODULE._non_session_year_end_preflight(
            journal_path, "b5-assess:2023-12-31", assess_cmd, "bad-head"
        )
    with pytest.raises(ValueError, match="assess_year only"):
        MODULE._non_session_year_end_preflight(
            journal_path,
            "b5-mark:2023-12-31",
            _command("mark", day="2023-12-31", prices={}),
            valid_head,
        )
    MODULE._assess_non_session_year_end(bad_caller, date(2023, 12, 31))
    assessed_head = bad_caller.read()["head"]
    with pytest.raises(ValueError, match="Conflicting transaction ID"):
        MODULE._non_session_year_end_preflight(
            journal_path, "b5-assess:2023-12-31", assess_cmd, assessed_head
        )


def test_b5_morning_classification_runs_when_receipt_arrives_same_afternoon(tmp_path: Path) -> None:
    prefix_end = date(2027, 7, 27)
    eval_start, eval_end = "2027-07-28", "2027-07-29"
    capture = tmp_path / "capture"
    sessions = nyse_sessions_between(date(2026, 6, 25), prefix_end)
    assert len(sessions) == 273
    prefix = build_frozen_prefix(
        sessions, [0.01 if index % 10 == 0 else 0.0 for index in range(1, 273)]
    )
    for day in (prefix_end.isoformat(), eval_start):
        _no_actions(capture, day)
        _record_prices(capture, day, _at(day, 20, 15), 100)
    next_day = "2027-07-30"
    _no_actions(capture, next_day)
    _record_prices(capture, next_day, _at(next_day, 20, 15), 100)

    # eval_end holds an afternoon receipt and a morning classification needing cash first.
    _record_prices(capture, eval_end, _at(eval_end, 20, 15), 100)
    ident = "spy-2027-jul"
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="distribution",
        source="massive",
        source_id=ident,
        observed_at=_at(eval_end, 8),
        raw=json.dumps(
            {
                "effective_date": eval_end,
                "ex_dividend_date": eval_end,
                "amount": 2.0,
                "cash_amount": 2.0,
                "tax_character": "unknown",
                "pay_date": eval_end,
            }
        ).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="action_coverage",
        source="massive",
        source_id=f"distribution:{eval_end}",
        observed_at=_at(eval_end, 8),
        raw=json.dumps(
            {
                "stream": "distribution",
                "start_date": eval_end,
                "end_date": eval_end,
                "complete": True,
                "events": [ident],
            }
        ).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="action_coverage",
        source="massive",
        source_id=f"split:{eval_end}",
        observed_at=_at(eval_end, 8),
        raw=json.dumps(
            {
                "stream": "split",
                "start_date": eval_end,
                "end_date": eval_end,
                "complete": True,
                "events": [],
            }
        ).encode(),
    )
    for stream in ("split", "distribution"):
        capture_raw(
            capture,
            instrument="BIL",
            record_kind="action_coverage",
            source="massive",
            source_id=f"{stream}:{eval_end}",
            observed_at=_at(eval_end, 8),
            raw=json.dumps(
                {
                    "stream": stream,
                    "start_date": eval_end,
                    "end_date": eval_end,
                    "complete": True,
                    "events": [],
                }
            ).encode(),
        )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="receipt",
        source="state_street",
        source_id=f"{ident}-receipt",
        observed_at=_at(eval_end, 16, 30),
        raw=json.dumps(
            {
                "event_id": ident,
                "actual_date": eval_end,
                "receipt_id": f"{ident}-dep",
                "revision": "rec-v1",
                "observed_amount": 2.0,
            }
        ).encode(),
    )
    capture_raw(
        capture,
        instrument="SPY",
        record_kind="classification",
        source="state_street",
        source_id=f"{ident}-ici",
        observed_at=_at(eval_end, 8, 30),
        raw=json.dumps(
            {
                "event_id": ident,
                "character": "unqualified",
                "revision": "ici-v1",
                "tax_year": 2027,
                "classification": {
                    "source": "state_street",
                    "revision": "ici-v1",
                    "available": eval_end,
                    "eligible_fraction": 0,
                    "ordinary": True,
                },
            }
        ).encode(),
    )
    pin = ledger_pin(_verify_ledger(capture))
    result = MODULE.run_study(
        tmp_path / "run",
        eval_start,
        eval_end,
        eval_end,
        ledger_root=capture,
        pin=pin,
        frozen_prefix=prefix,
        opening_wealth=2000.0,
    )
    assert result["opening_wealth"] == 2000.0
    for arm_name, arm in result["arms"].items():
        assert arm["metrics"]["taxes"] > 0, arm_name
        journal_data = json.loads((tmp_path / "run" / f"{arm_name}-journal.json").read_text())
        cmds = [
            cmd["kind"]
            for tx in journal_data["transactions"]
            for cmd in tx["command"]["inputs"]["commands"]
        ]
        assert cmds.index("receive") < cmds.index("classify"), (arm_name, cmds)

    # Also verify an afternoon classification revision (17:00) supersedes morning (08:30) when the
    # receipt arrives in the afternoon, and that the adapter rejects the superseded morning one.
    cap2 = tmp_path / "cap_rev"
    for day in (prefix_end.isoformat(), eval_start):
        _no_actions(cap2, day)
        _record_prices(cap2, day, _at(day, 20, 15), 100)
    _no_actions(cap2, next_day)
    _record_prices(cap2, next_day, _at(next_day, 20, 15), 100)
    _record_prices(cap2, eval_end, _at(eval_end, 20, 15), 100)
    capture_raw(
        cap2,
        instrument="SPY",
        record_kind="distribution",
        source="massive",
        source_id=ident,
        observed_at=_at(eval_end, 8),
        raw=json.dumps(
            {
                "effective_date": eval_end,
                "ex_dividend_date": eval_end,
                "amount": 2.0,
                "cash_amount": 2.0,
                "tax_character": "unknown",
                "pay_date": eval_end,
            }
        ).encode(),
    )
    for instr, stream, evs in (
        ("SPY", "distribution", [ident]),
        ("SPY", "split", []),
        ("BIL", "distribution", []),
        ("BIL", "split", []),
    ):
        capture_raw(
            cap2,
            instrument=instr,
            record_kind="action_coverage",
            source="massive",
            source_id=f"{stream}:{eval_end}",
            observed_at=_at(eval_end, 8),
            raw=json.dumps(
                {
                    "stream": stream,
                    "start_date": eval_end,
                    "end_date": eval_end,
                    "complete": True,
                    "events": evs,
                }
            ).encode(),
        )
    capture_raw(
        cap2,
        instrument="SPY",
        record_kind="receipt",
        source="state_street",
        source_id=f"{ident}-receipt",
        observed_at=_at(eval_end, 16, 30),
        raw=json.dumps(
            {
                "event_id": ident,
                "actual_date": eval_end,
                "receipt_id": f"{ident}-dep",
                "revision": "rec-v1",
                "observed_amount": 2.0,
            }
        ).encode(),
    )
    capture_raw(
        cap2,
        instrument="SPY",
        record_kind="classification",
        source="state_street",
        source_id=f"{ident}-ici",
        observed_at=_at(eval_end, 8, 30),
        raw=json.dumps(
            {
                "event_id": ident,
                "character": "unqualified",
                "revision": "ici-v1",
                "tax_year": 2027,
                "classification": {
                    "source": "state_street",
                    "revision": "ici-v1",
                    "available": eval_end,
                    "eligible_fraction": 0,
                    "ordinary": True,
                },
            }
        ).encode(),
    )
    capture_raw(
        cap2,
        instrument="SPY",
        record_kind="classification",
        source="state_street",
        source_id=f"{ident}-ici",
        observed_at=_at(eval_end, 17, 0),
        raw=json.dumps(
            {
                "event_id": ident,
                "character": "unqualified",
                "revision": "ici-v2",
                "tax_year": 2027,
                "classification": {
                    "source": "state_street",
                    "revision": "ici-v2",
                    "available": eval_end,
                    "eligible_fraction": 0,
                    "ordinary": True,
                },
            }
        ).encode(),
    )
    pin2 = ledger_pin(_verify_ledger(cap2))
    res2 = MODULE.run_study(
        tmp_path / "run2",
        eval_start,
        eval_end,
        eval_end,
        ledger_root=cap2,
        pin=pin2,
        frozen_prefix=prefix,
    )
    for arm_name in res2["arms"]:
        jdata = json.loads((tmp_path / "run2" / f"{arm_name}-journal.json").read_text())
        revisions = [
            cmd["inputs"]["classification"]["revision"]
            for tx in jdata["transactions"]
            for cmd in tx["command"]["inputs"]["commands"]
            if cmd["kind"] == "classify"
        ]
        assert revisions == ["ici-v2"], (arm_name, revisions)

    # Confirm the adapter rejects submitting stale morning ici-v1 when evening ici-v2 exists.
    (tmp_path / "stale").mkdir()
    stale_caller = _caller(tmp_path / "stale", eval_start, 2000.0)
    pin_s = ledger_pin(_verify_ledger(cap2))
    bundle_end = MODULE.CapturePrices(cap2, pin_s).bundles(
        [MODULE.CapturePrices(cap2, pin_s).decision(date.fromisoformat(eval_end))]
    )[0]
    source_pin = stale_caller.read()["cash"] and stale_caller.read().get("head")
    del source_pin
    with pytest.raises(MODULE.CaptureError):
        MODULE.apply_b5_session_to_caller(
            stale_caller,
            bundle_end,
            [
                _command(
                    "entitle",
                    ident=ident,
                    economic_id=ident,
                    symbol="SPY",
                    per_share=2.0,
                    ex_date=eval_end,
                    pay_date=eval_end,
                    issuer="ric_in_year",
                ),
                _command("receive", ident=ident, day=eval_end, observed_date=eval_end),
                _command(
                    "classify",
                    ident=ident,
                    classification={
                        "source": "state_street",
                        "revision": "ici-v1",
                        "available": eval_end,
                        "eligible_fraction": 0,
                        "ordinary": True,
                    },
                    day=eval_end,
                    character="unqualified",
                ),
                _command("mark", day=eval_end, prices={}),
            ],
        )


def test_b5_cli_fixture_flag_opening_wealth_and_output_protection(tmp_path: Path) -> None:
    path = study_dir(__file__) / "code" / "run.py"
    out_file = tmp_path / "custom_fixture.json"
    ok = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
            "--fixture",
            "--opening-wealth",
            "2000",
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(out_file.read_text())
    assert payload["result"]["opening_wealth"] == 2000.0

    # Capture mode without --out or targeting a fixture JSON must fail cleanly.
    cap_missing_out = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
            "--ledger-root",
            str(tmp_path),
            "--pin-file",
            str(out_file),
            "--frozen-prefix-file",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cap_missing_out.returncode != 0
    assert "--out is required" in cap_missing_out.stderr

    cap_overwrite_fixture = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
            "--ledger-root",
            str(tmp_path),
            "--pin-file",
            str(out_file),
            "--frozen-prefix-file",
            str(out_file),
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cap_overwrite_fixture.returncode != 0
    assert "synthetic fixture" in cap_overwrite_fixture.stderr

    bad_custom_fixture = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
            "--fixture",
            "--opening-wealth",
            "2000",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_custom_fixture.returncode != 0
    assert "distinct --out" in bad_custom_fixture.stderr

    bad_nan_wealth = subprocess.run(
        [
            sys.executable,
            str(path),
            "--eval-start",
            "2027-07-29",
            "--eval-end",
            "2027-09-30",
            "--settlement-cutoff",
            "2028-06-30",
            "--fixture",
            "--opening-wealth",
            "nan",
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_nan_wealth.returncode != 0
    assert "positive finite" in bad_nan_wealth.stderr
