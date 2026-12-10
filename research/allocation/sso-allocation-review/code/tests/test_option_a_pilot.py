"""Verify Option A replay with pinned local market and settlement evidence."""

import json
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin, verify_ledger
from ggTrader.utils.study import load_driver, study_dir

pytestmark = pytest.mark.study

STUDY = study_dir(__file__)
PILOT = STUDY / "code/option_a_pilot.py"
START = "2025-11-17"
END = "2026-02-10"
CAPTURE_END = "2026-02-24"
SPLIT = "2025-11-20"
DIVIDENDS = {
    ("SPY", "2025-12-19"): ("spy-december", "2026-01-30", 2.0),
    ("SSO", "2025-12-24"): ("sso-december", "2025-12-31", 1.0),
}


@pytest.fixture(scope="module")
def driver() -> Any:
    """Load the frozen fixture driver."""
    return load_driver(STUDY / "code/run.py")


def test_frozen_result_matches_checked_in_fixture(driver: Any, tmp_path: Path) -> None:
    """Compare all deterministic results, including the capture and journal heads."""
    pinned = json.loads((STUDY / "_sso_allocation_fixture_results.json").read_bytes())
    actual = driver.run_study(tmp_path, pinned["eval_start"], pinned["eval_end"])
    assert json.loads(json.dumps(actual)) == pinned["result"]


def test_fixture_arm_funds_a_tax_shortfall_at_the_first_january_open(
    driver: Any, tmp_path: Path
) -> None:
    """Realize a December gain in an invested arm and fund its assessment in January."""
    sessions = driver.fixture_sessions("2025-11-26", "2026-01-05")
    quotes = {}
    for session in sessions:
        day = session.day.isoformat()
        sso = (
            (100.0, 200.0)
            if day == "2025-11-28"
            else (200.0, 200.0)
            if day > "2025-11-28"
            else (100.0, 100.0)
        )
        spy = (100.0, 100.0)
        quotes[session.day] = {
            "SPY": driver.Quote(spy, spy, spy),
            "SSO": driver.Quote(sso, sso, sso),
        }
    bundles = driver.verified_sessions(tmp_path / "capture", sessions, quotes)
    result = driver._run_arm(
        tmp_path / "arm",
        driver.Tape(sessions, quotes, bundles),
        driver.Arm(*driver.ARM_SETTINGS["70_30"]),
        driver.Policy(),
    )
    costs = [row for row in result["audit"] if row["kind"] == "funding_cost"]
    assert len(costs) == 1
    assert costs[0]["date"] == "2026-01-02"
    assert costs[0]["payload"]["cost"] > 0
    assert result["tax_payments"]["2026-01-02"] > 0
    assert result["reopened_head"] == result["journal_head"]
    assert result["decomposition"]["net_pnl"] == pytest.approx(
        result["terminal_cash"] - driver.CAPITAL, abs=1e-8
    )


def test_funding_sales_use_gain_only_hifo_prefix_and_fail_without_mutation(driver: Any) -> None:
    """A high-basis loss lot blocks funding, while HIFO partial sales keep low-basis gain lots."""
    lots = {
        "SPY": [driver.FundingLot(2.0, 101.0), driver.FundingLot(9.0, 70.0)],
        "SSO": [driver.FundingLot(3.0, 22.0)],
    }
    opens = {"SPY": 100.0, "SSO": 40.0}
    day = date(2026, 1, 2)
    assert driver.plan_funding_sales(lots, 10.0, 10.0, opens, 0.03, day) == []
    sales = driver.plan_funding_sales(lots, 20.0, 10.0, opens, 0.03, day)
    assert [row["symbol"] for row in sales] == ["SSO"]
    assert sales[0]["qty"] * sales[0]["price"] - sales[0]["cost"] == pytest.approx(10.0)
    with pytest.raises(CaptureError, match="gain-only.*shortfall"):
        driver.plan_funding_sales(lots, 1000.0, 0.0, opens, 0.03, day)
    assert lots["SSO"] == [driver.FundingLot(3.0, 22.0)]

    # Partial sale consumes HIFO ($80 lot first), leaving $50 lot available at $70 open.
    hifo_lots: dict[str, list[Any]] = {"SPY": [], "SSO": []}
    driver.apply_fill_to_lots(
        hifo_lots, {"symbol": "SPY", "side": "buy", "qty": 1.0, "price": 50.0, "cost": 0.0}
    )
    driver.apply_fill_to_lots(
        hifo_lots, {"symbol": "SPY", "side": "buy", "qty": 1.0, "price": 80.0, "cost": 0.0}
    )
    driver.apply_fill_to_lots(
        hifo_lots, {"symbol": "SPY", "side": "sell", "qty": 1.0, "price": 90.0, "cost": 0.0}
    )
    assert hifo_lots["SPY"] == [driver.FundingLot(1.0, 50.0)]
    hifo_sales = driver.plan_funding_sales(
        hifo_lots, 10.0, 0.0, {"SPY": 70.0, "SSO": 40.0}, 0.03, day, execution_lots=hifo_lots
    )
    assert hifo_sales[0]["symbol"] == "SPY"


def test_option_a_rebalance_excludes_tax_reserve_from_target_equity(driver: Any) -> None:
    """Reserved unpaid tax cash must not inflate SPY/SSO rebalance share targets."""
    pilot = load_driver(PILOT)
    sessions = driver.fixture_sessions("2025-11-17", "2025-11-18")
    state = pilot.ReplayState(cash=1000.0, liability=400.0, shares={"SPY": 0.0, "SSO": 0.0})
    pin = {"record_count": 1, "final_record_sha256": "p"}
    sig_at = sessions[0].market_close + timedelta(hours=1)
    exec_at = sessions[1].market_close + timedelta(hours=1)
    from ggTrader.lab.etf_provider_adapter import VerifiedSessionBundle

    sig = VerifiedSessionBundle(
        sessions[0].day, sig_at, pin, {"SPY": (100.0, 100.0), "SSO": (50.0, 50.0)}, (), (), ()
    )
    cur = VerifiedSessionBundle(
        sessions[1].day, exec_at, pin, {"SPY": (100.0, 100.0), "SSO": (50.0, 50.0)}, (), (), ()
    )
    cmds = pilot._rebalance(
        state,
        (sessions[0], sessions[1]),
        sig,
        cur,
        driver.Arm(*driver.ARM_SETTINGS["70_30"]),
        driver.Policy(cost_per_share=0.03),
        True,
        "pin",
        1000.0,
    )
    by_sym = {cmd["inputs"]["symbol"]: cmd["inputs"] for cmd in cmds}
    # Spendable equity is 1000 - 400 = 600: 70/30 buys 4.2 SPY and puts the costed remainder in SSO.
    assert by_sym["SPY"]["qty"] == pytest.approx(4.2, abs=1e-6)
    expected_sso = (600.0 - 4.2 * 100.03 - driver.CASH_BUFFER) / 50.03
    assert by_sym["SSO"]["qty"] == pytest.approx(expected_sso, abs=1e-6)


def test_funding_rejects_a_wash_adjusted_higher_basis_lot(driver: Any) -> None:
    """A profitable FIFO prefix cannot override the actual book's highest-basis sale."""
    fifo = {"SSO": [driver.FundingLot(3.0, 30.0)]}
    execution = {"SSO": [driver.FundingLot(2.0, 30.0), driver.FundingLot(1.0, 42.0)]}
    with pytest.raises(CaptureError, match="gain-only.*shortfall"):
        driver.plan_funding_sales(
            fifo,
            10.0,
            0.0,
            {"SSO": 40.0},
            0.03,
            date(2026, 1, 2),
            execution_lots=execution,
        )


@pytest.fixture(scope="module")
def market_ledger(driver: Any, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Write raw-shaped observations for the prior signal and every evaluation session."""
    root = tmp_path_factory.mktemp("market-ledger")
    records = []
    for index, session in enumerate(driver.fixture_sessions(START, CAPTURE_END)):
        day = session.day.isoformat()

        def append(symbol: str, kind: str, ident: str, row: dict[str, Any]) -> None:
            records.append(
                capture_raw(
                    root,
                    instrument=symbol,
                    record_kind=kind,
                    source="massive",
                    source_id=ident,
                    observed_at=session.market_close + timedelta(hours=1),
                    raw=json.dumps(row).encode(),
                )
            )

        for symbol in ("SPY", "SSO"):
            price = 200 + index * 0.50 if symbol == "SPY" else 100 + index * 0.75
            if symbol == "SSO" and day >= SPLIT:
                price /= 2
            append(
                symbol,
                "price",
                day,
                {"session_date": day, "adjusted": False, "o": price, "c": price + 0.1},
            )
            actions = {"distribution": [], "split": []}
            if (symbol, day) in DIVIDENDS:
                ident, pay_date, amount = DIVIDENDS[symbol, day]
                actions["distribution"].append(ident)
                append(
                    symbol,
                    "distribution",
                    ident,
                    {
                        "event_id": ident,
                        "effective_date": day,
                        "ex_dividend_date": day,
                        "record_date": day,
                        "declaration_date": day,
                        "pay_date": pay_date,
                        "amount": amount,
                        "cash_amount": amount,
                        "tax_character": "unknown",
                    },
                )
            if symbol == "SSO" and day == SPLIT:
                actions["split"].append("sso-two-for-one")
                append(
                    symbol,
                    "split",
                    "sso-two-for-one",
                    {
                        "effective_date": day,
                        "execution_date": day,
                        "ratio": 2.0,
                        "split_from": 1,
                        "split_to": 2,
                    },
                )
            for kind, events in actions.items():
                append(
                    symbol,
                    "action_coverage",
                    f"{kind}:{day}",
                    {
                        "stream": kind,
                        "start_date": day,
                        "end_date": day,
                        "complete": True,
                        "events": events,
                    },
                )
    return root, ledger_pin(records)


@pytest.mark.parametrize("eval_end", [END, "2025-12-30"])
def test_multiyear_dry_run_replays_actions_and_settles_pending(
    market_ledger: tuple[Path, dict], tmp_path: Path, eval_end: str
) -> None:
    """Exercise one paid in-year dividend, a January receipt and a split in v25."""
    pilot = load_driver(PILOT)
    root, pin = market_ledger
    derived = tmp_path / "dry-ledger"
    dry_pin = pilot.build_conservative_dry_run_ledger(
        root,
        derived,
        expected_pin=pin,
        start=date.fromisoformat(START),
        end=date.fromisoformat(END),
        observed_at=datetime.fromisoformat("2026-02-11T00:00:00+00:00"),
    )
    assert len(verify_ledger(root, expected_pin=pin)) == pin["record_count"]
    assert dry_pin["record_count"] - pin["record_count"] == 4
    summary = pilot.replay_option_a_window(
        tmp_path / "replay",
        derived,
        ledger_pin=dry_pin,
        eval_start=START,
        eval_end=eval_end,
    )
    assert summary["ledger_pin"] == dry_pin
    assert summary["signal_session"] == "2025-11-14"
    assert summary["checks"]["conservative_settlements"]
    assert summary["event_counts"]["splits"] == 1
    assert summary["event_counts"]["distributions"] == 2
    comparisons = summary["comparisons"]["base"]
    assert set(comparisons) == {"spy", "70_30", "85_15", "static_125", "static_150", "sso"}
    for row in comparisons.values():
        assert row["journal_head"] == row["reopened_head"]
        assert row["tax_payments"]["2026-01-02"] >= 0
        assert row["event_counts"]["ric_receipt_observed"] == 1
        assert row["event_counts"]["ric_classification_observed"] == 1
        assert row["event_counts"]["distribution_receipt"] == 1
        assert abs(row["decomposition"]["residual"]) <= 1e-8
        assert row["settlement_date"] == (END if eval_end == END else "2026-01-30")
        assert row["scoring_mark"]["day"] == eval_end
    assert comparisons["spy"]["excess_vs_spy"] == 0
    assert comparisons["static_125"]["gap_vs_static_125"] == 0
    assert "prices" not in json.dumps(summary)
    assert "audit" not in summary["comparisons"]["base"]["spy"]


def test_after_tax_mark_clamps_only_payment_tolerance_dust(tmp_path: Path) -> None:
    """Clamp tiny IEEE-754 liability dust while still rejecting material negative balances."""
    from ggTrader.lab import research_accounting_journal as journal
    from ggTrader.lab.research_accounting_caller import DurableCaller
    from ggTrader.lab.research_tax_lots_v1 import PAYMENT_TOLERANCE

    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "journal.json",
        journal,
        {"cash": 1000.0, "source_pin": "pin"},
        {"version": 25, "cost_required": True, "wash_scope": "same_symbol", "events": []},
    )
    owner = journal._open(
        {"cash": 1000.0, "source_pin": "pin"},
        {"version": 25, "cost_required": True, "wash_scope": "same_symbol", "events": []},
    )
    assert caller.read()["cash"] == 1000.0
    owner._book._paid = PAYMENT_TOLERANCE * 0.5
    assert journal._after_tax_mark(owner, "2026-01-05", 1000.0)["tax_liability"] == 0.0
    owner._book._paid = PAYMENT_TOLERANCE * 100
    with pytest.raises(ValueError, match="Invalid modeled tax liability"):
        journal._after_tax_mark(owner, "2026-01-05", 1000.0)


def test_annual_january_ric_declaration_fails_closed_unless_supplemented(
    driver: Any, tmp_path: Path
) -> None:
    """Reject a January annual schedule date on cross-year Q4 RIC unless supplemented."""
    pilot = load_driver(PILOT)
    root = tmp_path / "annual-sched"
    records = []
    for index, session in enumerate(driver.fixture_sessions("2025-12-18", "2026-02-02")):
        day = session.day.isoformat()
        obs = session.market_close + timedelta(hours=1)
        for symbol in ("SPY", "SSO"):
            price = 200.0 + index if symbol == "SPY" else 50.0 + index
            records.append(
                capture_raw(
                    root,
                    instrument=symbol,
                    record_kind="price",
                    source="massive",
                    source_id=day,
                    observed_at=obs,
                    raw=json.dumps(
                        {"session_date": day, "adjusted": False, "o": price, "c": price + 0.1}
                    ).encode(),
                )
            )
            dist_events = ["spy-q4"] if symbol == "SPY" and day == "2025-12-19" else []
            if dist_events:
                records.append(
                    capture_raw(
                        root,
                        instrument="SPY",
                        record_kind="distribution",
                        source="massive",
                        source_id="spy-q4",
                        observed_at=obs,
                        raw=json.dumps(
                            {
                                "event_id": "spy-q4",
                                "effective_date": "2025-12-19",
                                "ex_dividend_date": "2025-12-19",
                                "record_date": "2025-12-19",
                                "declaration_date": "2025-01-09",
                                "pay_date": "2026-01-30",
                                "amount": 2.0,
                                "cash_amount": 2.0,
                                "tax_character": "unknown",
                            }
                        ).encode(),
                    )
                )
            for stream, evs in (("distribution", dist_events), ("split", [])):
                records.append(
                    capture_raw(
                        root,
                        instrument=symbol,
                        record_kind="action_coverage",
                        source="massive",
                        source_id=f"{stream}:{day}",
                        observed_at=obs,
                        raw=json.dumps(
                            {
                                "stream": stream,
                                "start_date": day,
                                "end_date": day,
                                "complete": True,
                                "events": evs,
                            }
                        ).encode(),
                    )
                )
    pin = ledger_pin(records)
    with pytest.raises(CaptureError, match="outside Oct-Dec"):
        pilot.replay_option_a_window(
            tmp_path / "fail-replay",
            root,
            ledger_pin=pin,
            eval_start="2025-12-18",
            eval_end="2026-02-02",
            arms=("spy",),
        )
    derived = tmp_path / "stubbed"
    dry_pin = pilot.build_conservative_dry_run_ledger(
        root,
        derived,
        expected_pin=pin,
        start=date(2025, 12, 18),
        end=date(2026, 2, 2),
        observed_at=pilot.datetime.fromisoformat("2026-02-03T00:00:00+00:00"),
    )
    # Missing declaration_date (None) must fail closed rather than fabricating min(ex, record).
    records_missing = records + [
        capture_raw(
            root,
            instrument="SPY",
            record_kind="distribution",
            source="massive",
            source_id="spy-q4",
            observed_at=pilot._market_time(date(2025, 12, 19)) + timedelta(minutes=5),
            raw=json.dumps(
                {
                    "event_id": "spy-q4",
                    "effective_date": "2025-12-19",
                    "ex_dividend_date": "2025-12-19",
                    "record_date": "2025-12-19",
                    "pay_date": "2026-01-30",
                    "amount": 2.0,
                    "cash_amount": 2.0,
                    "tax_character": "unknown",
                }
            ).encode(),
        )
    ]
    with pytest.raises(CaptureError, match="attested declaration_date"):
        pilot.replay_option_a_window(
            tmp_path / "missing-decl",
            root,
            ledger_pin=ledger_pin(records_missing),
            eval_start="2025-12-18",
            eval_end="2026-02-02",
            arms=("spy",),
        )
    # Late-published issuer declaration must be ignored at ex_cutoff; same-time conflicts fail.
    from ggTrader.lab.etf_capture import PublishedRevision

    stub_verified = verify_ledger(derived, expected_pin=dry_pin)
    stub_decl = next(r for r in stub_verified if r["record_kind"] == "declaration")
    assert stub_decl["source"] == pilot.STUB
    ex_cutoff = pilot._utc(
        pilot.datetime.combine(
            date(2025, 12, 19), time(*pilot.SESSION_CUTOFF_HMS), pilot.MARKET_ZONE
        )
    )
    late_raw = json.dumps({"event_id": "spy-q4", "declaration_date": "2025-12-17"}).encode()
    late_rec = capture_raw(
        derived,
        instrument="SPY",
        record_kind="declaration",
        source="state_street",
        source_id="ss-decl-late",
        observed_at=pilot._market_time(date(2025, 12, 18)),
        publication=PublishedRevision(
            ex_cutoff + timedelta(minutes=1), pilot.hashlib.sha256(late_raw).hexdigest()
        ),
        raw=late_raw,
    )
    with_late = [*stub_verified, late_rec]
    res_decl, is_stub = pilot._find_declaration_record(
        derived, with_late, "SPY", "spy-q4", ex_cutoff
    )
    assert res_decl == date(2025, 12, 18) and is_stub is True
    # Restore original verified derived ledger pin before full replay check.
    summary = pilot.replay_option_a_window(
        tmp_path / "ok-replay",
        derived,
        ledger_pin=ledger_pin(with_late),
        eval_start="2025-12-18",
        eval_end="2026-02-02",
        arms=("spy",),
    )
    assert summary["checks"]["conservative_settlements"] is True
    conflict_rec = capture_raw(
        derived,
        instrument="SPY",
        record_kind="declaration",
        source="state_street",
        source_id="ss-decl-conflict",
        observed_at=pilot._market_time(date(2025, 12, 18)),
        raw=json.dumps({"event_id": "spy-q4", "declaration_date": "2025-12-16"}).encode(),
    )
    conflict_same = capture_raw(
        derived,
        instrument="SPY",
        record_kind="declaration",
        source="state_street",
        source_id="ss-decl-conflict-2",
        observed_at=pilot._market_time(date(2025, 12, 18)),
        raw=json.dumps({"event_id": "spy-q4", "declaration_date": "2025-12-15"}).encode(),
    )
    with pytest.raises(CaptureError, match="conflicting declaration dates"):
        pilot._find_declaration_record(
            derived, [*with_late, conflict_rec, conflict_same], "SPY", "spy-q4", ex_cutoff
        )
    assert summary["comparisons"]["base"]["spy"]["event_counts"]["ric_receipt_observed"] == 1


def test_pilot_cli_help() -> None:
    """Expose capture and replay options without loading any credentials."""
    completed = subprocess.run(
        [sys.executable, str(PILOT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "capture-and-dry-run" in completed.stdout
    assert "--dry-run-with-conservative-settlements" in completed.stdout


def test_in_year_ric_classification_amends_a_funded_year(
    market_ledger: tuple[Path, dict],
    tmp_path: Path,
) -> None:
    """Bind a dated annual issuer classification to an already received SSO dividend."""
    pilot = load_driver(PILOT)
    source, pin = market_ledger
    root = tmp_path / "annual-classification"
    records = verify_ledger(source, expected_pin=pin)
    pilot._copy_ledger(source, root, records)
    available = "2026-02-23"
    facts = {
        "source": "proshares",
        "revision": "issuer-tax-v1",
        "available": available,
        "eligible_fraction": 0.0,
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    for kind, source_name, day, data in (
        (
            "receipt",
            "massive",
            "2025-12-31",
            {
                "receipt_id": "sso-payment-v1",
                "actual_date": "2025-12-31",
            },
        ),
        (
            "classification",
            "proshares",
            available,
            {
                "character": "qualified",
                "classification": facts,
                "revision": facts["revision"],
                "tax_year": 2025,
            },
        ),
    ):
        records.append(
            capture_raw(
                root,
                instrument="SSO",
                record_kind=kind,
                source=source_name,
                source_id=kind,
                observed_at=datetime.fromisoformat(f"{day}T22:00:00+00:00"),
                raw=json.dumps({"event_id": "sso-december", **data}).encode(),
            )
        )
    result = pilot.replay_option_a_window(
        tmp_path / "replay",
        root,
        ledger_pin=ledger_pin(records),
        eval_start="2025-12-22",
        eval_end=CAPTURE_END,
        arms=("sso",),
    )["comparisons"]["base"]["sso"]
    assert result["event_counts"]["in_year_ric_classification"] == 1
    assert result["tax_payments"][available] > 0
    assert not result["conservative_settlements"]


def test_capture_cli_replays_a_disposable_copy_with_original_capture_pin(
    driver: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the live adapter entry point with fixture fetchers and local output only."""
    pilot = load_driver(PILOT)
    start, end = "2025-11-17", "2025-11-19"
    sessions = driver.fixture_sessions(start, end)[1:]

    class FixtureClient:
        """Return a complete, action-free Massive fixture."""

        def __init__(self, api_key: str) -> None:
            assert api_key == "offline-key"

        def fetch_daily_bars(self, symbol: str, first: date, last: date) -> list[dict[str, Any]]:
            """Return one exact raw bar per requested NYSE session."""
            return [
                {
                    "t": int(
                        datetime.combine(day.day, time(), pilot.MARKET_ZONE).timestamp() * 1000
                    ),
                    "o": 100.0 if symbol == "SSO" else 200.0,
                    "c": 201.234567,
                    "adjusted": False,
                }
                for day in sessions
                if first <= day.day <= last
            ]

        def fetch_dividends(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            """Return a complete zero-distribution claim."""
            return []

        def fetch_splits(self, *args: Any) -> list[dict[str, Any]]:
            """Return a complete zero-split claim."""
            return []

    def offline_issuer(*args: Any) -> bytes:
        return b"issuer-fixture"

    def zero_actions(raw: bytes) -> list[dict[str, Any]]:
        assert raw == b"issuer-fixture"
        return []

    def forbidden_env(*args: Any, **kwargs: Any) -> dict[str, str]:
        pytest.fail("pilot test opened an environment file")

    monkeypatch.setenv("MASSIVE_API_KEY", "offline-key")
    monkeypatch.setattr(pilot, "dotenv_values", forbidden_env)
    monkeypatch.setattr(pilot, "MassiveBasicClient", FixtureClient)
    for fetcher in (
        "fetch_ssga_workbook",
        "fetch_proshares_distributions",
        "fetch_proshares_splits",
    ):
        monkeypatch.setattr(pilot, fetcher, offline_issuer)
    for parser in (
        "parse_ssga_spy_distributions_xlsx",
        "parse_proshares_sso_distributions_json",
        "parse_proshares_sso_splits_csv",
    ):
        monkeypatch.setattr(pilot, parser, zero_actions)
    root, output = tmp_path / "capture", tmp_path / "pilot.json"
    assert (
        pilot.main(
            [
                "--mode",
                "capture-and-dry-run",
                "--start",
                start,
                "--end",
                end,
                "--ledger-root",
                str(root),
                "--out",
                str(output),
            ]
        )
        == 0
    )
    raw = output.read_text()
    report = json.loads(raw)
    records = verify_ledger(root, expected_pin=report["ledger_pin"])
    assert all(
        datetime.fromisoformat(row["observed_at_utc"]).date() > date.fromisoformat(end)
        for row in records
    )
    assert report["reconciliation"]["ok"]
    assert report["live_clean_window"]["signal_session"] == start
    assert report["live_clean_window"]["ledger_pin"] != report["ledger_pin"]
    assert report["provenance"]["historical_market_records_reclocked"] == len(records)
    assert "201.234567" not in raw

    monkeypatch.delenv("MASSIVE_API_KEY")
    replay_output = tmp_path / "replay.json"
    assert (
        pilot.main(
            [
                "--mode",
                "dry-run",
                "--ledger-root",
                str(root),
                "--ledger-pin",
                str(output),
                "--historical-market-clock",
                "--dry-run-start",
                end,
                "--dry-run-end",
                end,
                "--out",
                str(replay_output),
            ]
        )
        == 0
    )
    replay = json.loads(replay_output.read_bytes())["live_clean_window"]
    assert replay["eval_start"] == replay["eval_end"] == end
    assert replay["comparisons"]["base"]["spy"]["decomposition"]["trading_costs"] > 0
