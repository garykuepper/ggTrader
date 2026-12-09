"""Reconcile the C8 durable path with precommitted SPY and SSO hand calculations."""

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import CaptureError, capture_raw, ledger_pin
from ggTrader.lab.etf_provider_adapter import (
    VerifiedSessionBundle,
    apply_c8_session_to_caller,
    resolve_c8_session_bundle,
)
from ggTrader.lab.research_accounting_caller import DurableCaller

pytestmark = pytest.mark.study
FIXTURE = Path(__file__).with_name("fixtures") / "c8_v25_sessions.json"
PIN = "c8-v25-hand-case-fixture"
SYMBOLS = ("SPY", "SSO")
EX_DAY = "2025-11-18"
PAY_DAY = "2025-11-21"
SPLIT_DAY = "2025-11-20"
CLASS_DAY = "2026-01-20"
IDENT = "fixture-sso-dividend"
ATTESTATIONS = {
    "complete_opening": True,
    "no_prior_tax_or_pending_wash": True,
    "no_prior_wash_adjustments": True,
}
QUALIFIED = {
    "eligible_fraction": 0.5,
    "available": CLASS_DAY,
    "source": "proshares",
    "revision": "fixture-character-v1",
    "ordinary": True,
    "complete_holding_history": True,
    "no_diminished_risk": True,
}


def _command(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"kind": kind, "inputs": {"source_pin": PIN, **inputs}}


def _lot(symbol: str, qty: float, basis: float, *, recent: bool = False) -> dict[str, Any]:
    return {
        "id": f"{symbol}-{'new' if recent else 'old'}",
        "symbol": symbol,
        "qty": qty,
        "basis": basis,
        "date": "2025-11-12" if recent else "2024-10-01",
    }


def _opening(cash: float, start: str, *lots: dict[str, Any]) -> dict[str, Any]:
    return dict(
        kind="lots", cash=cash, source_pin=PIN, start=start, lots=list(lots), **ATTESTATIONS
    )


def _manifest(
    entitlement: dict[str, Any] | None = None, *, wash_scope: str = "same_symbol", version: int = 25
) -> dict[str, Any]:
    manifest: dict[str, Any] = {"version": version, "events": []}
    if version >= 25:
        manifest.update(cost_required=True, wash_scope=wash_scope)
    if entitlement is not None:
        manifest["events"].append(
            {"revision": "dividend-v1", "known_date": EX_DAY, "inputs": entitlement["inputs"]}
        )
    return manifest


def _caller(root: Path, opening: dict[str, Any], manifest: dict[str, Any]) -> DurableCaller:
    return DurableCaller.create(
        root / "caller.json", root / "journal.json", journal, opening, manifest
    )


def _entitlement(*, ordinary: bool = False) -> dict[str, Any]:
    return _command(
        "entitle",
        ident=IDENT,
        economic_id=IDENT,
        symbol="SSO",
        per_share=2,
        ex_date=EX_DAY,
        pay_date=PAY_DAY,
        issuer="non_ric_non_reit" if ordinary else "ric_in_year",
    )


def _session(
    root: Path,
    case: str,
    day: str,
    *,
    actions: bool = False,
    spy_close: float | None = None,
) -> VerifiedSessionBundle:
    fixture = json.loads(FIXTURE.read_bytes())
    root = root / "capture" / day
    observed = datetime.fromisoformat(f"{day}T22:00:00+00:00")
    prices = fixture[case][day]
    records: list[dict[str, Any]] = []

    def append(symbol: str, kind: str, source_id: str, row: dict[str, Any], source: str) -> None:
        records.append(
            capture_raw(
                root,
                instrument=symbol,
                record_kind=kind,
                source=source,
                source_id=source_id,
                observed_at=observed,
                raw=json.dumps(row, sort_keys=True, separators=(",", ":")).encode(),
            )
        )

    for symbol in SYMBOLS:
        open_price, close = prices[symbol]
        if symbol == "SPY" and spy_close is not None:
            close = spy_close
        append(
            symbol,
            "price",
            day,
            {"o": open_price, "c": close, "session_date": day, "adjusted": False},
            "massive",
        )
        for kind, match, ident, key in (
            ("distribution", EX_DAY, IDENT, "distribution"),
            ("split", SPLIT_DAY, "fixture-sso-split", "split"),
        ):
            present = actions and symbol == "SSO" and day == match
            append(
                symbol,
                "action_coverage",
                f"{kind}:{day}",
                {
                    "stream": kind,
                    "start_date": day,
                    "end_date": day,
                    "complete": True,
                    "events": [ident] if present else [],
                },
                "massive",
            )
            if present:
                append(symbol, kind, ident, fixture[key], "massive")
    if actions and day == PAY_DAY:
        append(
            "SSO",
            "receipt",
            "fixture-receipt",
            {"event_id": IDENT, "actual_date": PAY_DAY, "receipt_id": "fixture-payment"},
            "massive",
        )
    if actions and day == CLASS_DAY:
        append(
            "SSO",
            "classification",
            IDENT,
            {
                "event_id": IDENT,
                "tax_year": 2025,
                "revision": QUALIFIED["revision"],
                "classification": QUALIFIED,
            },
            "proshares",
        )
    return resolve_c8_session_bundle(
        root,
        expected_pin=ledger_pin(records),
        instruments=SYMBOLS,
        session_date=date.fromisoformat(day),
        decision_at=observed,
    )


def _sell(symbol: str, qty: float, price: float, day: str, cost: float) -> dict[str, Any]:
    return _command("fill", side="sell", symbol=symbol, qty=qty, price=price, day=day, cost=cost)


@pytest.mark.parametrize(("spy_close", "expected"), [(120, 2272.07), (115, 2254.92)])
def test_c8_precommitted_sso_split_and_capital_loss_carry_end_to_end(
    tmp_path: Path, spy_close: float, expected: float
) -> None:
    entitlement = _entitlement()
    opening = _opening(
        1000,
        "2025-11-13",
        _lot("SPY", 4, 100),
        _lot("SSO", 8, 80),
        _lot("SSO", 2, 100, recent=True),
    )
    caller = _caller(tmp_path, opening, _manifest(entitlement))

    def submit(day: str, *commands: dict[str, Any], **options: Any) -> dict[str, Any]:
        bundle = _session(tmp_path, "split_and_carry", day, actions=True, **options)
        return apply_c8_session_to_caller(caller, bundle, list(commands))

    nav = []
    submit(
        EX_DAY,
        _command(
            "entitle",
            **{
                **{
                    key: value
                    for key, value in entitlement["inputs"].items()
                    if key != "source_pin"
                },
                "manifest_revision": "dividend-v1",
            },
        ),
    )
    submit("2025-11-19", _sell("SSO", 1, 80, "2025-11-19", 1))
    result = submit(
        SPLIT_DAY,
        _command("split", symbol="SSO", ratio=2, day=SPLIT_DAY),
        _sell("SSO", 4, 40, SPLIT_DAY, 4),
        _command("mark", prices={"SPY": 100, "SSO": 40}, day=SPLIT_DAY),
    )
    assert result["cash"] == 1235
    nav.append(result["mark"]["value"])
    assert submit(PAY_DAY, _command("receive", ident=IDENT, day=PAY_DAY))["cash"] == 1255
    submit("2025-12-31", _command("mark", day="2025-12-31", prices={"SPY": 100, "SSO": 40}))
    funded = submit(
        "2026-01-02",
        _command("close_and_fund", year=2025, payment_date="2026-01-02", sales=[]),
        _command("audit", day="2026-01-02"),
    )
    assessment = next(
        event["payload"] for event in funded["audit"] if event["kind"] == "tax_assessment"
    )
    assert (assessment["amount"], assessment["cf_st"], assessment["cf_lt"]) == (0, -43, -2)
    assert funded["cash"] == 1255
    result = submit(
        CLASS_DAY,
        _command(
            "classify_in_year_ric",
            ident=IDENT,
            classification=QUALIFIED,
            payment_date=CLASS_DAY,
            sales=[],
        ),
        _command("mark", prices={"SPY": 140, "SSO": 45}, day=CLASS_DAY),
    )
    assert result["cash"] == pytest.approx(1250.92)
    assert result["mark"]["tax_liability"] == 0
    assert result["mark"]["provisional"] is False
    nav.append(result["mark"]["value"])
    day = "2026-01-21"
    terminal = submit(
        day,
        _command(
            "terminal_liquidate",
            prices={"SPY": spy_close, "SSO": 39},
            day=day,
            costs={"SPY": 1, "SSO": 1},
        ),
        _command("audit", day=day),
        spy_close=spy_close,
    )
    nav.append(terminal["scoring_mark"]["value"])
    assert nav == pytest.approx([2215, 2440.92, expected])
    assert terminal["cash"] == pytest.approx(expected)
    assert terminal["scoring_mark"]["provisional"] is False
    classification = next(
        event["payload"]
        for event in terminal["audit"]
        if event["kind"] == "in_year_ric_classification"
    )
    assert (classification["qualified_amount"], classification["unqualified_amount"]) == (8, 12)
    assert DurableCaller(caller.path, journal).read() == terminal


@pytest.mark.parametrize(
    ("wash_scope", "expected"), [("same_symbol", 310.64), ("spy_sso_paired", 311.90)]
)
@pytest.mark.parametrize("buy_first", [False, True])
def test_c8_paired_wash_is_an_explicit_basis_and_holding_period_sensitivity(
    tmp_path: Path, wash_scope: str, expected: float, buy_first: bool
) -> None:
    caller = _caller(
        tmp_path,
        _opening(100, "2026-01-02", _lot("SPY", 2, 100)),
        _manifest(wash_scope=wash_scope),
    )
    day = "2026-01-05"
    fills = [
        _sell("SPY", 2, 80, day, 2),
        _command("fill", side="buy", symbol="SSO", qty=2, price=20, day=day, cost=2),
    ]
    if buy_first:
        fills.reverse()
    result = apply_c8_session_to_caller(caller, _session(tmp_path, "wash", day), fills)
    assert result["cash"] == 216
    day = "2026-02-06"
    terminal = apply_c8_session_to_caller(
        caller,
        _session(tmp_path, "wash", day),
        [
            _command("terminal_liquidate", prices={"SSO": 50}, costs={"SSO": 2}, day=day),
            _command("audit", day=day),
        ],
    )
    assert terminal["cash"] == pytest.approx(expected)
    adjustments = [
        event["payload"]["disallowed"]
        for event in terminal["audit"]
        if event["kind"] == "wash_adjustment"
    ]
    assert adjustments == ([42] if wash_scope == "spy_sso_paired" else [])


def test_c8_paired_buy_matches_same_symbol_before_using_partial_remainder(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        _opening(100, "2026-01-02", _lot("SPY", 1, 100), _lot("SSO", 3, 50)),
        _manifest(wash_scope="spy_sso_paired"),
    )
    caller.transact("paired-loss", _sell("SSO", 3, 20, "2026-01-05", 3))
    caller.transact("same-loss", _sell("SPY", 1, 80, "2026-01-06", 1))
    day = "2026-01-07"
    caller.transact(
        "buy", _command("fill", side="buy", symbol="SPY", qty=3, price=50, day=day, cost=3)
    )
    result = caller.transact("audit", _command("audit", day=day))

    # The newer SPY loss uses one share before the older SSO loss uses the other two.
    assert [
        (
            event["payload"]["qty"],
            event["payload"]["disallowed"],
            event["payload"]["basis_per_share"],
        )
        for event in result["audit"]
        if event["kind"] == "wash_adjustment"
    ] == [(1, 21, 72), (2, 62, 82)]


def test_c8_paired_sell_matches_same_symbol_before_using_partial_remainder(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path,
        _opening(
            100,
            "2025-11-13",
            _lot("SPY", 3, 100),
            _lot("SPY", 1, 70, recent=True),
            {**_lot("SSO", 4, 40, recent=True), "date": "2025-11-11"},
        ),
        _manifest(wash_scope="spy_sso_paired"),
    )
    day = "2025-11-20"
    caller.transact("sale", _sell("SPY", 3, 80, day, 3))
    result = caller.transact("audit", _command("audit", day=day))

    # The newer SPY lot takes one loss share before two of the four SSO shares are adjusted.
    assert [
        (
            event["payload"]["qty"],
            event["payload"]["disallowed"],
            event["payload"]["basis_per_share"],
        )
        for event in result["audit"]
        if event["kind"] == "wash_adjustment"
    ] == [(1, 21, 91), (2, 42, 61)]


def test_c8_attested_opening_lots_transition_and_cost_rollback(tmp_path: Path) -> None:
    opening = _opening(2, "2026-01-02", _lot("SPY", 7, 80), _lot("SSO", 6, 30))
    manifest = _manifest()
    with pytest.raises(ValueError, match="attestation"):
        journal.initial_head({**opening, "complete_opening": False}, manifest)
    caller = _caller(tmp_path, opening, manifest)
    initial = caller.read()
    day = "2026-01-05"
    bundle = _session(tmp_path, "transition", day)
    sell = _sell("SSO", 3, 50, day, 1)
    buy = _command("fill", side="buy", symbol="SPY", qty=1.5, price=100, day=day, cost=1)
    uncosted = _command("fill", side="buy", symbol="SPY", qty=1.5, price=100, day=day)
    with pytest.raises(CaptureError, match="cost"):
        apply_c8_session_to_caller(caller, bundle, [sell, uncosted])
    with pytest.raises(ValueError, match="cost"):
        caller.transact(
            "uncosted", _command("fill", side="sell", symbol="SSO", qty=3, price=50, day=day)
        )
    with pytest.raises(ValueError, match="cost"):
        caller.transact(
            "uncosted-terminal",
            _command("terminal_liquidate", prices={"SPY": 100, "SSO": 50}, day=day),
        )
    assert caller.read() == initial
    result = apply_c8_session_to_caller(
        caller, bundle, [sell, buy, _command("mark", prices={"SPY": 100, "SSO": 50}, day=day)]
    )
    assert result["cash"] == 0
    assert result["mark"]["gross_value"] == 1000
    assert result["mark"]["tax_liability"] == pytest.approx(8.85)
    assert result["mark"]["value"] == pytest.approx(991.15)


@pytest.mark.parametrize(
    "settings",
    [{"cost_required": False}, {"cost_required": 1}, {"wash_scope": "all"}, {"wash_scope": []}],
)
def test_v25_requires_explicit_supported_accounting_policy(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="cost_required|wash_scope"):
        journal.initial_head({"cash": 100, "source_pin": PIN}, {**_manifest(), **settings})


def test_v25_rejects_a_missing_cost_policy() -> None:
    manifest = _manifest()
    del manifest["cost_required"]
    with pytest.raises(ValueError, match="cost_required"):
        journal.initial_head({"cash": 100, "source_pin": PIN}, manifest)


def test_v25_terminal_sale_seals_wash_window_while_receipt_settles(tmp_path: Path) -> None:
    entitlement = _entitlement(ordinary=True)
    caller = _caller(
        tmp_path, _opening(10, "2025-11-13", _lot("SSO", 1, 100)), _manifest(entitlement)
    )
    initial = dict(entitlement["inputs"], manifest_revision="dividend-v1")
    apply_c8_session_to_caller(
        caller,
        _session(tmp_path, "split_and_carry", EX_DAY, actions=True),
        [{"kind": "entitle", "inputs": initial}],
    )
    day = "2025-11-19"
    pending = apply_c8_session_to_caller(
        caller,
        _session(tmp_path, "split_and_carry", day),
        [_command("begin_terminal", prices={"SSO": 80}, costs={"SSO": 1}, day=day)],
    )
    assert pending["terminal_pending"]
    assert pending["scoring_mark"]["value"] == 91
    assert pending["scoring_mark"]["provisional"]
    # Terminal trading is sealed. No split needs processing after the last position is sold.
    received = apply_c8_session_to_caller(
        caller,
        _session(tmp_path, "split_and_carry", PAY_DAY, actions=True),
        [_command("receive", ident=IDENT, day=PAY_DAY)],
    )
    assert received["cash"] == 91
    terminal = caller.transact(
        "settle", _command("classify", ident=IDENT, day=PAY_DAY, character="unqualified")
    )
    assert terminal["scoring_mark"]["value"] == 91
    terminal = caller.transact(
        "terminal-cash", _command("terminal_liquidate", prices={}, costs={}, day=PAY_DAY)
    )
    assert terminal["cash"] == pytest.approx(90.52)
    assert not terminal["terminal_pending"]
    assert terminal["scoring_mark"]["value"] == 91
    assert terminal["close_mark"]["provisional"] is False


def test_v25_terminal_loss_can_close_year_with_a_january_ric_receipt(tmp_path: Path) -> None:
    ex_day = "2025-12-23"
    pay_day = "2026-01-05"
    entitlement = _command(
        "entitle",
        ident="january-distribution",
        economic_id="january-distribution",
        symbol="SPY",
        per_share=2,
        ex_date=ex_day,
        pay_date=pay_day,
        issuer="ric",
        ric_facts={
            "declaration": "2025-12-22",
            "record": ex_day,
            "known_date": "2025-12-22",
            "earliest_cash_date": pay_day,
        },
    )
    manifest = _manifest()
    manifest["events"].append(
        {"revision": "january-v1", "known_date": "2025-12-22", "inputs": entitlement["inputs"]}
    )
    caller = _caller(tmp_path, _opening(10, "2025-12-22", _lot("SPY", 1, 100)), manifest)
    caller.transact("policy", _command("enable_conservative_ric", day="2025-12-22"))
    caller.transact(
        "entitlement",
        {"kind": "entitle", "inputs": {**entitlement["inputs"], "manifest_revision": "january-v1"}},
    )
    pending = caller.transact(
        "sale", _command("begin_terminal", prices={"SPY": 80}, costs={"SPY": 1}, day="2025-12-30")
    )
    assert pending["scoring_mark"]["value"] == 91
    assert pending["scoring_mark"]["provisional"]
    funded = caller.transact(
        "fund", _command("close_and_fund", year=2025, payment_date="2026-01-02", sales=[])
    )
    assert funded["cash"] == 89
    caller.transact(
        "receipt",
        _command(
            "observe_ric",
            ident="january-distribution",
            actual_date=pay_day,
            observed_date=pay_day,
            observed_amount=2,
            receipt_id="january-payment",
            revision="receipt-v1",
        ),
    )
    caller.transact(
        "classification",
        _command(
            "classify_ric",
            ident="january-distribution",
            character="unqualified",
            available_date=pay_day,
            payment_date=pay_day,
            classification_source="state_street",
            revision="tax-v1",
        ),
    )
    terminal = caller.transact(
        "terminal-cash", _command("terminal_liquidate", prices={}, costs={}, day=pay_day)
    )
    assert terminal["cash"] == pytest.approx(90.52)
    assert terminal["scoring_mark"]["value"] == 91
    assert terminal["close_mark"]["provisional"] is False


def test_v25_does_not_close_an_open_wash_window_while_trading_continues(tmp_path: Path) -> None:
    caller = _caller(tmp_path, _opening(10, "2025-12-22", _lot("SPY", 1, 100)), _manifest())
    sold = caller.transact("sale", _sell("SPY", 1, 80, "2025-12-30", 1))
    with pytest.raises(ValueError, match="Unresolved wash window"):
        caller.transact(
            "fund", _command("close_and_fund", year=2025, payment_date="2026-01-02", sales=[])
        )
    assert caller.read() == sold


def test_v25_close_year_seals_a_flat_book_with_a_terminal_loss(tmp_path: Path) -> None:
    caller = _caller(tmp_path, _opening(10, "2025-12-22", _lot("SPY", 1, 100)), _manifest())
    caller.transact("sale", _sell("SPY", 1, 80, "2025-12-30", 1))
    day = "2025-12-31"
    closed = caller.transact("close", _command("close_year", year=2025, day=day))
    assert closed["cash"] == 89
    result = caller.transact("audit", _command("audit", day=day))
    assessment = next(
        event["payload"] for event in result["audit"] if event["kind"] == "tax_assessment"
    )
    assert (assessment["amount"], assessment["cf_st"], assessment["cf_lt"]) == (0, 0, -21)
    with pytest.raises(ValueError, match="Account is closed"):
        caller.transact(
            "late-buy",
            _command("fill", side="buy", symbol="SPY", qty=1, price=80, day="2026-01-02", cost=1),
        )
    assert DurableCaller(caller.path, journal).read() == result


def test_v24_keeps_the_terminal_loss_rejection(tmp_path: Path) -> None:
    caller = _caller(
        tmp_path, _opening(10, "2025-12-22", _lot("SPY", 1, 100)), _manifest(version=24)
    )
    initial = caller.read()
    with pytest.raises(ValueError, match="Terminal losses and carry"):
        caller.transact(
            "sale",
            _command("terminal_liquidate", prices={"SPY": 80}, costs={"SPY": 1}, day="2025-12-30"),
        )
    assert caller.read() == initial
