"""Check B5 cutoffs and execution accounting against a synthetic capture."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import pytest

from ggTrader.lab import etf_provider_adapter as adapter
from ggTrader.lab import etf_provider_contract as contract
from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import CaptureError, _verify_ledger, capture_raw, ledger_pin
from ggTrader.lab.research_accounting_caller import DurableCaller

_ET = ZoneInfo("America/New_York")
_PAIR = ("SPY", "BIL")
_PIN = "b5-fixture"
_EX = "2026-12-24"
_YEAR_END = "2026-12-31"
_DAY = "2027-01-04"
_BUY_COST_100 = 0.100025
_SELL_COST_100 = 0.099975


def _at(day: str, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(date.fromisoformat(day), time(hour, minute), _ET)


def _record(
    root: Path,
    symbol: str,
    kind: str,
    ident: str,
    row: dict[str, Any],
    at: datetime,
    *,
    source: str = "massive",
) -> None:
    capture_raw(
        root,
        instrument=symbol,
        record_kind=kind,
        source=source,
        source_id=ident,
        observed_at=at,
        raw=json.dumps(row).encode(),
    )


def _capture(
    root: Path,
    day: str,
    *,
    distributions: dict[str, tuple[str, float, str]] | None = None,
    split: dict[str, Any] | None = None,
    action_at: datetime | None = None,
    price_at: datetime | None = None,
) -> None:
    for symbol in _PAIR:
        _record(
            root,
            symbol,
            "price",
            day,
            {"session_date": day, "adjusted": False, "o": 100, "c": 110},
            price_at or _at(day, 20, 15),
        )
        dist = (distributions or {}).get(symbol)
        actions = {"distribution": {}, "split": {}}
        if dist:
            ident, amount, pay = dist
            actions["distribution"][ident] = {
                "effective_date": day,
                "ex_dividend_date": day,
                "amount": amount,
                "cash_amount": amount,
                "tax_character": "unknown",
                "pay_date": pay,
                **(
                    {"declaration_date": "2026-12-10", "record_date": day}
                    if pay[:4] != day[:4]
                    else {}
                ),
            }
        if split and symbol == "BIL":
            actions["split"]["bil-split"] = split
        for kind, events in actions.items():
            for ident, row in events.items():
                _record(root, symbol, kind, ident, row, action_at or _at(day, 8))
            _record(
                root,
                symbol,
                "action_coverage",
                f"{kind}:{day}",
                {
                    "stream": kind,
                    "start_date": day,
                    "end_date": day,
                    "complete": True,
                    "events": list(events),
                },
                action_at or _at(day, 8),
            )


def _resolve(root: Path, day: str, **overrides: Any) -> adapter.B5SessionBundle:
    return adapter.resolve_b5_session_bundle(
        root,
        **{
            "expected_pin": ledger_pin(_verify_ledger(root)),
            "instruments": _PAIR,
            "session_date": date.fromisoformat(day),
            "open_decision_at": _at(day, 9),
            "close_decision_at": _at(day, 20, 30),
            **overrides,
        },
    )


def _caller(root: Path, *, bil_qty: int = 2) -> DurableCaller:
    lots = [{"id": "spy", "symbol": "SPY", "qty": 3, "basis": 80, "date": "2026-11-01"}]
    if bil_qty > 0:
        lots.append(
            {"id": "bil", "symbol": "BIL", "qty": bil_qty, "basis": 80, "date": "2026-11-01"}
        )
    return DurableCaller.create(
        root / "caller.json",
        root / "journal.json",
        journal,
        {
            "kind": "lots",
            "cash": 1000,
            "source_pin": _PIN,
            "start": "2026-12-22",
            "complete_opening": True,
            "no_prior_tax_or_pending_wash": True,
            "no_prior_wash_adjustments": True,
            "tax_rates": {"st_rate": 0.37, "lt_rate": 0.20},
            "lots": lots,
        },
        {"version": 26, "events": [], "cost_required": True, "dynamic_actions": True},
    )


def _command(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"kind": kind, "inputs": {"source_pin": _PIN, **inputs}}


def _fill(day: str, *, side: str = "buy", cost: float = _BUY_COST_100) -> dict[str, Any]:
    return _command("fill", side=side, symbol="SPY", qty=1, price=100, day=day, cost=cost)


def _split(day: str, ratio: float) -> dict[str, Any]:
    return {
        "effective_date": day,
        "execution_date": day,
        "ratio": ratio,
        "split_from": 2,
        "split_to": 2 * ratio,
    }


def _entitle(
    day: str,
    ident: str,
    symbol: str,
    amount: float,
    pay: str,
) -> dict[str, Any]:
    return _command(
        "entitle",
        ex_date=day,
        ident=ident,
        economic_id=ident,
        symbol=symbol,
        per_share=amount,
        pay_date=pay,
        issuer="ric_in_year",
    )


def _apply(
    caller: DurableCaller,
    bundle: adapter.B5SessionBundle,
    *commands: dict[str, Any],
) -> dict[str, Any]:
    return adapter.apply_b5_session_to_caller(caller, bundle, list(commands))


def test_b5_adapter_rejects_non_spy_bil_pairs_and_scopes_supplements_to_pair(
    tmp_path: Path,
) -> None:
    _capture(tmp_path, _DAY)
    for symbol, source in (("SSO", "proshares"), ("BIL", "proshares")):
        _record(tmp_path, symbol, "classification", "unrelated", {}, _at(_DAY, 8), source=source)
    with pytest.raises(CaptureError, match="SPY and BIL"):
        _resolve(tmp_path, _DAY, instruments=("SPY", "SSO"))
    bundle = _resolve(tmp_path, _DAY)
    assert bundle.morning_actions.classifications == bundle.evening_actions.classifications == ()
    assert bundle.prices == {"SPY": (100, 110), "BIL": (100, 110)}
    batch = adapter.resolve_b5_session_bundles(
        tmp_path,
        expected_pin=ledger_pin(_verify_ledger(tmp_path)),
        instruments=_PAIR,
        sessions=((date.fromisoformat(_DAY), _at(_DAY, 9), _at(_DAY, 20, 30)),),
    )
    assert batch == (bundle,)
    with pytest.raises(CaptureError, match="SPY and SSO"):
        adapter.apply_c8_session_to_caller(_caller(tmp_path), bundle, [_fill(_DAY)])


@pytest.mark.parametrize("boundary", ["open", "close", "late_action", "late_price"])
def test_b5_adapter_requires_both_cutoffs(tmp_path: Path, boundary: str) -> None:
    capture_options = {}
    resolve_options = {}
    if boundary == "open":
        resolve_options["open_decision_at"] = _at(_DAY, 9, 30)
    elif boundary == "close":
        resolve_options["close_decision_at"] = _at(_DAY, 20, 29)
    elif boundary == "late_action":
        capture_options["action_at"] = _at(_DAY, 9, 1)
    else:
        capture_options["price_at"] = _at(_DAY, 20, 31)
    _capture(tmp_path, _DAY, **capture_options)
    with pytest.raises(CaptureError):
        _resolve(tmp_path, _DAY, **resolve_options)


def test_b5_adapter_allows_next_session_0900_price_fallback_without_leaking_actions(
    tmp_path: Path,
) -> None:
    prior, next_day = "2027-11-26", "2027-11-29"
    _capture(tmp_path / "capture", prior, price_at=_at(next_day, 9))
    _record(
        tmp_path / "capture",
        "BIL",
        "classification",
        "next-morning",
        {"event_id": "next-morning", "tax_year": 2027},
        _at(next_day, 8, 45),
        source="state_street",
    )
    with pytest.raises(CaptureError, match="no matching revision"):
        _resolve(tmp_path / "capture", prior)
    for bad_cutoff in (_at(prior, 9), _at(next_day, 9, 1), _at("2027-11-30", 9)):
        with pytest.raises(CaptureError, match="B5 price cutoff"):
            _resolve(tmp_path / "capture", prior, price_decision_at=bad_cutoff)
    bundle = _resolve(tmp_path / "capture", prior, price_decision_at=_at(next_day, 9))
    assert bundle.prices == {"SPY": (100, 110), "BIL": (100, 110)}
    assert bundle.evening_actions.classifications == ()
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "journal.json",
        journal,
        {
            "kind": "lots",
            "cash": 1000,
            "source_pin": _PIN,
            "start": "2027-11-24",
            "complete_opening": True,
            "no_prior_tax_or_pending_wash": True,
            "no_prior_wash_adjustments": True,
            "tax_rates": {"st_rate": 0.37, "lt_rate": 0.20},
            "lots": [{"id": "spy", "symbol": "SPY", "qty": 1, "basis": 80, "date": "2027-11-01"}],
        },
        {"version": 26, "events": [], "cost_required": True, "dynamic_actions": True},
    )
    bad_bundle = adapter.B5SessionBundle(
        bundle.session_date,
        bundle.open_decision_at,
        bundle.close_decision_at,
        bundle.ledger_pin,
        bundle.prices,
        bundle.morning_actions,
        bundle.evening_actions,
        _at(next_day, 9, 1),
    )
    with pytest.raises(CaptureError, match="B5 price cutoff"):
        _apply(caller, bad_bundle, _command("mark", day=prior, prices={"SPY": 110}))
    marked = _apply(caller, bundle, _command("mark", day=prior, prices={"SPY": 110}))
    assert marked["mark"]["day"] == prior


def test_b5_adapter_accepts_per_share_observe_ric_and_rejects_mismatch(tmp_path: Path) -> None:
    caller = _caller(tmp_path)
    root = tmp_path / "capture"
    _capture(root, _EX, distributions={"SPY": ("ric-dec", 2.0, "2027-01-11")})
    _record(
        root,
        "SPY",
        "payable_date",
        "ric-dec",
        {"event_id": "ric-dec", "payable_date": "2027-01-11"},
        _at(_EX, 8),
    )
    _apply(
        caller,
        _resolve(root, _EX),
        _command(
            "entitle",
            ident="ric-dec",
            economic_id="ric-dec",
            symbol="SPY",
            per_share=2.0,
            ex_date=_EX,
            pay_date="2027-01-11",
            issuer="ric",
            ric_facts={
                "declaration": "2026-12-10",
                "record": _EX,
                "known_date": _EX,
                "earliest_cash_date": "2027-01-11",
            },
        ),
    )
    _capture(root, _YEAR_END)
    _apply(
        caller,
        _resolve(root, _YEAR_END),
        _command("assess_year", day=_YEAR_END, year=2026),
        _command("mark", day=_YEAR_END, prices={"SPY": 110, "BIL": 110}),
    )
    jan = "2027-01-11"
    _capture(root, jan)
    _record(
        root,
        "SPY",
        "receipt",
        "ric-dec-receipt",
        {
            "event_id": "ric-dec",
            "actual_date": jan,
            "receipt_id": "ric-dec-deposit",
            "revision": "rec-v1",
            "observed_per_share": 2.0,
        },
        _at(jan, 8, 45),
        source="state_street",
    )
    bundle = _resolve(root, jan)
    before = caller.read()
    with pytest.raises(CaptureError, match="conflicting entitlement or receipt evidence"):
        _apply(
            caller,
            bundle,
            _command(
                "observe_ric",
                ident="ric-dec",
                actual_date=jan,
                observed_date=jan,
                observed_amount=5.0,
                receipt_id="ric-dec-deposit",
                revision="rec-v1",
            ),
        )
    assert caller.read() == before
    observed = _apply(
        caller,
        bundle,
        _command(
            "observe_ric",
            ident="ric-dec",
            actual_date=jan,
            observed_date=jan,
            observed_amount=6.0,
            receipt_id="ric-dec-deposit",
            revision="rec-v1",
        ),
    )
    assert observed["cash"] == 1006

    # Evidence with mismatched observed_per_share (1.5 vs 2.0 entitled) must be rejected even when
    # the command's observed_amount (6.0) matches the entitled total.
    bad_dir = tmp_path / "wrong_rate"
    bad_dir.mkdir()
    bad_caller = _caller(bad_dir)
    bad_root = bad_dir / "capture"
    _capture(bad_root, _EX, distributions={"SPY": ("ric-dec", 2.0, jan)})
    _record(
        bad_root,
        "SPY",
        "payable_date",
        "ric-dec",
        {"event_id": "ric-dec", "payable_date": jan},
        _at(_EX, 8),
    )
    _apply(
        bad_caller,
        _resolve(bad_root, _EX),
        _command(
            "entitle",
            ident="ric-dec",
            economic_id="ric-dec",
            symbol="SPY",
            per_share=2.0,
            ex_date=_EX,
            pay_date=jan,
            issuer="ric",
            ric_facts={
                "declaration": "2026-12-10",
                "record": _EX,
                "known_date": _EX,
                "earliest_cash_date": jan,
            },
        ),
    )
    _capture(bad_root, _YEAR_END)
    _apply(
        bad_caller,
        _resolve(bad_root, _YEAR_END),
        _command("assess_year", day=_YEAR_END, year=2026),
        _command("mark", day=_YEAR_END, prices={"SPY": 110, "BIL": 110}),
    )
    _capture(bad_root, jan)
    _record(
        bad_root,
        "SPY",
        "receipt",
        "ric-dec-receipt-wrong-rate",
        {
            "event_id": "ric-dec",
            "actual_date": jan,
            "receipt_id": "ric-dec-deposit-wrong",
            "revision": "rec-v2",
            "observed_per_share": 1.5,
        },
        _at(jan, 8, 50),
        source="state_street",
    )
    bad_before = bad_caller.read()
    with pytest.raises(CaptureError, match="per-share receipt disagrees with entitlement"):
        _apply(
            bad_caller,
            _resolve(bad_root, jan),
            _command(
                "observe_ric",
                ident="ric-dec",
                actual_date=jan,
                observed_date=jan,
                observed_amount=6.0,
                receipt_id="ric-dec-deposit-wrong",
                revision="rec-v2",
            ),
        )
    assert bad_caller.read() == bad_before


def test_b5_adapter_blocks_afternoon_classification_from_triggering_morning_settle_tax(
    tmp_path: Path,
) -> None:
    caller = _caller(tmp_path)
    root = tmp_path / "capture"
    _capture(root, _EX, distributions={"BIL": ("prior", 5, _YEAR_END)})
    _apply(caller, _resolve(root, _EX), _entitle(_EX, "prior", "BIL", 5, _YEAR_END))
    _capture(root, _YEAR_END)
    _record(
        root,
        "BIL",
        "receipt",
        "prior-receipt",
        {"event_id": "prior", "actual_date": _YEAR_END, "receipt_id": "deposit"},
        _at(_YEAR_END, 8),
    )
    _apply(
        caller,
        _resolve(root, _YEAR_END),
        _command("receive", ident="prior", day=_YEAR_END),
        _command("assess_year", day=_YEAR_END, year=2026),
    )
    _capture(root, _DAY)
    facts = {
        "source": "state_street",
        "revision": "tax-v1",
        "available": _DAY,
        "eligible_fraction": 0.0,
        "ordinary": True,
    }
    _record(
        root,
        "BIL",
        "classification",
        "prior-class",
        {"event_id": "prior", "classification": facts, "revision": "tax-v1", "tax_year": 2026},
        _at(_DAY, 12),
        source="state_street",
    )
    bundle = _resolve(root, _DAY)
    assert bundle.morning_actions.classifications == ()
    assert bundle.evening_actions.classifications[0]["event_id"] == "prior"
    classify = _command(
        "classify_in_year_ric",
        ident="prior",
        payment_date=_DAY,
        classification=facts,
        sales=[],
    )
    settle = _command("settle_tax", day=_DAY, sales=[])
    before = caller.read()
    assert before["unpaid_tax"] == 0
    with pytest.raises(CaptureError, match="morning|afternoon"):
        _apply(caller, bundle, classify, settle, _fill(_DAY))
    assert caller.read() == before
    mark = _command("mark", day=_DAY, prices={"SPY": 110, "BIL": 110})
    with pytest.raises(CaptureError, match="morning|afternoon"):
        _apply(caller, bundle, _fill(_DAY), mark, classify)
    closed = _apply(caller, bundle, _fill(_DAY), classify, mark)
    assert closed["unpaid_tax"] == pytest.approx(3.7)


@pytest.mark.parametrize("terminal_kind", ["begin_terminal", "terminal_liquidate"])
def test_b5_adapter_verifies_exact_5bps_fee_and_slippage_cost_parity(
    tmp_path: Path,
    terminal_kind: str,
) -> None:
    caller = _caller(tmp_path)
    root = tmp_path / "capture"
    _capture(root, _YEAR_END)
    bundle = _resolve(root, _YEAR_END)
    buy = _fill(_YEAR_END)
    sale = _fill(_YEAR_END, side="sell", cost=_SELL_COST_100)
    mark = _command("mark", day=_YEAR_END, prices={"SPY": 110, "BIL": 110})
    before = caller.read()
    for bad in (0, 0.1, _BUY_COST_100 + 2e-9):
        with pytest.raises(CaptureError, match="cost"):
            _apply(caller, bundle, _fill(_YEAR_END, cost=bad))
    with pytest.raises(CaptureError, match="cost"):
        _apply(caller, bundle, _fill(_YEAR_END, side="sell", cost=_BUY_COST_100))
    terminal = _command(
        terminal_kind,
        day=_YEAR_END,
        prices={"SPY": 110, "BIL": 110},
        costs={"SPY": 0.3299175, "BIL": 0.219945},
    )
    wrong_terminal = {
        **terminal,
        "inputs": {**terminal["inputs"], "costs": {"SPY": 0.33, "BIL": 0.219945}},
    }
    with pytest.raises(CaptureError, match="cost"):
        _apply(caller, bundle, sale, buy, mark, wrong_terminal)
    assert caller.read() == before
    result = _apply(caller, bundle, sale, buy, mark, terminal)
    assert result["scoring_mark"]["day"] == _YEAR_END
    assert _apply(caller, bundle, sale, buy, mark, terminal) == result


def test_b5_adapter_enforces_morning_order_entitle_split_receipt_settle_tax_fill(
    tmp_path: Path,
) -> None:
    caller = _caller(tmp_path)
    root = tmp_path / "capture"
    _capture(root, _EX, distributions={"SPY": ("prior", 5, _YEAR_END)})
    _apply(caller, _resolve(root, _EX), _entitle(_EX, "prior", "SPY", 5, _YEAR_END))
    _capture(root, _YEAR_END)
    assessed = _apply(
        caller,
        _resolve(root, _YEAR_END),
        _fill(_YEAR_END, side="sell", cost=_SELL_COST_100),
        _command("assess_year", day=_YEAR_END, year=2026),
    )
    assert assessed["unpaid_tax"] == pytest.approx(7.36300925, abs=1e-9, rel=0)
    _capture(
        root,
        _DAY,
        split=_split(_DAY, 2),
        distributions={"SPY": ("new", 1, "2027-01-05")},
    )
    _record(
        root,
        "SPY",
        "receipt",
        "prior-receipt",
        {"event_id": "prior", "actual_date": _YEAR_END, "receipt_id": "prior-deposit"},
        _at(_DAY, 9),
    )
    bundle = _resolve(root, _DAY)
    entitle = _entitle(_DAY, "new", "SPY", 1, "2027-01-05")
    split = _command("split", day=_DAY, ratio=2, symbol="BIL")
    receive = _command("receive", ident="prior", day=_YEAR_END, observed_date=_DAY)
    sale = {"symbol": "BIL", "qty": 1, "price": 100, "date": _DAY, "cost": _SELL_COST_100}
    settle = _command("settle_tax", day=_DAY, sales=[sale])
    fill = _fill(_DAY)
    before = caller.read()
    for commands in (
        (split, entitle, receive, settle, fill),
        (entitle, receive, split, settle, fill),
        (entitle, split, settle, receive, fill),
        (entitle, split, receive, fill, settle),
    ):
        with pytest.raises(CaptureError, match="order|morning"):
            _apply(caller, bundle, *commands)
    bad_settle = _command("settle_tax", day=_DAY, sales=[{**sale, "cost": _BUY_COST_100}])
    with pytest.raises(CaptureError, match="cost"):
        _apply(caller, bundle, entitle, split, receive, bad_settle, fill)
    assert caller.read() == before
    result = _apply(
        caller,
        bundle,
        entitle,
        split,
        receive,
        settle,
        fill,
        _command("audit", day=_DAY),
    )
    kinds = iter(item["kind"] for item in result["audit"] if item["date"] == _DAY)
    for kind in ("distribution_entitlement", "split", "distribution_receipt", "tax_payment", "buy"):
        assert kind in kinds
    assert result["unpaid_tax"] == 0


@pytest.mark.parametrize("disposition", ["fractional", "capture_cash", "command_cash"])
def test_b5_adapter_rejects_fractional_split_or_cash_in_lieu_without_mutating_head(
    tmp_path: Path,
    disposition: str,
) -> None:
    caller = _caller(tmp_path, bil_qty=1)
    root = tmp_path / "capture"
    ratio = 0.5 if disposition == "fractional" else 2
    split = _split(_YEAR_END, ratio)
    if disposition == "capture_cash":
        split["cash_in_lieu"] = 0
    _capture(root, _YEAR_END, split=split)
    command = _command("split", day=_YEAR_END, symbol="BIL", ratio=ratio)
    if disposition == "command_cash":
        command["inputs"]["cash_in_lieu"] = 2
    initial = (caller.path.read_bytes(), (tmp_path / "journal.json").read_bytes())
    with pytest.raises(CaptureError, match="fractional|cash.in.lieu"):
        _apply(caller, _resolve(root, _YEAR_END), command)
    assert (caller.path.read_bytes(), (tmp_path / "journal.json").read_bytes()) == initial


def _xlsx(*rows: tuple[str, ...]) -> bytes:
    header = (
        "TICKER",
        "EX-DATE",
        "RECORD DATE",
        "PAYABLE DATE",
        "DIVIDEND ($)",
        "SHORT TERM CAPITAL GAIN ($)",
        "LONG TERM CAPITAL GAIN ($)",
        "FREQUENCY",
        "NON-DIVIDEND DISTRIBUTION ($)",
    )
    xml_rows = []
    for index, row in enumerate((header, *rows), 1):
        cells = [
            f'<c r="{col}{index}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
            for col, value in zip("ABCDEFGHI", row, strict=True)
        ]
        xml_rows.append(f"<row>{''.join(cells)}</row>")
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(xml_rows)}</sheetData></worksheet>",
        )
    return data.getvalue()


def test_ssga_bil_parser_handles_monthly_distributions_and_rejects_unmodeled_cap_gain() -> None:
    bil = ("BIL", "12/1/2026", "12/1/2026", "12/4/2026", "0.25", "", "", "Monthly", "")
    spy = ("SPY", "12/18/2026", "12/18/2026", "1/29/2027", "1.75", "0.2", "", "Quarterly", "")
    workbook = _xlsx(bil, spy)
    assert contract.parse_ssga_distributions_xlsx(workbook, symbol="BIL") == [
        {
            "ticker": "BIL",
            "ex_date": "2026-12-01",
            "record_date": "2026-12-01",
            "pay_date": "2026-12-04",
            "dividend": 0.25,
            "stcg": 0.0,
            "ltcg": 0.0,
            "frequency": "Monthly",
        }
    ]
    assert contract.parse_ssga_spy_distributions_xlsx(workbook)[0]["stcg"] == 0.2
    for index in (5, 6, 8):
        bad = list(bil)
        bad[index] = "0.01"
        with pytest.raises(CaptureError, match="unmodeled"):
            contract.parse_ssga_distributions_xlsx(_xlsx(tuple(bad)), symbol="BIL")


def test_b5_adapter_binds_entitlement_issuer_and_cross_year_ric_facts(tmp_path: Path) -> None:
    (tmp_path / "same").mkdir()
    caller_same = _caller(tmp_path / "same")
    root_same = tmp_path / "cap_same"
    _capture(root_same, _DAY, distributions={"SPY": ("same-div", 1.0, "2027-01-08")})
    bundle_same = _resolve(root_same, _DAY)
    same_initial = caller_same.read()
    for bad_entitle in (
        {
            "kind": "entitle",
            "inputs": {
                "ident": "same-div",
                "economic_id": "same-div",
                "symbol": "SPY",
                "per_share": 1.0,
                "ex_date": _DAY,
                "pay_date": "2027-01-08",
                "source_pin": _PIN,
            },
        },
        _command(
            "entitle",
            ident="same-div",
            economic_id="same-div",
            symbol="SPY",
            per_share=1.0,
            ex_date=_DAY,
            pay_date="2027-01-08",
            issuer="non_ric_non_reit",
        ),
    ):
        with pytest.raises(CaptureError, match="entitlement"):
            _apply(caller_same, bundle_same, bad_entitle)
        assert caller_same.read() == same_initial

    (tmp_path / "cross").mkdir()
    caller_cross = _caller(tmp_path / "cross")
    root_cross = tmp_path / "cap_cross"
    _capture(root_cross, _EX, distributions={"SPY": ("ric-dec", 2.0, "2027-01-11")})
    bundle_cross = _resolve(root_cross, _EX)
    cross_initial = caller_cross.read()
    good_facts = {
        "declaration": "2026-12-10",
        "record": _EX,
        "known_date": _EX,
        "earliest_cash_date": "2027-01-11",
    }
    for overrides in (
        {"issuer": "ric_in_year", "ric_facts": None},
        {"ric_facts": {**good_facts, "declaration": "2026-12-01"}},
        {"ric_facts": {**good_facts, "record": "2026-12-29"}},
        {"ric_facts": {**good_facts, "known_date": "2026-12-29"}},
        {"ric_facts": {**good_facts, "earliest_cash_date": "2027-01-12"}},
    ):
        params = {"issuer": "ric", "ric_facts": good_facts, **overrides}
        with pytest.raises(CaptureError, match="entitlement"):
            _apply(
                caller_cross,
                bundle_cross,
                _command(
                    "entitle",
                    ident="ric-dec",
                    economic_id="ric-dec",
                    symbol="SPY",
                    per_share=2.0,
                    ex_date=_EX,
                    pay_date="2027-01-11",
                    **params,
                ),
            )
        assert caller_cross.read() == cross_initial


def test_b5_adapter_separates_morning_evening_receipt_revisions_and_allows_zero_share_arm(
    tmp_path: Path,
) -> None:
    (tmp_path / "zero_bil").mkdir()
    caller = _caller(tmp_path / "zero_bil", bil_qty=0)
    root = tmp_path / "capture"
    _capture(root, _EX, distributions={"BIL": ("bil-dec", 2.0, "2027-01-11")})
    _apply(
        caller,
        _resolve(root, _EX),
        _command(
            "entitle",
            ident="bil-dec",
            economic_id="bil-dec",
            symbol="BIL",
            per_share=2.0,
            ex_date=_EX,
            pay_date="2027-01-11",
            issuer="ric",
            ric_facts={
                "declaration": "2026-12-10",
                "record": _EX,
                "known_date": _EX,
                "earliest_cash_date": "2027-01-11",
            },
        ),
    )
    _capture(root, _YEAR_END)
    _apply(
        caller,
        _resolve(root, _YEAR_END),
        _command("assess_year", day=_YEAR_END, year=2026),
        _command("mark", day=_YEAR_END, prices={"SPY": 110}),
    )
    jan = "2027-01-11"
    _capture(root, jan)
    _record(
        root,
        "BIL",
        "receipt",
        "bil-dec-receipt",
        {
            "event_id": "bil-dec",
            "actual_date": jan,
            "receipt_id": "bil-dec-deposit",
            "revision": "rec-v1",
            "observed_per_share": 2.0,
        },
        _at(jan, 8, 50),
        source="state_street",
    )
    _record(
        root,
        "BIL",
        "receipt",
        "bil-dec-receipt",
        {
            "event_id": "bil-dec",
            "actual_date": jan,
            "receipt_id": "bil-dec-deposit",
            "revision": "rec-v2",
            "observed_per_share": 2.5,
        },
        _at(jan, 16, 30),
        source="state_street",
    )
    received = _apply(
        caller,
        _resolve(root, jan),
        _command(
            "observe_ric",
            ident="bil-dec",
            actual_date=jan,
            observed_date=jan,
            observed_amount=0.0,
            receipt_id="bil-dec-deposit",
            revision="rec-v1",
        ),
        _command("mark", day=jan, prices={"SPY": 110}),
    )
    assert received["cash"] == pytest.approx(1000.0)


def test_b5_resolver_enforces_nyse_session_and_post_close_price_availability(
    tmp_path: Path,
) -> None:
    weekend = "2027-11-27"
    _capture(tmp_path / "wknd", weekend, action_at=_at(weekend, 8), price_at=_at(weekend, 20, 15))
    with pytest.raises(CaptureError, match="NYSE session"):
        _resolve(tmp_path / "wknd", weekend)

    early = "2027-11-26"
    _capture(tmp_path / "preclose", early, price_at=_at(early, 12, 59))
    with pytest.raises(CaptureError, match="precedes the close"):
        _resolve(tmp_path / "preclose", early)

    _capture(tmp_path / "onclose", early, price_at=_at(early, 13))
    bundle = _resolve(tmp_path / "onclose", early)
    assert bundle.prices["SPY"] == (100, 110)


def test_b5_positive_share_morning_receipt_ignores_evening_revision_and_binds_payable_known_date(
    tmp_path: Path,
) -> None:
    (tmp_path / "pos").mkdir()
    caller = _caller(tmp_path / "pos", bil_qty=2)
    root = tmp_path / "capture"
    # Massive distribution row lacks declaration/record/earliest_cash_date; a later issuer
    # payable row supplies them, so known_date must advance to the payable availability date.
    for symbol in _PAIR:
        _record(
            root,
            symbol,
            "price",
            _YEAR_END,
            {"session_date": _YEAR_END, "adjusted": False, "o": 100, "c": 110},
            _at(_YEAR_END, 20, 15),
        )
        _record(
            root,
            symbol,
            "action_coverage",
            f"split:{_YEAR_END}",
            {
                "stream": "split",
                "start_date": _YEAR_END,
                "end_date": _YEAR_END,
                "complete": True,
                "events": [],
            },
            _at(_EX, 8),
        )
    _record(
        root,
        "SPY",
        "action_coverage",
        f"distribution:{_YEAR_END}",
        {
            "stream": "distribution",
            "start_date": _YEAR_END,
            "end_date": _YEAR_END,
            "complete": True,
            "events": [],
        },
        _at(_EX, 8),
    )
    _record(
        root,
        "BIL",
        "distribution",
        "bil-late-payable",
        {
            "effective_date": _YEAR_END,
            "ex_dividend_date": _YEAR_END,
            "amount": 2.0,
            "cash_amount": 2.0,
            "tax_character": "unknown",
            "pay_date": "2027-01-11",
        },
        _at(_EX, 8),
    )
    _record(
        root,
        "BIL",
        "action_coverage",
        f"distribution:{_YEAR_END}",
        {
            "stream": "distribution",
            "start_date": _YEAR_END,
            "end_date": _YEAR_END,
            "complete": True,
            "events": ["bil-late-payable"],
        },
        _at(_EX, 8),
    )
    _record(
        root,
        "BIL",
        "payable",
        "bil-late-payable",
        {
            "event_id": "bil-late-payable",
            "pay_date": "2027-01-11",
            "payable_date": "2027-01-11",
            "declaration_date": "2026-12-10",
            "record_date": _YEAR_END,
            "earliest_cash_date": "2027-01-08",
        },
        _at(_YEAR_END, 8, 30),
        source="state_street",
    )
    ye_bundle = _resolve(root, _YEAR_END)
    facts = ye_bundle.morning_actions.distributions[0]["ric_facts"]
    assert facts == {
        "declaration": "2026-12-10",
        "record": _YEAR_END,
        "known_date": _YEAR_END,
        "earliest_cash_date": "2027-01-08",
    }
    _apply(
        caller,
        ye_bundle,
        _command(
            "entitle",
            ident="bil-late-payable",
            economic_id="bil-late-payable",
            symbol="BIL",
            per_share=2.0,
            ex_date=_YEAR_END,
            pay_date="2027-01-11",
            issuer="ric",
            ric_facts=facts,
        ),
        _command("assess_year", day=_YEAR_END, year=2026),
        _command("mark", day=_YEAR_END, prices={"SPY": 110, "BIL": 110}),
    )
    jan = "2027-01-11"
    _capture(root, jan)
    _record(
        root,
        "BIL",
        "receipt",
        "bil-dec-receipt",
        {
            "event_id": "bil-late-payable",
            "actual_date": jan,
            "receipt_id": "bil-dec-deposit",
            "revision": "rec-v1",
            "observed_per_share": 2.0,
        },
        _at(jan, 8, 50),
        source="state_street",
    )
    _record(
        root,
        "BIL",
        "receipt",
        "bil-dec-receipt",
        {
            "event_id": "bil-late-payable",
            "actual_date": jan,
            "receipt_id": "bil-dec-deposit",
            "revision": "rec-v2",
            "observed_per_share": 2.5,
        },
        _at(jan, 16, 30),
        source="state_street",
    )
    bundle_jan = _resolve(root, jan)
    head_before = caller.read()
    with pytest.raises(CaptureError, match="conflicting entitlement or receipt evidence|disagrees"):
        _apply(
            caller,
            bundle_jan,
            _command(
                "observe_ric",
                ident="bil-late-payable",
                actual_date=jan,
                observed_date=jan,
                observed_amount=5.0,
                receipt_id="bil-dec-deposit",
                revision="rec-v1",
            ),
        )
    assert caller.read() == head_before
    ok = _apply(
        caller,
        bundle_jan,
        _command(
            "observe_ric",
            ident="bil-late-payable",
            actual_date=jan,
            observed_date=jan,
            observed_amount=4.0,
            receipt_id="bil-dec-deposit",
            revision="rec-v1",
        ),
        _command("mark", day=jan, prices={"SPY": 110, "BIL": 110}),
    )
    assert ok["cash"] == pytest.approx(1004.0)
