"""Exercise persistent caller and shared accounting through one journal."""

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from ggTrader.lab.research_accounting_caller import DurableCaller

pytestmark = pytest.mark.study


def test_invalid_opening_does_not_leave_pending_creation(tmp_path) -> None:
    """A deterministic invalid opening must not strand caller intent."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    with pytest.raises(ValueError):
        DurableCaller.create(
            state,
            journal,
            backend,
            {"cash": -1, "source_pin": "s1"},
            {"version": 1, "events": []},
        )
    assert not state.exists()
    assert not journal.exists()
    assert (
        DurableCaller.create(
            state,
            journal,
            backend,
            {"cash": 1, "source_pin": "s1"},
            {"version": 1, "events": []},
        ).read()["cash"]
        == 1
    )


def test_owner_journal_reopens_with_retained_independent_head(tmp_path) -> None:
    """A cash opening and sale survive replay through the public caller."""
    name = "ggTrader.lab.research_accounting_journal"
    assert importlib.util.find_spec(name) is not None, "Shared journal is missing"
    backend = importlib.import_module(name)
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 100, "source_pin": "s1"}, {"version": 1, "events": []}
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    result = caller.transact(
        "sell",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 120,
                "day": "2025-02-02",
                "source_pin": "s1",
            },
        },
    )
    assert result["cash"] == pytest.approx(120)
    reopened = DurableCaller(state, backend)
    assert reopened.read() == result
    saved = json.loads(journal.read_text())
    saved["transactions"] = saved["transactions"][:-1]
    journal.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="head"):
        reopened.read()


@pytest.mark.parametrize("version", [1, 24])
def test_uncertain_commit_retries_only_exact_request(tmp_path, monkeypatch, version: int) -> None:
    """A committed journal write followed by a lost response is applied once."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": version, "events": []},
    )
    actual_write = backend._write

    def lost_response(path, data):
        actual_write(path, data)
        raise OSError("uncertain journal commit")

    monkeypatch.setattr(backend, "_write", lost_response)
    command = {
        "kind": "interest",
        "inputs": {"amount": 20, "day": "2025-01-02", "source_pin": "s1"},
    }
    with pytest.raises(OSError, match="uncertain"):
        caller.transact("interest", command)
    monkeypatch.setattr(backend, "_write", actual_write)
    caller = DurableCaller(state, backend)
    with pytest.raises(ValueError, match="recovery"):
        caller.transact("other", command)
    assert caller.transact("interest", command)["cash"] == pytest.approx(120)
    assert len(json.loads(journal.read_text())["transactions"]) == 1


@pytest.mark.parametrize("version", [1, 24])
def test_non_ric_january_case_replays_through_durable_owner(tmp_path, version: int) -> None:
    """A fictional ordinary distribution and its tax survive full journal replay."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    expected = {
        "ident": "d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-02",
        "source_pin": "s1",
        "issuer": "non_ric_non_reit",
    }
    if version >= 18:
        expected["economic_id"] = "issuer-d"
    manifest = {"version": version, "events": []}
    if version >= 2:
        manifest["events"].append(
            {"revision": "r1", "known_date": "2024-11-15", "inputs": expected}
        )
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        manifest,
    )
    commands = [
        (
            "entitle",
            {**expected, **({"manifest_revision": "r1"} if version >= 2 else {})},
        ),
        (
            "close_and_fund",
            {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        ),
        ("receive", {"ident": "d", "day": "2025-01-02", "source_pin": "s1"}),
        (
            "classify",
            {"ident": "d", "character": "unqualified", "day": "2025-01-02", "source_pin": "s1"},
        ),
        (
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 150,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        ),
        ("close_year", {"year": 2025, "day": "2025-12-31", "source_pin": "s1"}),
    ]
    for index, (kind, inputs) in enumerate(commands):
        result = caller.transact(str(index), {"kind": kind, "inputs": inputs})
    assert result["cash"] == pytest.approx(145.6)
    assert DurableCaller(tmp_path / "caller.json", backend).read() == result
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-12-31", "source_pin": "s1"}}
    )
    events = audit["audit"]
    assessments = [event for event in events if event["kind"] == "tax_assessment"]
    assert [(event["payload"]["year"], event["payload"]["amount"]) for event in assessments] == [
        (2024, pytest.approx(0)),
        (2025, pytest.approx(14.4)),
    ]
    receipt_index = next(
        i for i, event in enumerate(events) if event["kind"] == "distribution_receipt"
    )
    sale_index = next(i for i, event in enumerate(events) if event["kind"] == "sell")
    assert receipt_index < sale_index
    assert events[receipt_index]["date"] == events[sale_index]["date"] == "2025-01-02"
    assert events[sale_index]["payload"]["basis"] == pytest.approx(100)
    assert events[sale_index]["payload"]["gain"] == pytest.approx(50)


def test_bad_command_does_not_strand_durable_caller(tmp_path) -> None:
    """A deterministic invalid request leaves no pending retry behind."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 1, "events": []},
    )
    with pytest.raises(ValueError):
        caller.transact("bad", {"kind": "fill", "inputs": {}})
    assert caller.read()["cash"] == pytest.approx(100)


def test_ric_receipt_revision_survives_journal_replay(tmp_path) -> None:
    """The RIC case pays $2.40 in 2024 and $12 in 2025 through one owner."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        {"version": 1, "events": []},
    )
    commands = [
        (
            "entitle",
            {
                "ident": "d",
                "symbol": "X",
                "per_share": 10,
                "ex_date": "2024-12-02",
                "pay_date": "2025-01-02",
                "source_pin": "s1",
                "issuer": "ric",
                "ric_facts": {
                    "declaration": "2024-11-15",
                    "record": "2024-12-03",
                    "known_date": "2024-11-15",
                    "earliest_cash_date": "2025-01-02",
                },
            },
        ),
        (
            "close_and_fund",
            {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        ),
        (
            "settle_ric",
            {
                "ident": "d",
                "actual_date": "2025-01-02",
                "observed_date": "2025-01-02",
                "payment_date": "2025-01-02",
                "source_pin": "s1",
                "observed_amount": 10,
                "as_of": "2025-01-02",
            },
        ),
        (
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 150,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        ),
        ("close_year", {"year": 2025, "day": "2025-12-31", "source_pin": "s1"}),
    ]
    for index, (kind, inputs) in enumerate(commands):
        result = caller.transact(str(index), {"kind": kind, "inputs": inputs})
    assert result["cash"] == pytest.approx(145.6)
    assert DurableCaller(tmp_path / "caller.json", backend).read() == result


def test_pinned_manifest_requires_entitlement_before_ex_date_action(tmp_path) -> None:
    """An expected event cannot be skipped while trading past its ex-date."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    event = {
        "revision": "r1",
        "known_date": "2025-04-01",
        "inputs": {
            "ident": "d",
            "symbol": "X",
            "per_share": 1,
            "ex_date": "2025-05-01",
            "pay_date": "2025-05-15",
            "source_pin": "s1",
        },
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    before = caller.read()
    with pytest.raises(ValueError, match="entitlement"):
        caller.transact(
            "skip",
            {
                "kind": "fill",
                "inputs": {
                    "side": "sell",
                    "symbol": "X",
                    "qty": 1,
                    "price": 100,
                    "day": "2025-05-01",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before
    caller.transact(
        "event",
        {
            "kind": "entitle",
            "inputs": {
                "ident": "d",
                "symbol": "X",
                "per_share": 1,
                "ex_date": "2025-05-01",
                "pay_date": "2025-05-15",
                "source_pin": "s1",
                "manifest_revision": "r1",
            },
        },
    )
    caller.transact(
        "sell",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 99,
                "day": "2025-05-01",
                "source_pin": "s1",
            },
        },
    )
    assert DurableCaller(tmp_path / "caller.json", backend).read()["cash"] == pytest.approx(99)


def test_conflicting_expected_event_persists_block(tmp_path) -> None:
    """An invalid asserted revision creates a retained stop across restart."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    event = {
        "revision": "r1",
        "known_date": "2025-04-01",
        "inputs": {
            "ident": "d",
            "symbol": "X",
            "per_share": 1,
            "ex_date": "2025-05-01",
            "pay_date": "2025-05-15",
            "source_pin": "s1",
        },
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    with pytest.raises(backend.JournalBlocked):
        caller.transact(
            "bad",
            {
                "kind": "entitle",
                "inputs": {
                    "ident": "d",
                    "symbol": "X",
                    "per_share": 1,
                    "ex_date": "2025-05-01",
                    "pay_date": "2025-05-15",
                    "source_pin": "s1",
                    "manifest_revision": "r2",
                },
            },
        )
    assert DurableCaller(tmp_path / "caller.json", backend).read()["blocked"] is True


def test_conflict_stop_uncertain_commit_recovers_with_same_request(tmp_path, monkeypatch) -> None:
    """A lost blocked reply is recovered from the exact retained request."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    event = {
        "revision": "r1",
        "known_date": "2025-04-01",
        "inputs": {
            "ident": "d",
            "symbol": "X",
            "per_share": 1,
            "ex_date": "2025-05-01",
            "pay_date": "2025-05-15",
            "source_pin": "s1",
        },
    }
    state, journal = tmp_path / "caller.json", tmp_path / "book.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    actual_write = backend._write

    def lost_response(path, value):
        actual_write(path, value)
        raise OSError("uncertain stop")

    monkeypatch.setattr(backend, "_write", lost_response)
    command = {"kind": "entitle", "inputs": {**event["inputs"], "manifest_revision": "r2"}}
    with pytest.raises(OSError, match="uncertain"):
        caller.transact("bad", command)
    monkeypatch.setattr(backend, "_write", actual_write)
    caller = DurableCaller(state, backend)
    with pytest.raises(backend.JournalBlocked):
        caller.transact("bad", command)
    assert caller.read()["blocked"] is True
    assert len(json.loads(journal.read_text())["transactions"]) == 1


def test_manifest_rejects_changed_economic_terms_even_with_same_revision(tmp_path) -> None:
    """A matching event ID and revision do not authorize different cash terms."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "d",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    event = {"revision": "r1", "known_date": "2025-04-01", "inputs": inputs}
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    changed = {**inputs, "per_share": 2, "manifest_revision": "r1"}
    with pytest.raises(backend.JournalBlocked):
        caller.transact("event", {"kind": "entitle", "inputs": changed})
    assert caller.read()["cash"] == 100
    assert caller.read()["blocked"] is True


def test_manifest_reused_id_conflict_durably_blocks(tmp_path) -> None:
    """A revised event cannot evade the stop by reusing its registration ID."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "d",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    event = {"revision": "r1", "known_date": "2025-04-01", "inputs": inputs}
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    command = {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r1"}}
    caller.transact("event", command)
    conflict = {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r2"}}
    with pytest.raises(backend.JournalBlocked):
        caller.transact("event", conflict)
    assert DurableCaller(tmp_path / "caller.json", backend).read()["blocked"] is True


def test_reused_id_stop_recovery_binds_original_request(tmp_path, monkeypatch) -> None:
    """A lost conflicting-stop response recovers only its own exact request."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "d",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    event = {"revision": "r1", "known_date": "2025-04-01", "inputs": inputs}
    state, journal = tmp_path / "caller.json", tmp_path / "book.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    caller.transact("event", {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r1"}})
    original = backend._write

    def lost_response(path, value):
        original(path, value)
        raise OSError("uncertain conflict")

    monkeypatch.setattr(backend, "_write", lost_response)
    conflict = {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r2"}}
    with pytest.raises(OSError, match="uncertain"):
        caller.transact("event", conflict)
    monkeypatch.setattr(backend, "_write", original)
    caller = DurableCaller(state, backend)
    with pytest.raises(backend.JournalBlocked):
        caller.transact("event", conflict)
    saved = json.loads(journal.read_text())
    assert saved["transactions"][-1]["origin"]["caller_id"] == "event"
    assert caller.read()["blocked"] is True
    origin = saved["transactions"][-1]["origin"]
    first = backend._conflict_id(origin, set())
    assert backend._conflict_id(origin, {first}) == first + ":1"


def test_later_expected_registration_cannot_skip_earlier_event(tmp_path) -> None:
    """An event registered late cannot advance past a missing earlier event."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    first = {
        "ident": "a",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    later = {
        "ident": "b",
        "symbol": "Y",
        "per_share": 1,
        "ex_date": "2025-05-02",
        "pay_date": "2025-05-16",
        "source_pin": "s1",
    }
    events = [{"revision": "r1", "known_date": "2025-04-01", "inputs": x} for x in (first, later)]
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": events},
    )
    with pytest.raises(ValueError, match="earlier entitlement"):
        caller.transact(
            "later", {"kind": "entitle", "inputs": {**later, "manifest_revision": "r1"}}
        )
    assert caller.read()["blocked"] is False


def test_ric_as_of_cannot_skip_intervening_expected_event(tmp_path) -> None:
    """Settlement cannot advance past an unregistered ex-date after cash receipt."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    ric = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    later = {
        "ident": "later",
        "symbol": "Y",
        "per_share": 1,
        "ex_date": "2025-01-15",
        "pay_date": "2025-02-01",
        "source_pin": "s1",
    }
    events = [{"revision": "r1", "known_date": "2024-11-15", "inputs": x} for x in (ric, later)]
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        {"version": 2, "events": events},
    )
    caller.transact("ric", {"kind": "entitle", "inputs": {**ric, "manifest_revision": "r1"}})
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    before = caller.read()
    with pytest.raises(ValueError, match="entitlement"):
        caller.transact(
            "receipt",
            {
                "kind": "settle_ric",
                "inputs": {
                    "ident": "r",
                    "actual_date": "2025-01-10",
                    "observed_date": "2025-01-11",
                    "payment_date": "2025-01-12",
                    "as_of": "2025-01-17",
                    "observed_amount": 10,
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before


def test_conflict_reusing_unrelated_buy_id_still_blocks(tmp_path) -> None:
    """Conflicting known evidence cannot hide behind an unrelated caller ID."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "d",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    event = {"revision": "r1", "known_date": "2025-04-01", "inputs": inputs}
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    caller.transact(
        "used",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    with pytest.raises(backend.JournalBlocked):
        caller.transact(
            "used", {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "wrong"}}
        )
    assert caller.read()["blocked"] is True


def test_conflicting_later_event_blocks_before_earlier_registration(tmp_path) -> None:
    """Earlier omitted events cannot suppress a conflicting later observation."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    first = {
        "ident": "a",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    later = {
        "ident": "b",
        "symbol": "Y",
        "per_share": 1,
        "ex_date": "2025-05-02",
        "pay_date": "2025-05-16",
        "source_pin": "s1",
    }
    events = [{"revision": "r1", "known_date": "2025-04-01", "inputs": x} for x in (first, later)]
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": events},
    )
    with pytest.raises(backend.JournalBlocked):
        caller.transact(
            "later", {"kind": "entitle", "inputs": {**later, "manifest_revision": "wrong"}}
        )
    assert caller.read()["blocked"] is True


def test_conflict_reuses_other_entitlement_id(tmp_path) -> None:
    """A conflict for event B also stops when it reuses event A's caller ID."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    first = {
        "ident": "a",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    later = {
        "ident": "b",
        "symbol": "Y",
        "per_share": 1,
        "ex_date": "2025-05-02",
        "pay_date": "2025-05-16",
        "source_pin": "s1",
    }
    events = [{"revision": "r1", "known_date": "2025-04-01", "inputs": x} for x in (first, later)]
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": events},
    )
    caller.transact("event-a", {"kind": "entitle", "inputs": {**first, "manifest_revision": "r1"}})
    with pytest.raises(backend.JournalBlocked):
        caller.transact(
            "event-a", {"kind": "entitle", "inputs": {**later, "manifest_revision": "wrong"}}
        )
    assert DurableCaller(tmp_path / "caller.json", backend).read()["blocked"] is True


def test_delayed_ric_classification_survives_shared_journal_replay(tmp_path) -> None:
    """The precommitted lot-level qualification survives restart and pinning."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "book.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 12, "source_pin": "s1"}, {"version": 1, "events": []}
    )
    commands = [
        (
            "fill",
            {
                "side": "buy",
                "symbol": "X",
                "qty": 4,
                "price": 3,
                "day": "2024-11-02",
                "source_pin": "s1",
            },
        ),
        (
            "entitle",
            {
                "ident": "d",
                "symbol": "X",
                "per_share": 5,
                "ex_date": "2024-12-02",
                "pay_date": "2025-01-10",
                "source_pin": "s1",
                "issuer": "ric",
                "ric_facts": {
                    "declaration": "2024-11-15",
                    "record": "2024-12-03",
                    "known_date": "2024-11-15",
                    "earliest_cash_date": "2025-01-10",
                },
            },
        ),
        (
            "close_and_fund",
            {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        ),
        (
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 3,
                "day": "2025-01-01",
                "source_pin": "s1",
            },
        ),
        (
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 3,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        ),
        (
            "settle_ric",
            {
                "ident": "d",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "observed_amount": 20,
                "as_of": "2025-02-02",
                "classification": {
                    "eligible_fraction": 0.5,
                    "available": "2025-02-01",
                    "source": "synthetic-tax",
                    "revision": "r1",
                    "ordinary": True,
                    "complete_holding_history": True,
                    "no_diminished_risk": True,
                },
            },
        ),
    ]
    for index, (kind, inputs) in enumerate(commands):
        result = caller.transact(str(index), {"kind": kind, "inputs": inputs})
    assert result["cash"] == pytest.approx(21.875)
    assert DurableCaller(state, backend).read() == result


def test_daily_mark_is_replayed_and_prevents_later_backdating(tmp_path) -> None:
    """A saved raw-price value remains reproducible and fixes its decision date."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "book.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 100, "source_pin": "s1"}, {"version": 1, "events": []}
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    result = caller.transact(
        "mark",
        {
            "kind": "mark",
            "inputs": {
                "prices": {"X": 110},
                "day": "2025-01-05",
                "source_pin": "s1",
                "price_basis": "raw",
            },
        },
    )
    assert result["mark"] == {"day": "2025-01-05", "value": 110}
    assert DurableCaller(state, backend).read() == result
    with pytest.raises(ValueError, match="mark"):
        caller.transact(
            "backdated",
            {
                "kind": "fill",
                "inputs": {
                    "side": "sell",
                    "symbol": "X",
                    "qty": 1,
                    "price": 110,
                    "day": "2025-01-04",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == result


def test_saved_daily_mark_includes_unpaid_receivable(tmp_path) -> None:
    """The ex-date price drop and outstanding receivable retain gross value."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    event_inputs = {
        "ident": "d",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2025-05-01",
        "pay_date": "2025-05-15",
        "source_pin": "s1",
    }
    event = {"revision": "r1", "known_date": "2025-04-01", "inputs": event_inputs}
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 2, "events": [event]},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        },
    )
    caller.transact(
        "event", {"kind": "entitle", "inputs": {**event_inputs, "manifest_revision": "r1"}}
    )
    mark = caller.transact(
        "mark",
        {"kind": "mark", "inputs": {"prices": {"X": 99}, "day": "2025-05-01", "source_pin": "s1"}},
    )
    assert mark["mark"]["value"] == pytest.approx(100)
    assert DurableCaller(tmp_path / "caller.json", backend).read() == mark


def test_shared_journal_audit_exposes_dated_lot_and_tax_events(tmp_path) -> None:
    """The mixed-term hand case exposes exact lot IDs and paid tax after replay."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2025-01-01",
        "lots": [
            {"id": "long", "symbol": "X", "qty": 1, "basis": 100, "date": "2023-01-01"},
            {"id": "short", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        {"version": 1, "events": []},
    )
    caller.transact(
        "sale",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 2,
                "price": 150,
                "day": "2025-10-01",
                "source_pin": "s1",
            },
        },
    )
    caller.transact(
        "close",
        {"kind": "close_year", "inputs": {"year": 2025, "day": "2025-12-31", "source_pin": "s1"}},
    )
    result = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-12-31", "source_pin": "s1"}}
    )
    assert result["cash"] == pytest.approx(280.5)
    events = result["audit"]
    sales = [event for event in events if event["kind"] == "sell"]
    assert {event["payload"]["lot_id"] for event in sales} == {"long", "short"}
    payment = next(event for event in events if event["kind"] == "tax_payment")
    assert payment["payload"]["amount"] == pytest.approx(19.5)
    assert DurableCaller(tmp_path / "caller.json", backend).read() == result


@pytest.mark.parametrize(("buy_date", "basis"), [("2025-03-03", 900), ("2025-03-04", 700)])
@pytest.mark.parametrize("version", [1, 24])
def test_shared_journal_forward_wash_boundary(
    tmp_path, buy_date: str, basis: float, version: int
) -> None:
    """The day-30 and day-31 hand cases retain distinct replacement bases."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 2000, "source_pin": "s1"},
        {"version": version, "events": []},
    )
    for ident, side, price, day in (
        ("buy", "buy", 100, "2025-01-01"),
        ("loss", "sell", 80, "2025-02-01"),
        ("replacement", "buy", 70, buy_date),
        ("sale", "sell", 100, "2025-06-01"),
    ):
        caller.transact(
            ident,
            {
                "kind": "fill",
                "inputs": {
                    "side": side,
                    "symbol": "X",
                    "qty": 10,
                    "price": price,
                    "day": day,
                    "source_pin": "s1",
                },
            },
        )
    caller.transact(
        "close",
        {"kind": "close_year", "inputs": {"year": 2025, "day": "2025-12-31", "source_pin": "s1"}},
    )
    result = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-12-31", "source_pin": "s1"}}
    )
    sales = [event for event in result["audit"] if event["kind"] == "sell"]
    assert sales[-1]["payload"]["basis"] == pytest.approx(basis)
    assert next(event for event in result["audit"] if event["kind"] == "tax_payment")["payload"][
        "amount"
    ] == pytest.approx(24)
    assert result["cash"] == pytest.approx(2076)


@pytest.mark.parametrize("version", [1, 24])
def test_shared_journal_funding_shortfall_rolls_back_and_retries(tmp_path, version: int) -> None:
    """The failed tax payment keeps the prior head and retained lot intact."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 0, "source_pin": "s1"},
        {"version": version, "events": []},
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-06-01", "source_pin": "s1"}},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2024-07-01",
                "source_pin": "s1",
            },
        },
    )
    before = caller.read()
    with pytest.raises(ValueError):
        caller.transact(
            "fail",
            {
                "kind": "close_and_fund",
                "inputs": {
                    "year": 2024,
                    "payment_date": "2025-01-02",
                    "source_pin": "s1",
                    "sales": [],
                },
            },
        )
    assert caller.read() == before
    funded = caller.transact(
        "fund",
        {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-01-02",
                "source_pin": "s1",
                "sales": [{"symbol": "X", "qty": 1, "price": 100, "cost": 0, "date": "2025-01-02"}],
            },
        },
    )
    assert funded["cash"] == pytest.approx(76)
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-01-02", "source_pin": "s1"}}
    )
    sale = next(event for event in audit["audit"] if event["kind"] == "sell")
    assert sale["payload"]["basis"] == pytest.approx(100)
    assert next(event for event in audit["audit"] if event["kind"] == "tax_payment")["payload"][
        "amount"
    ] == pytest.approx(24)


@pytest.mark.parametrize("version", [1, 24])
def test_shared_journal_funding_gain_tax_year(tmp_path, version: int) -> None:
    """The 2025 funding gain receives its own year's tax after 2024 closes."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-10-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-09-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        {"version": version, "events": []},
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-10-10", "source_pin": "s1"}},
    )
    caller.transact(
        "fund",
        {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-01-02",
                "source_pin": "s1",
                "sales": [
                    {"symbol": "X", "qty": 1, "price": 150, "cost": 15, "date": "2025-01-02"}
                ],
            },
        },
    )
    caller.transact(
        "close",
        {"kind": "close_year", "inputs": {"year": 2025, "day": "2025-12-31", "source_pin": "s1"}},
    )
    result = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-12-31", "source_pin": "s1"}}
    )
    sale = next(event for event in result["audit"] if event["kind"] == "sell")
    assert sale["date"] == "2025-01-02"
    assert sale["payload"]["lot_id"] == "x"
    assert sale["payload"]["gain"] == pytest.approx(35)
    assessments = [
        event["payload"]["amount"] for event in result["audit"] if event["kind"] == "tax_assessment"
    ]
    assert assessments == pytest.approx([24, 8.4])
    timeline = [
        (event["kind"], event["date"])
        for event in result["audit"]
        if event["kind"] in ("tax_assessment", "sell", "tax_payment")
    ]
    assert timeline == [
        ("tax_assessment", "2024-12-31"),
        ("sell", "2025-01-02"),
        ("tax_payment", "2025-01-02"),
        ("tax_assessment", "2025-12-31"),
        ("tax_payment", "2025-12-31"),
    ]
    assert result["cash"] == pytest.approx(202.6)


def test_shared_journal_terminal_liquidation_replays(tmp_path) -> None:
    """The mixed-term terminal example liquidates atomically and survives restart."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2025-01-01",
        "lots": [
            {"id": "long", "symbol": "X", "qty": 1, "basis": 100, "date": "2023-01-01"},
            {"id": "short", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": 1, "events": []}
    )
    result = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {"X": 150}, "day": "2025-10-01", "source_pin": "s1"},
        },
    )
    assert result["cash"] == pytest.approx(280.5)
    assert DurableCaller(state, backend).read() == result
    with pytest.raises(ValueError, match="closed"):
        caller.transact(
            "later",
            {"kind": "interest", "inputs": {"amount": 1, "day": "2025-10-02", "source_pin": "s1"}},
        )


def test_year_end_value_and_january_payment_are_separate(tmp_path) -> None:
    """One atomic close records year-end value before the next-year tax debit."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-10-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-09-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": 3, "events": []}
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-10-10", "source_pin": "s1"}},
    )
    closed = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-01-01",
                "source_pin": "s1",
                "sales": [],
                "close_mark": {"prices": {"X": 100}, "price_basis": "raw"},
            },
        },
    )
    assert closed["close_mark"] == {
        "day": "2024-12-31",
        "gross_value": 200,
        "tax_liability": 24,
        "value": 176,
        "provisional": False,
    }
    assert closed["cash"] == pytest.approx(76)
    assert DurableCaller(state, backend).read() == closed
    later = caller.transact(
        "mark",
        {"kind": "mark", "inputs": {"prices": {"X": 100}, "day": "2025-01-02", "source_pin": "s1"}},
    )
    assert later["mark"]["value"] == pytest.approx(176)


def test_year_end_mark_failure_rolls_back_close(tmp_path) -> None:
    """An incomplete raw-price mark cannot commit an assessment or payment."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 1, "events": []},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2024-01-02",
                "source_pin": "s1",
            },
        },
    )
    before = caller.read()
    with pytest.raises(ValueError, match="raw"):
        caller.transact(
            "close",
            {
                "kind": "close_and_fund",
                "inputs": {
                    "year": 2024,
                    "payment_date": "2025-01-01",
                    "source_pin": "s1",
                    "sales": [],
                    "close_mark": {"prices": {}, "price_basis": "raw"},
                },
            },
        )
    assert caller.read() == before


def test_legacy_year_end_mark_keeps_original_gross_semantics(tmp_path) -> None:
    """Version 1 marks stay replay-compatible with historical gross outputs."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 0, "source_pin": "s1"},
        {"version": 1, "events": []},
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-10-10", "source_pin": "s1"}},
    )
    result = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-01-01",
                "source_pin": "s1",
                "sales": [],
                "close_mark": {"prices": {}, "price_basis": "raw"},
            },
        },
    )
    assert result["close_mark"] == {"day": "2024-12-31", "value": 100}
    assert DurableCaller(tmp_path / "caller.json", backend).read() == result


def test_year_end_ric_value_is_provisional_before_payment_evidence(tmp_path) -> None:
    """An unpaid unclassified RIC does not appear as final tax evidence."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    event = {"revision": "r1", "known_date": "2024-11-15", "inputs": inputs}
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        opening,
        {"version": 3, "events": [event]},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r1"}})
    result = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-01-01",
                "source_pin": "s1",
                "sales": [],
                "close_mark": {"prices": {"X": 100}, "price_basis": "raw"},
            },
        },
    )
    assert result["close_mark"] == {
        "day": "2024-12-31",
        "gross_value": 110,
        "tax_liability": 0,
        "value": 110,
        "provisional": True,
    }


def test_daily_mark_reports_accrued_tax_not_just_cash(tmp_path) -> None:
    """A taxable $100 credit has $76 after-tax value before its bill is paid."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 0, "source_pin": "s1"},
        {"version": 4, "events": []},
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-06-01", "source_pin": "s1"}},
    )
    marked = caller.transact(
        "mark", {"kind": "mark", "inputs": {"prices": {}, "day": "2024-06-02", "source_pin": "s1"}}
    )
    assert marked["mark"] == {
        "day": "2024-06-02",
        "gross_value": 100,
        "tax_liability": 24,
        "value": 76,
        "provisional": False,
    }
    assert DurableCaller(tmp_path / "caller.json", backend).read() == marked
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    after = caller.transact(
        "after", {"kind": "mark", "inputs": {"prices": {}, "day": "2025-01-02", "source_pin": "s1"}}
    )
    assert after["mark"] == {
        "day": "2025-01-02",
        "gross_value": 76,
        "tax_liability": 0,
        "value": 76,
        "provisional": False,
    }


def test_daily_mark_flags_unresolved_wash_as_provisional(tmp_path) -> None:
    """An unexpired loss cannot be presented as a finalized tax value."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 100, "source_pin": "s1"},
        {"version": 4, "events": []},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "day": "2024-01-01",
                "source_pin": "s1",
            },
        },
    )
    caller.transact(
        "loss",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 50,
                "day": "2024-05-01",
                "source_pin": "s1",
            },
        },
    )
    result = caller.transact(
        "mark", {"kind": "mark", "inputs": {"prices": {}, "day": "2024-05-02", "source_pin": "s1"}}
    )
    assert result["mark"]["provisional"] is True
    later = caller.transact(
        "later", {"kind": "mark", "inputs": {"prices": {}, "day": "2024-06-02", "source_pin": "s1"}}
    )
    assert later["mark"]["provisional"] is True


def test_version_three_daily_mark_remains_gross(tmp_path) -> None:
    """Existing version 3 daily marks retain their original replay shape."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        backend,
        {"cash": 0, "source_pin": "s1"},
        {"version": 3, "events": []},
    )
    caller.transact(
        "income",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-06-01", "source_pin": "s1"}},
    )
    result = caller.transact(
        "mark", {"kind": "mark", "inputs": {"prices": {}, "day": "2024-06-02", "source_pin": "s1"}}
    )
    assert result["mark"] == {"day": "2024-06-02", "value": 100}
    assert DurableCaller(tmp_path / "caller.json", backend).read() == result


def test_pre_v4_v3_wash_mark_replays_with_original_head(tmp_path) -> None:
    """The pre-change v3 mark keeps its old provisional rule and original bytes."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    fixture = Path(__file__).parent / "fixtures" / "pre-v4-v3-wash-mark.json"
    data = fixture.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "12057bf56977fda880c5edfa2c60186a49d012bc83a0021a4b5c631564e97ef8"
    )
    journal = tmp_path / "legacy.json"
    journal.write_bytes(data)
    result = backend.read(
        journal, "603c9b33e1c7e242068d4ff808f8715ee93439a0dc0b6c30d23d3e71ab4fbdfd"
    )
    assert result["close_mark"]["provisional"] is False
    assert journal.read_bytes() == data


def test_conservative_ric_receivable_allows_known_cash_trading(tmp_path) -> None:
    """The precommitted case trades known cash and never spends an unseen receipt."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    event = {"revision": "r1", "known_date": "2024-11-15", "inputs": inputs}
    opening = {
        "kind": "lots",
        "cash": 50,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": 5, "events": [event]}
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r1"}})
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "Y",
                "qty": 1,
                "price": 50,
                "day": "2025-01-12",
                "source_pin": "s1",
            },
        },
    )
    before = caller.transact(
        "mark-before",
        {
            "kind": "mark",
            "inputs": {"prices": {"X": 100, "Y": 50}, "day": "2025-01-12", "source_pin": "s1"},
        },
    )
    assert before["cash"] == 0
    assert before["mark"]["gross_value"] == pytest.approx(160)
    assert before["mark"]["provisional"] is True
    with pytest.raises(ValueError, match="RIC"):
        caller.transact(
            "direct-receive",
            {"kind": "receive", "inputs": {"ident": "r", "day": "2025-01-15", "source_pin": "s1"}},
        )
    assert caller.read() == before
    with pytest.raises(ValueError, match="cash"):
        caller.transact(
            "overspend",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "Z",
                    "qty": 1,
                    "price": 1,
                    "day": "2025-01-13",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before
    caller.transact(
        "observe",
        {
            "kind": "observe_ric",
            "inputs": {
                "ident": "r",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "source_pin": "s1",
                "observed_amount": 10,
                "receipt_id": "receipt",
                "revision": "r1",
            },
        },
    )
    observed = caller.transact(
        "mark-observed",
        {
            "kind": "mark",
            "inputs": {"prices": {"X": 100, "Y": 50}, "day": "2025-01-15", "source_pin": "s1"},
        },
    )
    assert observed["cash"] == pytest.approx(10)
    assert observed["mark"]["gross_value"] == pytest.approx(160)
    with pytest.raises(ValueError, match="RIC"):
        caller.transact(
            "direct-classify",
            {
                "kind": "classify",
                "inputs": {
                    "ident": "r",
                    "character": "unqualified",
                    "day": "2025-02-01",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == observed
    caller.transact(
        "classify",
        {
            "kind": "classify_ric",
            "inputs": {
                "ident": "r",
                "available_date": "2025-02-01",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "character": "unqualified",
                "classification_source": "tax",
                "revision": "r1",
            },
        },
    )
    final = caller.transact(
        "mark-final",
        {
            "kind": "mark",
            "inputs": {"prices": {"X": 100, "Y": 50}, "day": "2025-02-03", "source_pin": "s1"},
        },
    )
    assert final["cash"] == pytest.approx(7.6)
    assert final["mark"]["value"] == pytest.approx(157.6)
    assert final["mark"]["provisional"] is False
    assert DurableCaller(state, backend).read() == final


def test_conservative_ric_conflicting_observed_amount_persists_stop(tmp_path) -> None:
    """A receipt contradicting the pinned entitlement cannot be silently retried."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    inputs = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    event = {"revision": "r1", "known_date": "2024-11-15", "inputs": inputs}
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": 5, "events": [event]}
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**inputs, "manifest_revision": "r1"}})
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    before = caller.read()
    with pytest.raises(backend.JournalBlocked):
        caller.transact(
            "close",
            {
                "kind": "observe_ric",
                "inputs": {
                    "ident": "r",
                    "actual_date": "2025-01-10",
                    "observed_date": "2025-01-15",
                    "source_pin": "s1",
                    "observed_amount": 9,
                    "receipt_id": "receipt",
                    "revision": "r1",
                },
            },
        )
    after = DurableCaller(state, backend).read()
    assert after["blocked"] is True
    assert after["cash"] == before["cash"]


@pytest.mark.parametrize(
    ("version", "second_revision", "blocked"),
    [(5, "r1", False), (6, "r1", True), (6, "r2", False), (7, "r1", True), (7, "r2", True)],
)
def test_receipt_identity_cannot_be_reused_for_another_entitlement(
    tmp_path, version, second_revision, blocked
) -> None:
    """One observed source revision cannot credit two separate distributions."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")

    def event(ident, symbol, ex_date, record):
        return {
            "revision": "r1",
            "known_date": "2024-11-15",
            "inputs": {
                "ident": ident,
                "symbol": symbol,
                "per_share": 10,
                "ex_date": ex_date,
                "pay_date": "2025-01-10",
                "source_pin": "s1",
                "issuer": "ric",
                "ric_facts": {
                    "declaration": "2024-11-15",
                    "record": record,
                    "known_date": "2024-11-15",
                    "earliest_cash_date": "2025-01-10",
                },
            },
        }

    one, two = (
        event("d1", "X", "2024-12-02", "2024-12-03"),
        event("d2", "Y", "2024-12-03", "2024-12-04"),
    )
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [
            {"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-10-01"},
            {"id": "y", "symbol": "Y", "qty": 1, "basis": 100, "date": "2024-10-01"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": version, "events": [one, two]}
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    for event_item in (one, two):
        caller.transact(
            event_item["inputs"]["ident"],
            {"kind": "entitle", "inputs": {**event_item["inputs"], "manifest_revision": "r1"}},
        )
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    receipt = {
        "actual_date": "2025-01-10",
        "observed_date": "2025-01-15",
        "source_pin": "s1",
        "observed_amount": 10,
        "receipt_id": "same",
        "revision": "r1",
    }
    caller.transact("receipt-1", {"kind": "observe_ric", "inputs": {"ident": "d1", **receipt}})
    receipt["revision"] = second_revision
    if blocked:
        with pytest.raises(backend.JournalBlocked):
            caller.transact(
                "receipt-2", {"kind": "observe_ric", "inputs": {"ident": "d2", **receipt}}
            )
    else:
        caller.transact("receipt-2", {"kind": "observe_ric", "inputs": {"ident": "d2", **receipt}})
    after = DurableCaller(state, backend).read()
    assert after["blocked"] is blocked
    assert after["cash"] == pytest.approx(10 if blocked else 20)


@pytest.mark.parametrize("version", [7, 24])
def test_continuous_qualified_ric_funds_tax_with_a_later_sale(tmp_path, version: int) -> None:
    """The precommitted qualification and $2 funding gain survive full replay."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    entitlement = {
        "ident": "r",
        "symbol": "X",
        "per_share": 5,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    if version >= 18:
        entitlement["economic_id"] = "issuer-r"
    event = {"revision": "r1", "known_date": "2024-11-15", "inputs": entitlement}
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state,
        tmp_path / "book.json",
        backend,
        {"cash": 12, "source_pin": "s1"},
        {"version": version, "events": [event]},
    )
    actions = [
        ("policy", "enable_conservative_ric", {"day": "2024-11-01", "source_pin": "s1"}),
        (
            "buy",
            "fill",
            {
                "side": "buy",
                "symbol": "X",
                "qty": 4,
                "price": 3,
                "day": "2024-11-02",
                "source_pin": "s1",
            },
        ),
        ("entitle", "entitle", {**entitlement, "manifest_revision": "r1"}),
        (
            "close",
            "close_and_fund",
            {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        ),
        (
            "sell60",
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 3,
                "day": "2025-01-01",
                "source_pin": "s1",
            },
        ),
        (
            "sell61",
            "fill",
            {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 3,
                "day": "2025-01-02",
                "source_pin": "s1",
            },
        ),
        (
            "observe",
            "observe_ric",
            {
                "ident": "r",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "source_pin": "s1",
                "observed_amount": 20,
                "receipt_id": "rcpt",
                "revision": "r1",
            },
        ),
        (
            "spend",
            "fill",
            {
                "side": "buy",
                "symbol": "Z",
                "qty": 1,
                "price": 25,
                "day": "2025-01-20",
                "source_pin": "s1",
            },
        ),
        (
            "classify",
            "classify_ric",
            {
                "ident": "r",
                "available_date": "2025-02-01",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "character": "qualified",
                "classification_source": "tax",
                "revision": "r1",
                "classification": {
                    "eligible_fraction": 0.5,
                    "available": "2025-02-01",
                    "source": "tax",
                    "revision": "r1",
                    "ordinary": True,
                    "complete_holding_history": True,
                    "no_diminished_risk": True,
                },
                "sales": [{"symbol": "X", "qty": 1, "price": 5, "cost": 0, "date": "2025-02-02"}],
            },
        ),
    ]
    for ident, kind, values in actions[:-1]:
        result = caller.transact(ident, {"kind": kind, "inputs": values})
    before = caller.read()
    _, kind, values = actions[-1]
    with pytest.raises(ValueError, match="cash"):
        caller.transact("no-funding", {"kind": kind, "inputs": {**values, "sales": []}})
    assert caller.read() == before
    invalid = {
        **values,
        "classification": {**values["classification"], "no_diminished_risk": False},
    }
    with pytest.raises(ValueError, match="qualification"):
        caller.transact("bad-history", {"kind": kind, "inputs": invalid})
    assert caller.read() == before
    result = caller.transact("classify", {"kind": kind, "inputs": values})
    assert result["cash"] == pytest.approx(1.875)
    marked = caller.transact(
        "mark",
        {
            "kind": "mark",
            "inputs": {"prices": {"X": 5, "Z": 25}, "day": "2025-02-03", "source_pin": "s1"},
        },
    )
    assert marked["mark"]["gross_value"] == pytest.approx(31.875)
    assert marked["mark"]["tax_liability"] == pytest.approx(0.48)
    assert marked["mark"]["value"] == pytest.approx(31.395)
    assert DurableCaller(state, backend).read() == marked
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-02-03", "source_pin": "s1"}}
    )
    adjusted = next(event for event in audit["audit"] if event["kind"] == "tax_adjustment")
    assert adjusted["payload"]["year"] == 2024
    assert adjusted["payload"]["amount"] == pytest.approx(4.125)
    funding_sale = [event for event in audit["audit"] if event["kind"] == "sell"][-1]
    assert funding_sale["date"] == "2025-02-02"
    assert funding_sale["payload"]["gain"] == pytest.approx(2)


@pytest.mark.parametrize("version", [7, 8])
def test_two_ric_classifications_revise_same_year(tmp_path, version: int) -> None:
    """Two distinct receipts each contribute their own incremental tax."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    facts = {
        "declaration": "2024-11-15",
        "record": "2024-12-03",
        "known_date": "2024-11-15",
        "earliest_cash_date": "2025-01-10",
    }
    inputs = [
        {
            "ident": symbol,
            "symbol": symbol,
            "per_share": 10,
            "ex_date": "2024-12-02",
            "pay_date": "2025-01-10",
            "source_pin": "s1",
            "issuer": "ric",
            "ric_facts": facts,
        }
        for symbol in ("X", "Y")
    ]
    events = [{"revision": "r1", "known_date": "2024-11-15", "inputs": item} for item in inputs]
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [
            {"id": symbol, "symbol": symbol, "qty": 1, "basis": 10, "date": "2024-10-01"}
            for symbol in ("X", "Y")
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "book.json", backend, opening, {"version": version, "events": events}
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    for item in inputs:
        caller.transact(
            "entitle" + item["ident"],
            {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}},
        )
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-01", "source_pin": "s1", "sales": []},
        },
    )
    for item in inputs:
        caller.transact(
            "observe" + item["ident"],
            {
                "kind": "observe_ric",
                "inputs": {
                    "ident": item["ident"],
                    "actual_date": "2025-01-10",
                    "observed_date": "2025-01-15",
                    "source_pin": "s1",
                    "observed_amount": 10,
                    "receipt_id": "receipt" + item["ident"],
                    "revision": "r1",
                },
            },
        )
    for index, item in enumerate(inputs):
        if version == 7 and index == 1:
            before = caller.read()
            with pytest.raises(ValueError, match="earlier amendments"):
                caller.transact(
                    "legacy-second",
                    {
                        "kind": "classify_ric",
                        "inputs": {
                            "ident": item["ident"],
                            "available_date": "2025-02-03",
                            "payment_date": "2025-02-04",
                            "source_pin": "s1",
                            "character": "unqualified",
                            "classification_source": "tax",
                            "revision": "r1",
                        },
                    },
                )
            assert DurableCaller(state, backend).read() == before
            return
        result = caller.transact(
            "classify" + item["ident"],
            {
                "kind": "classify_ric",
                "inputs": {
                    "ident": item["ident"],
                    "available_date": f"2025-02-0{1 + 2 * index}",
                    "payment_date": f"2025-02-0{2 + 2 * index}",
                    "source_pin": "s1",
                    "character": "unqualified",
                    "classification_source": "tax",
                    "revision": "r1",
                },
            },
        )
        assert result["cash"] == pytest.approx(17.6 - 2.4 * index)
    assert DurableCaller(state, backend).read() == result
    audit = caller.transact(
        "audit",
        {"kind": "audit", "inputs": {"day": "2025-02-04", "source_pin": "s1"}},
    )
    adjustments = [
        event["payload"] for event in audit["audit"] if event["kind"] == "tax_adjustment"
    ]
    assert [item["amount"] for item in adjustments] == pytest.approx([2.4, 2.4])
    assert adjustments[0]["ref_seq"] == adjustments[1]["ref_seq"]
    assert [item["year"] for item in adjustments] == [2024, 2024]


@pytest.mark.parametrize("version", [8, 24])
def test_v8_terminal_insolvency_retry_and_source_pin(tmp_path, version: int) -> None:
    """A failed terminal action and wrong pin preserve an earlier dated retry."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 0, "source_pin": "s1"}, {"version": version, "events": []}
    )
    caller.transact(
        "interest",
        {"kind": "interest", "inputs": {"amount": 100, "day": "2024-06-01", "source_pin": "s1"}},
    )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "Z",
                "qty": 1,
                "price": 100,
                "day": "2024-07-01",
                "source_pin": "s1",
            },
        },
    )
    before, original = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError):
        caller.transact(
            "wrong-pin",
            {
                "kind": "interest",
                "inputs": {"amount": 1, "day": "2024-12-01", "source_pin": "wrong"},
            },
        )
    assert caller.read() == before and journal.read_bytes() == original
    with pytest.raises(ValueError, match="cash"):
        caller.transact(
            "failed-terminal",
            {
                "kind": "terminal_liquidate",
                "inputs": {"prices": {"Z": 0}, "day": "2024-12-03", "source_pin": "s1"},
            },
        )
    assert caller.read() == before and journal.read_bytes() == original
    result = caller.transact(
        "retry",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {"Z": 100}, "day": "2024-12-02", "source_pin": "s1"},
        },
    )
    assert result["cash"] == pytest.approx(76)
    assert DurableCaller(state, backend).read() == result


@pytest.mark.parametrize("version", [8, 24])
def test_v8_mixed_term_terminal_audit_and_incomplete_opening(tmp_path, version: int) -> None:
    """Mixed-term liquidation identifies each original lot; incomplete opening fails closed."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2025-01-01",
        "lots": [
            {"id": "long", "symbol": "X", "qty": 1, "basis": 100, "date": "2023-01-01"},
            {"id": "short", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-12-01"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": False,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    with pytest.raises(ValueError, match="opening"):
        DurableCaller.create(state, journal, backend, opening, {"version": version, "events": []})
    assert not state.exists() and not journal.exists()
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        {**opening, "complete_opening": True},
        {"version": version, "events": []},
    )
    result = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {"X": 150}, "day": "2025-10-01", "source_pin": "s1"},
        },
    )
    assert result["cash"] == pytest.approx(280.5)
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-10-01", "source_pin": "s1"}}
    )
    sales = [event["payload"] for event in audit["audit"] if event["kind"] == "sell"]
    assert {(sale["lot_id"], sale["term"], sale["qty"]) for sale in sales} == {
        ("long", "LT", 1),
        ("short", "ST", 1),
    }
    assert DurableCaller(state, backend).read() == audit


@pytest.mark.parametrize("version", [9, 10, 14, 15, 16, 24])
def test_v9_costed_buy_and_terminal_fill(tmp_path, monkeypatch, version: int) -> None:
    """The precommitted $136.20 terminal value includes both execution costs."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        {"cash": 102, "source_pin": "s1"},
        {"version": version, "events": []},
    )
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError):
        caller.transact(
            "bad-buy",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "X",
                    "qty": 1,
                    "price": 100,
                    "cost": 3,
                    "day": "2024-01-02",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    bought = caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 100,
                "cost": 2,
                "day": "2024-01-02",
                "source_pin": "s1",
            },
        },
    )
    assert bought["cash"] == 0
    before_terminal, terminal_bytes = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="cost"):
        caller.transact(
            "bad-terminal",
            {
                "kind": "terminal_liquidate",
                "inputs": {
                    "prices": {"X": 150},
                    "costs": {"X": 151},
                    "day": "2024-10-02",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before_terminal and journal.read_bytes() == terminal_bytes
    if version >= 14:
        with monkeypatch.context() as context:

            def fail_mark(*args, **kwargs):
                raise ValueError("invalid mark")

            context.setattr(backend, "_after_tax_mark", fail_mark)
            with pytest.raises(ValueError, match="invalid mark"):
                caller.transact(
                    "failed-mark",
                    {
                        "kind": "terminal_liquidate",
                        "inputs": {
                            "prices": {"X": 150},
                            "costs": {"X": 3},
                            "day": "2024-10-01",
                            "source_pin": "s1",
                        },
                    },
                )
        assert caller.read() == before_terminal and journal.read_bytes() == terminal_bytes
    terminal = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 150},
                "costs": {"X": 3},
                "day": "2024-10-01",
                "source_pin": "s1",
            },
        },
    )
    assert terminal["cash"] == pytest.approx(136.2)
    if version >= 14:
        assert terminal["close_mark"] == {
            "day": "2024-10-01",
            "gross_value": pytest.approx(136.2),
            "tax_liability": pytest.approx(0),
            "value": pytest.approx(136.2),
            "provisional": False,
        }
        assert DurableCaller(state, backend).read() == terminal
        if version >= 16:
            assert terminal["scoring_mark"] == terminal["close_mark"]
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2024-10-01", "source_pin": "s1"}}
    )
    if version >= 15:
        assert audit["close_mark"] == terminal["close_mark"]
    sale = next(event["payload"] for event in audit["audit"] if event["kind"] == "sell")
    assert sale["basis"] == pytest.approx(102)
    assert sale["gain"] == pytest.approx(45)
    costs = [event["payload"] for event in audit["audit"] if event["kind"] == "execution_cost"]
    assert [item["cost"] for item in costs] == [2, 3]
    assert DurableCaller(state, backend).read() == audit


@pytest.mark.parametrize("operation", ["buy", "sell", "terminal_liquidate"])
def test_v9_unrepresentable_execution_cost_rolls_back(tmp_path, operation: str) -> None:
    """A recorded dollar cost must not disappear at a $10^16 fill magnitude."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 1e16, "source_pin": "s1"}, {"version": 10, "events": []}
    )
    if operation != "buy":
        caller.transact(
            "seed",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "X",
                    "qty": 1,
                    "price": 0,
                    "cost": 0,
                    "day": "2024-01-02",
                    "source_pin": "s1",
                },
            },
        )
    before, data = caller.read(), journal.read_bytes()
    if operation == "terminal_liquidate":
        inputs = {"prices": {"X": 1e16}, "costs": {"X": 1}, "day": "2024-02-01", "source_pin": "s1"}
    else:
        inputs = {
            "side": operation,
            "symbol": "X",
            "qty": 1,
            "price": 1e16,
            "cost": 1,
            "day": "2024-02-01",
            "source_pin": "s1",
        }
    with pytest.raises(ValueError, match="cost"):
        caller.transact(
            "unrepresentable",
            {
                "kind": "terminal_liquidate" if operation == "terminal_liquidate" else "fill",
                "inputs": inputs,
            },
        )
    assert caller.read() == before and journal.read_bytes() == data


def test_v10_costed_sale_rejects_cash_roundoff_that_erases_cost(tmp_path) -> None:
    """The balance update must not round away a correctly priced dollar cost."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 1e16, "source_pin": "s1"}, {"version": 10, "events": []}
    )
    caller.transact(
        "seed",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 0,
                "cost": 0,
                "day": "2024-01-02",
                "source_pin": "s1",
            },
        },
    )
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="cost"):
        caller.transact(
            "sell",
            {
                "kind": "fill",
                "inputs": {
                    "side": "sell",
                    "symbol": "X",
                    "qty": 1,
                    "price": 100,
                    "cost": 1,
                    "day": "2024-02-01",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data


@pytest.mark.parametrize("path", ["annual", "ric"])
def test_v11_funding_rejects_unrepresentable_cost(tmp_path, path: str) -> None:
    """Annual and RIC funding both preserve the stated cost or roll back."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    item = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    events = (
        [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}] if path == "ric" else []
    )
    caller = DurableCaller.create(
        state, journal, backend, {"cash": 0, "source_pin": "s1"}, {"version": 11, "events": events}
    )
    if path == "ric":
        caller.transact(
            "policy",
            {
                "kind": "enable_conservative_ric",
                "inputs": {"day": "2024-11-01", "source_pin": "s1"},
            },
        )
    caller.transact(
        "buy",
        {
            "kind": "fill",
            "inputs": {
                "side": "buy",
                "symbol": "X",
                "qty": 1,
                "price": 0,
                "cost": 0,
                "day": "2024-11-02",
                "source_pin": "s1",
            },
        },
    )
    if path == "ric":
        caller.transact(
            "entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}}
        )
        caller.transact(
            "close",
            {
                "kind": "close_and_fund",
                "inputs": {
                    "year": 2024,
                    "payment_date": "2025-01-01",
                    "source_pin": "s1",
                    "sales": [],
                },
            },
        )
        caller.transact(
            "observe",
            {
                "kind": "observe_ric",
                "inputs": {
                    "ident": "r",
                    "actual_date": "2025-01-10",
                    "observed_date": "2025-01-15",
                    "source_pin": "s1",
                    "observed_amount": 10,
                    "receipt_id": "rcpt",
                    "revision": "r1",
                },
            },
        )
    else:
        caller.transact(
            "interest",
            {
                "kind": "interest",
                "inputs": {"amount": 100, "day": "2024-11-03", "source_pin": "s1"},
            },
        )
    sale = {"symbol": "X", "qty": 1, "price": 1e16, "cost": 1, "date": "2025-02-01"}
    if path == "annual":
        command = {
            "kind": "close_and_fund",
            "inputs": {
                "year": 2024,
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "sales": [sale],
            },
        }
    else:
        command = {
            "kind": "classify_ric",
            "inputs": {
                "ident": "r",
                "available_date": "2025-02-01",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "character": "unqualified",
                "classification_source": "tax",
                "revision": "r1",
                "sales": [sale],
            },
        }
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="cost"):
        caller.transact("fund", command)
    assert caller.read() == before and journal.read_bytes() == data


@pytest.mark.parametrize("version", [12, 13, 16, 19, 24])
def test_v12_terminal_sale_settles_later_receivable(tmp_path, monkeypatch, version: int) -> None:
    """Terminal sale seals trading while a same-year dividend is settled."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-02-01",
        "pay_date": "2024-02-10",
        "source_pin": "s1",
    }
    if version >= 18:
        item["economic_id"] = "earlier"
    manifest = {
        "version": version,
        "events": [{"revision": "r1", "known_date": "2024-01-15", "inputs": item}],
    }
    if version >= 19:
        later = {**item, "ident": "later", "economic_id": "later", "ex_date": "2024-02-07"}
        manifest["events"].append({"revision": "r1", "known_date": "2024-01-15", "inputs": later})
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-01-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 90, "date": "2023-12-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(state, journal, backend, opening, manifest)
    if version >= 19:
        before, original = caller.read(), journal.read_bytes()
        with pytest.raises(ValueError, match="Expected entitlement"):
            caller.transact(
                "same-day-before-entitlement",
                {
                    "kind": "begin_terminal",
                    "inputs": {
                        "prices": {"X": 100},
                        "costs": {"X": 0},
                        "day": "2024-02-01",
                        "source_pin": "s1",
                    },
                },
            )
        assert caller.read() == before and journal.read_bytes() == original
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    if version >= 13:
        before, data = caller.read(), journal.read_bytes()
        with monkeypatch.context() as context:

            def fail_mark(*args, **kwargs):
                raise ValueError("invalid mark")

            context.setattr(backend, "_after_tax_mark", fail_mark)
            with pytest.raises(ValueError, match="invalid mark"):
                caller.transact(
                    "failed-mark",
                    {
                        "kind": "begin_terminal",
                        "inputs": {
                            "prices": {"X": 100},
                            "costs": {"X": 0},
                            "day": "2024-02-05",
                            "source_pin": "s1",
                        },
                    },
                )
        assert caller.read() == before and journal.read_bytes() == data
    sold = caller.transact(
        "terminal-sale",
        {
            "kind": "begin_terminal",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-02-05",
                "source_pin": "s1",
            },
        },
    )
    assert sold["cash"] == pytest.approx(100)
    assert sold["terminal_pending"] is True
    if version >= 13:
        assert sold["close_mark"] == {
            "day": "2024-02-05",
            "gross_value": 110,
            "tax_liability": 2.4,
            "value": 107.6,
            "provisional": True,
        }
        if version >= 16:
            assert sold["scoring_mark"] == sold["close_mark"]
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError):
        caller.transact(
            "trade",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "X",
                    "qty": 1,
                    "price": 1,
                    "cost": 0,
                    "day": "2024-02-06",
                    "source_pin": "s1",
                },
            },
        )
    with pytest.raises(ValueError):
        caller.transact(
            "early-final",
            {
                "kind": "terminal_liquidate",
                "inputs": {"prices": {}, "costs": {}, "day": "2024-02-06", "source_pin": "s1"},
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    received = caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-02-10", "source_pin": "s1"}},
    )
    classified = caller.transact(
        "classify",
        {
            "kind": "classify",
            "inputs": {
                "ident": "d",
                "character": "unqualified",
                "day": "2024-02-11",
                "source_pin": "s1",
            },
        },
    )
    final = caller.transact(
        "final",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {}, "costs": {}, "day": "2024-02-12", "source_pin": "s1"},
        },
    )
    assert final["cash"] == pytest.approx(105.2)
    assert final["terminal_pending"] is False
    if version >= 16:
        assert received["scoring_mark"] == sold["scoring_mark"]
        assert classified["scoring_mark"] == sold["scoring_mark"]
        assert final["scoring_mark"] == sold["scoring_mark"]
        assert final["close_mark"]["day"] == "2024-02-12"
    assert DurableCaller(state, backend).read() == final


@pytest.mark.parametrize("version", [17, 24])
def test_v17_cross_year_ric_terminal_settlement(tmp_path, version: int) -> None:
    """A terminal RIC receipt revises the prior year while scoring stays fixed."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-02",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-03",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 90, "date": "2024-10-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    if version >= 18:
        item["economic_id"] = "issuer-r"
    manifest = {
        "version": version,
        "events": [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}],
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(state, journal, backend, opening, manifest)
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    sold = caller.transact(
        "sell",
        {
            "kind": "begin_terminal",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-12-15",
                "source_pin": "s1",
            },
        },
    )
    assert sold["scoring_mark"]["value"] == pytest.approx(107.6)
    assert sold["scoring_mark"]["provisional"] is True
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="sealed"):
        caller.transact(
            "blocked-buy",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "X",
                    "qty": 1,
                    "price": 1,
                    "cost": 0,
                    "day": "2024-12-16",
                    "source_pin": "s1",
                },
            },
        )
    with pytest.raises(ValueError, match="Outstanding"):
        caller.transact(
            "early-final",
            {
                "kind": "terminal_liquidate",
                "inputs": {"prices": {}, "costs": {}, "day": "2024-12-16", "source_pin": "s1"},
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    close = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    assert close["cash"] == pytest.approx(97.6)
    before_legacy, bytes_before_legacy = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="conservative RIC receipt path"):
        caller.transact(
            "legacy-settlement",
            {
                "kind": "settle_ric",
                "inputs": {
                    "ident": "r",
                    "actual_date": "2025-01-10",
                    "observed_date": "2025-01-15",
                    "payment_date": "2025-01-16",
                    "source_pin": "s1",
                    "observed_amount": 10,
                    "as_of": "2025-01-16",
                },
            },
        )
    assert caller.read() == before_legacy and journal.read_bytes() == bytes_before_legacy
    observed = caller.transact(
        "observe",
        {
            "kind": "observe_ric",
            "inputs": {
                "ident": "r",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "source_pin": "s1",
                "observed_amount": 10,
                "receipt_id": "rcpt",
                "revision": "r1",
            },
        },
    )
    assert observed["cash"] == pytest.approx(107.6)
    classified = caller.transact(
        "classify",
        {
            "kind": "classify_ric",
            "inputs": {
                "ident": "r",
                "available_date": "2025-02-01",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "character": "unqualified",
                "classification_source": "tax",
                "revision": "r1",
            },
        },
    )
    assert classified["cash"] == pytest.approx(105.2)
    final = caller.transact(
        "final",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {}, "costs": {}, "day": "2025-02-03", "source_pin": "s1"},
        },
    )
    assert final["cash"] == pytest.approx(105.2)
    assert all(
        value["scoring_mark"] == sold["scoring_mark"]
        for value in (close, observed, classified, final)
    )
    assert DurableCaller(state, backend).read() == final


@pytest.mark.parametrize("version", [18, 24])
def test_v18_distinct_same_day_distributions(tmp_path, version: int) -> None:
    """Two source-qualified economic events can share an ex-date without duplication."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    base = {"symbol": "X", "ex_date": "2024-02-01", "pay_date": "2024-02-10", "source_pin": "s1"}
    first = {**base, "ident": "d1", "economic_id": "issuer-1", "per_share": 1}
    second = {**base, "ident": "d2", "economic_id": "issuer-2", "per_share": 2}
    events = [
        {"revision": "r1", "known_date": "2024-01-15", "inputs": item} for item in (first, second)
    ]
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-01-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 90, "date": "2023-12-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    duplicate = [
        events[0],
        {**events[1], "revision": "r2", "inputs": {**second, "economic_id": "issuer-1"}},
    ]
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    with pytest.raises(ValueError, match="economic"):
        DurableCaller.create(
            state, journal, backend, opening, {"version": version, "events": duplicate}
        )
    assert not state.exists() and not journal.exists()
    missing = [
        {
            **events[0],
            "inputs": {key: value for key, value in first.items() if key != "economic_id"},
        }
    ]
    with pytest.raises(ValueError, match="economic"):
        DurableCaller.create(
            state, journal, backend, opening, {"version": version, "events": missing}
        )
    assert not state.exists() and not journal.exists()
    caller = DurableCaller.create(
        state, journal, backend, opening, {"version": version, "events": events}
    )
    for item in (first, second):
        caller.transact(
            "entitle-" + item["ident"],
            {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}},
        )
    for item in (first, second):
        caller.transact(
            "receive-" + item["ident"],
            {
                "kind": "receive",
                "inputs": {"ident": item["ident"], "day": "2024-02-10", "source_pin": "s1"},
            },
        )
        result = caller.transact(
            "classify-" + item["ident"],
            {
                "kind": "classify",
                "inputs": {
                    "ident": item["ident"],
                    "character": "unqualified",
                    "day": "2024-02-10",
                    "source_pin": "s1",
                },
            },
        )
    assert result["cash"] == pytest.approx(3)
    final = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-03-01",
                "source_pin": "s1",
            },
        },
    )
    assert final["cash"] == pytest.approx(99.88)
    assert DurableCaller(state, backend).read() == final
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2024-03-01", "source_pin": "s1"}}
    )
    identities = [
        event["payload"]["economic_id"]
        for event in audit["audit"]
        if event["kind"] == "distribution_entitlement"
    ]
    assert identities == ["issuer-1", "issuer-2"]


def test_v19_post_terminal_event_does_not_block_later_audit(tmp_path) -> None:
    """A fully liquidated account has zero entitlement at a later ex-date."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "later",
        "economic_id": "issuer-later",
        "symbol": "X",
        "per_share": 1,
        "ex_date": "2024-02-07",
        "pay_date": "2024-02-10",
        "source_pin": "s1",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-01-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 90, "date": "2023-12-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state,
        tmp_path / "book.json",
        backend,
        opening,
        {"version": 19, "events": [{"revision": "r1", "known_date": "2024-01-15", "inputs": item}]},
    )
    terminal = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-02-05",
                "source_pin": "s1",
            },
        },
    )
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2024-02-10", "source_pin": "s1"}}
    )
    assert audit["scoring_mark"] == terminal["scoring_mark"]
    assert DurableCaller(state, backend).read() == audit


@pytest.mark.parametrize("version", [20, 22, 24])
def test_v20_in_year_qualified_dividend(tmp_path, version: int) -> None:
    """Later issuer evidence and lot holding period determine qualified income."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "economic_id": "issuer-d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-06-01",
        "pay_date": "2024-06-15",
        "source_pin": "s1",
        "issuer": "ric_in_year",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-05-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {
            "version": version,
            "events": [{"revision": "r1", "known_date": "2024-05-15", "inputs": item}],
        },
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-06-15", "source_pin": "s1"}},
    )
    facts = {
        "eligible_fraction": 0.5,
        "available": "2024-08-01",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError):
        caller.transact(
            "early",
            {
                "kind": "classify",
                "inputs": {
                    "ident": "d",
                    "character": "qualified",
                    "classification": facts,
                    "day": "2024-07-30",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    unsupported = {**facts, "no_diminished_risk": False}
    with pytest.raises(ValueError, match="qualification"):
        caller.transact(
            "unknown-history",
            {
                "kind": "classify",
                "inputs": {
                    "ident": "d",
                    "character": "qualified",
                    "classification": unsupported,
                    "day": "2024-08-01",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    caller.transact(
        "classify",
        {
            "kind": "classify",
            "inputs": {
                "ident": "d",
                "character": "qualified",
                "classification": facts,
                "day": "2024-08-01",
                "source_pin": "s1",
            },
        },
    )
    marked = caller.transact(
        "mark",
        {"kind": "mark", "inputs": {"prices": {"X": 100}, "day": "2024-08-01", "source_pin": "s1"}},
    )
    assert marked["mark"]["gross_value"] == pytest.approx(110)
    assert marked["mark"]["tax_liability"] == pytest.approx(1.95)
    assert marked["mark"]["value"] == pytest.approx(108.05)
    final = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-10-01",
                "source_pin": "s1",
            },
        },
    )
    assert final["cash"] == pytest.approx(108.05)
    assert DurableCaller(state, backend).read() == final
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2024-10-01", "source_pin": "s1"}}
    )
    record = next(
        event["payload"]
        for event in audit["audit"]
        if event["kind"] == "distribution_classification"
    )
    assert record["qualified_amount"] == pytest.approx(5)
    assert record["classification"] == facts
    assert DurableCaller(state, backend).read() == audit


@pytest.mark.parametrize("version", [21, 24])
def test_v21_late_in_year_ric_classification_revises_prior_tax(tmp_path, version: int) -> None:
    """A provisional December close is revised after the holding window resolves."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "economic_id": "issuer-d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-15",
        "pay_date": "2024-12-20",
        "source_pin": "s1",
        "issuer": "ric_in_year",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {
            "version": version,
            "events": [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}],
        },
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-12-20", "source_pin": "s1"}},
    )
    close = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    assert close["cash"] == pytest.approx(10)
    facts = {
        "eligible_fraction": 0.5,
        "available": "2025-02-14",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    command = {
        "kind": "classify_in_year_ric",
        "inputs": {
            "ident": "d",
            "classification": facts,
            "payment_date": "2025-02-15",
            "source_pin": "s1",
            "sales": [],
        },
    }
    before_bypass, bytes_before_bypass = caller.read(), journal.read_bytes()
    for character in ("unqualified", "qualified"):
        inputs = {"ident": "d", "character": character, "day": "2025-02-14", "source_pin": "s1"}
        if character == "qualified":
            inputs["classification"] = facts
        with pytest.raises(ValueError, match="revision"):
            caller.transact("bypass-" + character, {"kind": "classify", "inputs": inputs})
    assert caller.read() == before_bypass and journal.read_bytes() == bytes_before_bypass
    revised = caller.transact("classify", command)
    assert revised["cash"] == pytest.approx(8.05)
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError):
        caller.transact("duplicate", command)
    assert caller.read() == before and journal.read_bytes() == data
    final = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2025-02-16",
                "source_pin": "s1",
            },
        },
    )
    assert final["cash"] == pytest.approx(108.05)
    assert DurableCaller(state, backend).read() == final
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2025-02-16", "source_pin": "s1"}}
    )
    assert any(event["kind"] == "in_year_dividend_provisional" for event in audit["audit"])
    adjustment = next(
        event["payload"] for event in audit["audit"] if event["kind"] == "tax_adjustment"
    )
    assert adjustment["year"] == 2024 and adjustment["amount"] == pytest.approx(1.95)


@pytest.mark.parametrize("version", [22, 24])
def test_v22_post_entitlement_wash_blocks_qualification(tmp_path, version: int) -> None:
    """A stale entitlement snapshot cannot classify a wash-adjusted lot."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "economic_id": "issuer-d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-06-01",
        "pay_date": "2024-06-15",
        "source_pin": "s1",
        "issuer": "ric_in_year",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-05-31",
        "lots": [
            {"id": "old", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"},
            {"id": "replacement", "symbol": "X", "qty": 1, "basis": 50, "date": "2024-05-30"},
        ],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {
            "version": version,
            "events": [{"revision": "r1", "known_date": "2024-05-31", "inputs": item}],
        },
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    caller.transact(
        "loss",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 80,
                "cost": 0,
                "day": "2024-06-02",
                "source_pin": "s1",
            },
        },
    )
    caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-06-15", "source_pin": "s1"}},
    )
    caller.transact(
        "replacement-sale",
        {
            "kind": "fill",
            "inputs": {
                "side": "sell",
                "symbol": "X",
                "qty": 1,
                "price": 80,
                "cost": 0,
                "day": "2024-06-20",
                "source_pin": "s1",
            },
        },
    )
    facts = {
        "eligible_fraction": 1,
        "available": "2024-08-01",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="wash"):
        caller.transact(
            "classify",
            {
                "kind": "classify",
                "inputs": {
                    "ident": "d",
                    "character": "qualified",
                    "classification": facts,
                    "day": "2024-08-01",
                    "source_pin": "s1",
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data


def test_v21_late_classification_cannot_precede_saved_mark(tmp_path) -> None:
    """A payment after a mark cannot hide a classification revision before it."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "economic_id": "issuer-d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-15",
        "pay_date": "2024-12-20",
        "source_pin": "s1",
        "issuer": "ric_in_year",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {"version": 21, "events": [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}]},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-12-20", "source_pin": "s1"}},
    )
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    caller.transact(
        "mark",
        {"kind": "mark", "inputs": {"prices": {"X": 100}, "day": "2025-02-20", "source_pin": "s1"}},
    )
    facts = {
        "eligible_fraction": 0.5,
        "available": "2025-02-14",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="mark"):
        caller.transact(
            "backdated",
            {
                "kind": "classify_in_year_ric",
                "inputs": {
                    "ident": "d",
                    "classification": facts,
                    "payment_date": "2025-02-21",
                    "source_pin": "s1",
                    "sales": [],
                },
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    facts = {**facts, "available": "2025-02-21", "revision": "r2"}
    result = caller.transact(
        "retry",
        {
            "kind": "classify_in_year_ric",
            "inputs": {
                "ident": "d",
                "classification": facts,
                "payment_date": "2025-02-22",
                "source_pin": "s1",
                "sales": [],
            },
        },
    )
    assert result["cash"] == pytest.approx(8.05)


@pytest.mark.parametrize("version", [23, 24])
def test_v23_terminal_late_in_year_ric_classification(tmp_path, version: int) -> None:
    """A sealed account can revise late-year qualified income after settlement."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "d",
        "economic_id": "issuer-d",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-15",
        "pay_date": "2024-12-20",
        "source_pin": "s1",
        "issuer": "ric_in_year",
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {
            "version": version,
            "events": [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}],
        },
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    sold = caller.transact(
        "sell",
        {
            "kind": "begin_terminal",
            "inputs": {
                "prices": {"X": 100},
                "costs": {"X": 0},
                "day": "2024-12-15",
                "source_pin": "s1",
            },
        },
    )
    assert sold["scoring_mark"]["value"] == pytest.approx(110)
    assert sold["scoring_mark"]["provisional"] is True
    before, data = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="sealed"):
        caller.transact(
            "trade",
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": "X",
                    "qty": 1,
                    "price": 1,
                    "cost": 0,
                    "day": "2024-12-16",
                    "source_pin": "s1",
                },
            },
        )
    with pytest.raises(ValueError, match="Outstanding"):
        caller.transact(
            "premature-final",
            {
                "kind": "terminal_liquidate",
                "inputs": {"prices": {}, "costs": {}, "day": "2024-12-16", "source_pin": "s1"},
            },
        )
    assert caller.read() == before and journal.read_bytes() == data
    caller.transact(
        "receive",
        {"kind": "receive", "inputs": {"ident": "d", "day": "2024-12-20", "source_pin": "s1"}},
    )
    close = caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    assert close["cash"] == pytest.approx(110)
    facts = {
        "eligible_fraction": 0.5,
        "available": "2025-02-14",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    before_classification, bytes_before_classification = caller.read(), journal.read_bytes()
    with pytest.raises(ValueError, match="qualification"):
        caller.transact(
            "incomplete",
            {
                "kind": "classify_in_year_ric",
                "inputs": {
                    "ident": "d",
                    "classification": {**facts, "no_diminished_risk": False},
                    "payment_date": "2025-02-15",
                    "source_pin": "s1",
                    "sales": [],
                },
            },
        )
    assert (
        caller.read() == before_classification
        and journal.read_bytes() == bytes_before_classification
    )
    classified = caller.transact(
        "classify",
        {
            "kind": "classify_in_year_ric",
            "inputs": {
                "ident": "d",
                "classification": facts,
                "payment_date": "2025-02-15",
                "source_pin": "s1",
                "sales": [],
            },
        },
    )
    assert classified["cash"] == pytest.approx(108.05)
    final = caller.transact(
        "final",
        {
            "kind": "terminal_liquidate",
            "inputs": {"prices": {}, "costs": {}, "day": "2025-02-16", "source_pin": "s1"},
        },
    )
    assert final["cash"] == pytest.approx(108.05)
    assert final["scoring_mark"] == sold["scoring_mark"]
    assert DurableCaller(state, backend).read() == final


def test_v24_composes_ric_classifications_across_prior_years(tmp_path) -> None:
    """Earlier funded years and successive RIC classifications reconcile together."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    ordinary = [
        {
            "ident": symbol,
            "economic_id": "issuer-" + symbol,
            "symbol": symbol,
            "per_share": 10,
            "ex_date": "2024-12-15",
            "pay_date": "2024-12-20",
            "source_pin": "s1",
            "issuer": "ric_in_year",
        }
        for symbol in ("X", "Y")
    ]
    ric = {
        "ident": "Z",
        "economic_id": "issuer-Z",
        "symbol": "Z",
        "per_share": 10,
        "ex_date": "2024-12-16",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-17",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    items = [*ordinary, ric]
    manifest = {
        "version": 24,
        "events": [
            {"revision": "r1", "known_date": "2024-11-15", "inputs": item} for item in items
        ],
    }
    state = tmp_path / "caller.json"
    caller = DurableCaller.create(
        state, tmp_path / "journal.json", backend, {"cash": 300, "source_pin": "s1"}, manifest
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2023-11-01", "source_pin": "s1"}},
    )
    for symbol in ("X", "Y", "Z"):
        caller.transact(
            "buy-" + symbol,
            {
                "kind": "fill",
                "inputs": {
                    "side": "buy",
                    "symbol": symbol,
                    "qty": 1,
                    "price": 100,
                    "cost": 0,
                    "day": "2023-11-02",
                    "source_pin": "s1",
                },
            },
        )
    caller.transact(
        "close-2023",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2023, "payment_date": "2024-01-02", "source_pin": "s1", "sales": []},
        },
    )
    for item in items:
        caller.transact(
            "entitle-" + item["ident"],
            {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}},
        )
    for item in ordinary:
        caller.transact(
            "receive-" + item["ident"],
            {
                "kind": "receive",
                "inputs": {"ident": item["ident"], "day": "2024-12-20", "source_pin": "s1"},
            },
        )
    caller.transact(
        "close-2024",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    caller.transact(
        "observe",
        {
            "kind": "observe_ric",
            "inputs": {
                "ident": "Z",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "source_pin": "s1",
                "observed_amount": 10,
                "receipt_id": "receipt-Z",
                "revision": "r1",
            },
        },
    )
    caller.transact(
        "classify-Z",
        {
            "kind": "classify_ric",
            "inputs": {
                "ident": "Z",
                "available_date": "2025-02-01",
                "payment_date": "2025-02-02",
                "source_pin": "s1",
                "character": "unqualified",
                "classification_source": "issuer-tax",
                "revision": "r1",
            },
        },
    )
    for index, item in enumerate(ordinary):
        available = f"2025-02-{14 + 2 * index}"
        payment = f"2025-02-{15 + 2 * index}"
        facts = {
            "eligible_fraction": 0.5,
            "available": available,
            "source": "issuer-tax",
            "revision": "r1",
            "ordinary": True,
            "complete_holding_history": True,
            "no_diminished_risk": True,
        }
        result = caller.transact(
            "classify-" + item["ident"],
            {
                "kind": "classify_in_year_ric",
                "inputs": {
                    "ident": item["ident"],
                    "classification": facts,
                    "payment_date": payment,
                    "source_pin": "s1",
                    "sales": [],
                },
            },
        )
    assert result["cash"] == pytest.approx(23.7)
    final = caller.transact(
        "terminal",
        {
            "kind": "terminal_liquidate",
            "inputs": {
                "prices": {"X": 100, "Y": 100, "Z": 100},
                "costs": {"X": 0, "Y": 0, "Z": 0},
                "day": "2025-03-01",
                "source_pin": "s1",
            },
        },
    )
    assert final["cash"] == pytest.approx(323.7)
    assert DurableCaller(state, backend).read() == final


def test_v24_ric_mark_uses_effective_revision_date(tmp_path) -> None:
    """Qualified holding-window completion can occur after an earlier mark."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    item = {
        "ident": "r",
        "economic_id": "issuer-r",
        "symbol": "X",
        "per_share": 10,
        "ex_date": "2024-12-15",
        "pay_date": "2025-01-10",
        "source_pin": "s1",
        "issuer": "ric",
        "ric_facts": {
            "declaration": "2024-11-15",
            "record": "2024-12-17",
            "known_date": "2024-11-15",
            "earliest_cash_date": "2025-01-10",
        },
    }
    opening = {
        "kind": "lots",
        "cash": 0,
        "source_pin": "s1",
        "start": "2024-11-01",
        "lots": [{"id": "x", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-01-01"}],
        "no_prior_tax_or_pending_wash": True,
        "complete_opening": True,
        "no_prior_wash_adjustments": True,
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    caller = DurableCaller.create(
        state,
        journal,
        backend,
        opening,
        {"version": 24, "events": [{"revision": "r1", "known_date": "2024-11-15", "inputs": item}]},
    )
    caller.transact(
        "policy",
        {"kind": "enable_conservative_ric", "inputs": {"day": "2024-11-01", "source_pin": "s1"}},
    )
    caller.transact("entitle", {"kind": "entitle", "inputs": {**item, "manifest_revision": "r1"}})
    caller.transact(
        "close",
        {
            "kind": "close_and_fund",
            "inputs": {"year": 2024, "payment_date": "2025-01-02", "source_pin": "s1", "sales": []},
        },
    )
    caller.transact(
        "observe",
        {
            "kind": "observe_ric",
            "inputs": {
                "ident": "r",
                "actual_date": "2025-01-10",
                "observed_date": "2025-01-15",
                "source_pin": "s1",
                "observed_amount": 10,
                "receipt_id": "receipt",
                "revision": "r1",
            },
        },
    )
    caller.transact(
        "mark",
        {"kind": "mark", "inputs": {"prices": {"X": 100}, "day": "2025-02-12", "source_pin": "s1"}},
    )
    before, data = caller.read(), journal.read_bytes()
    common = {
        "ident": "r",
        "available_date": "2025-01-16",
        "payment_date": "2025-02-13",
        "source_pin": "s1",
        "classification_source": "issuer-tax",
        "revision": "r1",
    }
    with pytest.raises(ValueError, match="mark"):
        caller.transact(
            "backdated", {"kind": "classify_ric", "inputs": {**common, "character": "unqualified"}}
        )
    assert caller.read() == before and journal.read_bytes() == data
    facts = {
        "eligible_fraction": 1,
        "available": "2025-01-16",
        "source": "issuer-tax",
        "revision": "r1",
        "ordinary": True,
        "complete_holding_history": True,
        "no_diminished_risk": True,
    }
    result = caller.transact(
        "qualified",
        {
            "kind": "classify_ric",
            "inputs": {**common, "character": "qualified", "classification": facts},
        },
    )
    assert result["cash"] == pytest.approx(8.5)
    assert DurableCaller(state, backend).read() == result


def test_v24_pre_window_replacement_and_incomplete_history(tmp_path) -> None:
    """The selected journal version preserves replayed purchase identity and wash basis."""
    backend = importlib.import_module("ggTrader.lab.research_accounting_journal")
    opening = {
        "kind": "history",
        "cash": 80,
        "source_pin": "s1",
        "history_start": "2024-10-01",
        "window_start": "2024-11-01",
        "lots": [{"id": "old", "symbol": "X", "qty": 1, "basis": 100, "date": "2024-08-01"}],
        "fills": [{"side": "buy", "symbol": "X", "qty": 1, "price": 80, "date": "2024-10-20"}],
        "attestations": {
            "complete_history": True,
            "no_unrepresented_cash_movements": True,
            "no_earlier_same_year_taxable_activity": True,
            "no_prior_tax_or_pending_wash": True,
            "no_prior_wash_adjustments": True,
        },
    }
    state, journal = tmp_path / "caller.json", tmp_path / "journal.json"
    bad = {**opening, "attestations": {**opening["attestations"], "complete_history": False}}
    with pytest.raises(ValueError, match="history"):
        DurableCaller.create(state, journal, backend, bad, {"version": 24, "events": []})
    assert not state.exists() and not journal.exists()
    caller = DurableCaller.create(state, journal, backend, opening, {"version": 24, "events": []})
    for ident, price, day in (("loss", 70, "2024-11-05"), ("replacement-sale", 120, "2024-12-02")):
        caller.transact(
            ident,
            {
                "kind": "fill",
                "inputs": {
                    "side": "sell",
                    "symbol": "X",
                    "qty": 1,
                    "price": price,
                    "cost": 0,
                    "day": day,
                    "source_pin": "s1",
                },
            },
        )
    caller.transact(
        "close",
        {"kind": "close_year", "inputs": {"year": 2024, "day": "2024-12-31", "source_pin": "s1"}},
    )
    audit = caller.transact(
        "audit", {"kind": "audit", "inputs": {"day": "2024-12-31", "source_pin": "s1"}}
    )
    sales = [event["payload"] for event in audit["audit"] if event["kind"] == "sell"]
    assert sales[-1]["basis"] == pytest.approx(110)
    assert audit["cash"] == pytest.approx(187.6)
    assert DurableCaller(state, backend).read() == audit
