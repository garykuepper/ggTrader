"""Check persistent caller intent with the actual synthetic journal."""

import importlib.util
import json

import comparison_journal
import pytest
from tests.tax_lot_test_support import command, manifest, opening

pytestmark = pytest.mark.study


def durable_caller():
    """Load the caller once its public module exists."""
    name = "ggTrader.lab.research_accounting_caller"
    assert importlib.util.find_spec(name) is not None, "Durable caller is missing"
    return importlib.import_module(name).DurableCaller


def test_restart_after_uncertain_write_recovers_once(tmp_path, monkeypatch):
    """Retained request and predecessor recover a committed journal successor."""
    journal_path = tmp_path / "journal.json"
    caller_path = tmp_path / "caller.json"
    caller_type = durable_caller()
    caller = caller_type.create(
        caller_path, journal_path, comparison_journal, opening(), {"version": 1, "events": []}
    )
    real_write = comparison_journal._write

    def committed_then_error(path, data):
        real_write(path, data)
        raise OSError("uncertain")

    monkeypatch.setattr(comparison_journal, "_write", committed_then_error)
    action = command("interest", amount=20, date="2024-11-02")
    with pytest.raises(OSError, match="uncertain"):
        caller.transact("credit", action)
    pending = json.loads(caller_path.read_text())["pending"]
    assert pending["id"] == "credit"
    monkeypatch.setattr(comparison_journal, "_write", real_write)
    recovered = caller_type(caller_path, comparison_journal)
    assert recovered.transact("credit", action)["cash"] == 120
    assert recovered.transact("credit", action)["cash"] == 120
    assert len(json.loads(journal_path.read_text())["transactions"]) == 1


def test_rejected_command_does_not_strand_caller(tmp_path):
    """A deterministic rejection clears intent only with the old pin intact."""
    caller = durable_caller().create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        comparison_journal,
        opening(),
        {"version": 1, "events": []},
    )
    with pytest.raises(ValueError):
        caller.transact("bad", command("interest", amount=-1, date="2024-11-02"))
    assert caller.read()["cash"] == 100
    assert caller.transact("ok", command("interest", amount=1, date="2024-11-02"))["cash"] == 101


def test_restart_after_uncertain_create_recovers_pinned_opening(tmp_path, monkeypatch):
    """An independently pinned opening survives a lost creation response."""
    caller_path, journal_path = tmp_path / "caller.json", tmp_path / "book.json"
    actual_create = comparison_journal.create

    def created_then_error(*args, **kwargs):
        actual_create(*args, **kwargs)
        raise OSError("uncertain creation")

    monkeypatch.setattr(comparison_journal, "create", created_then_error)
    with pytest.raises(OSError, match="uncertain creation"):
        durable_caller().create(
            caller_path, journal_path, comparison_journal, opening(), {"version": 1, "events": []}
        )
    monkeypatch.setattr(comparison_journal, "create", actual_create)
    recovered = durable_caller()(caller_path, comparison_journal)
    assert recovered.recover_create()["cash"] == 100
    assert recovered.read()["cash"] == 100


def test_completed_retry_uses_canonical_request_identity(tmp_path):
    """Equal Python numbers with different encoded commands do not alias retries."""
    caller = durable_caller().create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        comparison_journal,
        opening(),
        {"version": 1, "events": []},
    )
    caller.transact("credit", command("interest", amount=1, date="2024-11-02"))
    with pytest.raises(ValueError, match="Conflicting transaction ID"):
        caller.transact("credit", command("interest", amount=1.0, date="2024-11-02"))
    assert caller.read()["cash"] == 101


def test_retry_does_not_hide_corrupted_journal(tmp_path):
    """A cached reply cannot replace validation against the retained head."""
    path = tmp_path / "book.json"
    caller = durable_caller().create(
        tmp_path / "caller.json", path, comparison_journal, opening(), {"version": 1, "events": []}
    )
    action = command("interest", amount=1, date="2024-11-02")
    caller.transact("credit", action)
    journal = json.loads(path.read_text())
    journal["transactions"] = []
    path.write_text(json.dumps(journal))
    with pytest.raises(ValueError, match="head mismatch"):
        caller.transact("credit", action)


def test_journal_commit_before_caller_commit_is_recoverable(tmp_path, monkeypatch):
    """A failed caller-state publish retains an exact retry of the journal write."""
    module = importlib.import_module("ggTrader.lab.research_accounting_caller")
    caller_path, journal_path = tmp_path / "caller.json", tmp_path / "book.json"
    caller = module.DurableCaller.create(
        caller_path, journal_path, comparison_journal, opening(), {"version": 1, "events": []}
    )
    actual_write = module._write

    def fail_final(path, state):
        if state["last"] is not None:
            raise OSError("caller persist failed")
        actual_write(path, state)

    monkeypatch.setattr(module, "_write", fail_final)
    action = command("interest", amount=20, date="2024-11-02")
    with pytest.raises(OSError, match="caller persist failed"):
        caller.transact("credit", action)
    monkeypatch.setattr(module, "_write", actual_write)
    recovered = module.DurableCaller(caller_path, comparison_journal)
    assert recovered.transact("credit", action)["cash"] == 120
    assert len(json.loads(journal_path.read_text())["transactions"]) == 1


def test_blocked_result_retains_head_and_survives_restart(tmp_path):
    """A committed block advances the independently retained caller head."""
    caller_path, journal_path = tmp_path / "caller.json", tmp_path / "book.json"
    caller = durable_caller().create(
        caller_path, journal_path, comparison_journal, opening(), manifest()
    )
    action = command("register_event", id="synthetic-X-1", revision="wrong", date="2024-11-05")
    with pytest.raises(comparison_journal.JournalBlocked) as blocked:
        caller.transact("bad", action)
    assert json.loads(caller_path.read_text())["head"] == blocked.value.result["head"]
    reopened = durable_caller()(caller_path, comparison_journal)
    assert reopened.read()["blocked"]
    with pytest.raises(comparison_journal.JournalBlocked):
        reopened.transact("bad", action)


def test_completed_retry_syncs_independent_caller_directory(tmp_path, monkeypatch):
    """An uncertain caller-state replacement must be synced again on retry."""
    module = importlib.import_module("ggTrader.lab.research_accounting_caller")
    caller = module.DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "book.json",
        comparison_journal,
        opening(),
        {"version": 1, "events": []},
    )
    action = command("interest", amount=1, date="2024-11-02")
    caller.transact("credit", action)
    calls = []
    monkeypatch.setattr(module, "_sync_directory", lambda path: calls.append(path))
    assert caller.transact("credit", action)["cash"] == 101
    assert calls == [tmp_path]


def test_caller_and_journal_cannot_share_lock_paths(tmp_path):
    """Replacing either participant's sidecar could split simultaneous writers."""
    with pytest.raises(ValueError, match="distinct"):
        durable_caller().create(
            tmp_path / "caller",
            tmp_path / "caller.lock",
            comparison_journal,
            opening(),
            {"version": 1, "events": []},
        )


@pytest.mark.parametrize("operation", ["create", "transaction"])
def test_recovery_syncs_visible_caller_state_after_uncertain_publish(
    tmp_path, monkeypatch, operation
):
    """A visible replacement is confirmed before recovery returns a head."""
    module = importlib.import_module("ggTrader.lab.research_accounting_caller")
    caller_path, journal_path = tmp_path / "caller.json", tmp_path / "book.json"
    real_sync = module._sync_directory
    calls = []

    def fail_final_sync(path):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("uncertain caller sync")
        real_sync(path)

    if operation == "transaction":
        caller = module.DurableCaller.create(
            caller_path, journal_path, comparison_journal, opening(), {"version": 1, "events": []}
        )
    monkeypatch.setattr(module, "_sync_directory", fail_final_sync)
    with pytest.raises(OSError, match="uncertain caller sync"):
        if operation == "create":
            module.DurableCaller.create(
                caller_path,
                journal_path,
                comparison_journal,
                opening(),
                {"version": 1, "events": []},
            )
        else:
            caller.transact("credit", command("interest", amount=1, date="2024-11-02"))
    calls.clear()
    recovered = module.DurableCaller(caller_path, comparison_journal)
    result = recovered.recover_create() if operation == "create" else recovered.read()
    assert result["cash"] == (100 if operation == "create" else 101)
    assert calls == [tmp_path]
