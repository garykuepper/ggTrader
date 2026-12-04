"""Test the synthetic journal against the precommitted cash and crash cases."""

import importlib
import multiprocessing

import pytest

pytestmark = pytest.mark.study


def opening() -> dict:
    """Return the precommitted synthetic opening."""
    return {
        "params": {"st_rate": 0.24, "lt_rate": 0.15},
        "cash": 100,
        "history_start": "2024-10-01",
        "window_start": "2024-11-01",
        "lots": [
            {
                "symbol": "X",
                "qty": 1,
                "basis_per_share": 50,
                "acquired": "2024-06-01",
                "purchased": "2024-06-01",
                "replacement_used": False,
                "purchase_id": "X",
                "purchase_order": 1,
            }
        ],
        "history": [],
        "no_pending_prior_washes": True,
        "complete_history": True,
        "zero_prior_tax_history": True,
        "no_unrepresented_cash_movements": True,
        "no_pre_window_unpaid_receivables": True,
    }


def command(kind: str, **kwargs: object) -> dict:
    """Construct a command with explicit named inputs."""
    return {"kind": kind, "inputs": kwargs}


def worker(path: str, identifier: str) -> None:
    """Commit an independent interest action in a second process."""
    module = importlib.import_module("comparison_journal")
    module.transact(path, identifier, command("interest", amount=20, date="2024-11-02"))


def test_reopen_and_idempotent_retry_preserve_cash_and_event_head(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    module.create(path, opening(), {"version": 1, "events": []})
    interest = command("interest", amount=20, date="2024-11-02")
    module.transact(path, "one", interest)
    module.transact(path, "two", command("buy", symbol="X", qty=1, price=40, date="2024-11-03"))
    result = module.transact(
        path, "three", command("sell", symbol="X", qty=1, price=60, date="2024-11-04")
    )
    assert result["cash"] == 140
    assert result["sales"][-1]["gain"] == 10
    assert module.read(path) == result
    assert module.transact(path, "one", interest) == result
    with pytest.raises(ValueError, match="transaction"):
        module.transact(path, "one", command("interest", amount=21, date="2024-11-02"))
    assert module.read(path) == result


def test_missing_corrupt_or_unsupported_manifest_fail_closed(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    with pytest.raises((ValueError, OSError)):
        module.read(path)
    with pytest.raises(ValueError):
        module.create(path, opening(), {"version": 1, "events": [{"id": "ric"}]})
    assert not path.exists()
    module.create(path, opening(), {"version": 1, "events": []})
    path.write_text('{"version": 1}')
    with pytest.raises(ValueError):
        module.read(path)
    with pytest.raises(ValueError):
        module.transact(path, "one", command("interest", amount=20, date="2024-11-02"))


def test_uncertain_replacement_is_resolved_by_transaction_id(
    tmp_path: object, monkeypatch: object
) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    module.create(path, opening(), {"version": 1, "events": []})
    original = module._sync_directory

    def fail_after_replace(directory: object) -> None:
        raise OSError("uncertain commit")

    monkeypatch.setattr(module, "_sync_directory", fail_after_replace)
    item = command("interest", amount=20, date="2024-11-02")
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "one", item)
    monkeypatch.setattr(module, "_sync_directory", original)
    assert module.transact(path, "one", item)["cash"] == 120
    with pytest.raises(ValueError, match="transaction"):
        module.transact(path, "one", command("interest", amount=21, date="2024-11-02"))
    assert module.read(path)["cash"] == 120


def test_two_process_writers_reload_under_shared_lock(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    module.create(path, opening(), {"version": 1, "events": []})
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=worker, args=(str(path), name)) for name in ("a", "b")]
    for process in processes:
        process.start()
    for process in processes:
        process.join(10)
        assert process.exitcode == 0
    assert module.read(path)["cash"] == 140


def test_initial_event_head_is_pinned_and_verified(tmp_path: object) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    module.create(path, opening(), {"version": 1, "events": []})
    data = json.loads(path.read_text())
    assert len(data["opening_event_head"]) == 64
    data["opening_event_head"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.read(path)


def test_failed_replace_preserves_previous_journal(tmp_path: object, monkeypatch: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    original = module.create(path, opening(), {"version": 1, "events": []})
    replace = module.os.replace

    def fail_replace(source: object, target: object) -> None:
        raise OSError("before replacement")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    item = command("interest", amount=20, date="2024-11-02")
    with pytest.raises(OSError, match="before replacement"):
        module.transact(path, "one", item)
    assert module.read(path) == original
    monkeypatch.setattr(module.os, "replace", replace)
    assert module.transact(path, "one", item)["cash"] == 120


def test_altered_transaction_is_rejected_on_reopen(tmp_path: object) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal.json"
    module.create(path, opening(), {"version": 1, "events": []})
    module.transact(path, "one", command("interest", amount=20, date="2024-11-02"))
    data = json.loads(path.read_text())
    data["transactions"][0]["command"]["inputs"]["amount"] = 200
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.read(path)
