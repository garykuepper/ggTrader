"""Check independently retained heads against synthetic journal changes."""

import importlib
import multiprocessing

import pytest
from test_comparison_journal import command, opening

pytestmark = pytest.mark.study


def _writer(path: str, pin: str, identifier: str, queue: object) -> None:
    module = importlib.import_module("comparison_journal")
    try:
        result = module.transact(
            path, identifier, command("interest", amount=20, date="2024-11-02"), pin
        )
        queue.put(("ok", result["head"]))
    except ValueError:
        queue.put(("rejected", None))


def test_retained_pin_rejects_rollback_and_stale_operations(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    initial = module.initial_head(values, manifest)
    assert module.create(path, values, manifest, initial)["head"] == initial
    original = path.read_bytes()
    item = command("interest", amount=20, date="2024-11-02")
    result = module.transact(path, "one", item, initial)
    assert result["cash"] == 120
    head = result["head"]
    assert head != initial
    assert module.read(path, head) == result
    before = path.read_bytes()
    with pytest.raises(ValueError):
        module.read(path, initial)
    with pytest.raises(ValueError):
        module.transact(path, "two", item, initial)
    with pytest.raises(ValueError):
        module.transact(path, "one", item, head)
    assert path.read_bytes() == before
    path.write_bytes(original)
    with pytest.raises(ValueError):
        module.read(path, head)
    with pytest.raises(ValueError):
        module.transact(path, "two", item, head)
    assert path.read_bytes() == original


def test_uncertain_retry_requires_exact_immediate_successor(
    tmp_path: object, monkeypatch: object
) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    item = command("interest", amount=20, date="2024-11-02")
    sync = module._sync_directory

    def fail_sync(directory: object) -> None:
        raise OSError("uncertain")

    monkeypatch.setattr(module, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "one", item, pin)
    after = path.read_bytes()
    with pytest.raises(ValueError):
        module.transact(path, "one", item, pin)
    with pytest.raises(ValueError):
        module.transact(path, "other", item, pin, uncertain_retry=True)
    with pytest.raises(ValueError):
        module.transact(
            path,
            "one",
            command("interest", amount=21, date="2024-11-02"),
            pin,
            uncertain_retry=True,
        )
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "one", item, pin, uncertain_retry=True)
    assert path.read_bytes() == after
    monkeypatch.setattr(module, "_sync_directory", sync)
    result = module.transact(path, "one", item, pin, uncertain_retry=True)
    assert result["cash"] == 120
    assert module.read(path, result["head"]) == result


def test_competing_writers_cannot_both_advance_same_pin(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    workers = [
        context.Process(target=_writer, args=(str(path), pin, name, queue)) for name in ("a", "b")
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)
        assert worker.exitcode == 0
    outcomes = [queue.get(timeout=2) for _ in workers]
    assert sorted(status for status, _ in outcomes) == ["ok", "rejected"]
    head = next(head for status, head in outcomes if status == "ok")
    assert module.read(path, head)["cash"] == 120


def test_before_replace_retries_and_mismatched_opening_fails(
    tmp_path: object, monkeypatch: object
) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    before = path.read_bytes()
    replace = module.os.replace

    def fail_replace(source: object, target: object) -> None:
        raise OSError("before replace")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    item = command("interest", amount=20, date="2024-11-02")
    with pytest.raises(OSError, match="before replace"):
        module.transact(path, "one", item, pin)
    assert path.read_bytes() == before
    monkeypatch.setattr(module.os, "replace", replace)
    result = module.transact(path, "one", item, pin, uncertain_retry=True)
    assert result["cash"] == 120
    other = tmp_path / "other"
    values["cash"] = 101
    other_pin = module.initial_head(values, manifest)
    module.create(other, values, manifest, other_pin)
    path.write_bytes(other.read_bytes())
    with pytest.raises(ValueError, match="head"):
        module.read(path, result["head"])
    for invalid in (None, "", "0" * 63, "z" * 64):
        with pytest.raises(ValueError):
            module.read(path, invalid)
    with pytest.raises(FileNotFoundError):
        module.read(tmp_path / "missing", pin)


def test_uncertain_retry_rejects_later_entry(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    item = command("interest", amount=20, date="2024-11-02")
    first = module.transact(path, "one", item, pin)
    module.transact(path, "two", item, first["head"])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="head"):
        module.transact(path, "one", item, pin, uncertain_retry=True)
    assert path.read_bytes() == before


def test_blocked_result_carries_head_and_uncertain_retry_syncs(
    tmp_path: object, monkeypatch: object
) -> None:
    from test_comparison_journal import manifest

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, events = opening(), manifest()
    pin = module.initial_head(values, events)
    module.create(path, values, events, pin)
    item = command("register_event", id="wrong", revision="r1", date="2024-12-02")
    sync = module._sync_directory

    def fail_sync(directory: object) -> None:
        raise OSError("uncertain")

    monkeypatch.setattr(module, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "bad", item, pin)
    before = path.read_bytes()
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "bad", item, pin, uncertain_retry=True)
    monkeypatch.setattr(module, "_sync_directory", sync)
    with pytest.raises(module.JournalBlocked) as caught:
        module.transact(path, "bad", item, pin, uncertain_retry=True)
    assert caught.value.result["blocked"]
    assert module.read(path, caught.value.result["head"])["blocked"]
    assert path.read_bytes() == before


def _settled(module: object, path: object) -> str:
    from test_journaled_ric_settlement import fixture, receipt

    values, manifest = fixture()
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    items = [
        ("interest", command("interest", amount=100, date="2024-11-20")),
        ("registration", command("register_event", id="ric-X", revision="r1", date="2024-12-02")),
        ("sale", command("sell", symbol="X", qty=1, price=3, date="2024-12-03")),
        ("buy", command("buy", symbol="Y", qty=1, price=79, date="2024-12-04")),
        ("close", command("close_and_fund", year=2024, payment=24, date="2025-01-09")),
        ("settle", receipt()),
    ]
    for identifier, item in items:
        pin = module.transact(path, identifier, item, pin)["head"]
    return pin


def test_bound_conflict_uncertain_retry_requires_original_id(
    tmp_path: object, monkeypatch: object
) -> None:
    from test_journaled_ric_settlement import receipt

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    pin = _settled(module, path)
    changed = receipt()
    changed["inputs"]["source"] = "changed"
    generated = "receipt-conflict:" + module._hash({"id": "settle", "command": changed})
    sync = module._sync_directory

    def fail_sync(directory: object) -> None:
        raise OSError("uncertain")

    monkeypatch.setattr(module, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "settle", changed, pin)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="head"):
        module.transact(path, generated, changed, pin, uncertain_retry=True)
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "settle", changed, pin, uncertain_retry=True)
    monkeypatch.setattr(module, "_sync_directory", sync)
    with pytest.raises(module.JournalBlocked) as blocked:
        module.transact(path, "settle", changed, pin, uncertain_retry=True)
    assert blocked.value.result["blocked"]
    assert blocked.value.result["cash"] == pytest.approx(7.6)
    assert module.read(path, blocked.value.result["head"])["blocked"]
    assert path.read_bytes() == before


def test_unrelated_generated_looking_stop_cannot_be_recovered(
    tmp_path: object, monkeypatch: object
) -> None:
    from test_journaled_ric_settlement import receipt

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    pin = _settled(module, path)
    changed = receipt()
    changed["inputs"]["source"] = "changed"
    generated = "receipt-conflict:" + module._hash({"id": "settle", "command": changed})
    with pytest.raises(module.JournalBlocked):
        module.transact(path, generated, changed, pin)
    before = path.read_bytes()

    def no_sync(directory: object) -> None:
        raise AssertionError("unrelated request must not sync")

    monkeypatch.setattr(module, "_sync_directory", no_sync)
    with pytest.raises(ValueError, match="head"):
        module.transact(path, "settle", changed, pin, uncertain_retry=True)
    assert path.read_bytes() == before


def test_creation_recovery_syncs_before_accepting_opening(
    tmp_path: object, monkeypatch: object
) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    sync = module._sync_directory

    def fail_sync(directory: object) -> None:
        raise OSError("uncertain")

    monkeypatch.setattr(module, "_sync_directory", fail_sync)
    with pytest.raises(OSError, match="uncertain"):
        module.create(path, values, manifest, pin)
    with pytest.raises(OSError, match="uncertain"):
        module.read(path, pin)
    monkeypatch.setattr(module, "_sync_directory", sync)
    assert module.read(path, pin)["cash"] == 100


def test_rehashed_valid_alternate_transaction_rejected_by_retained_head(tmp_path: object) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path, alternate = tmp_path / "journal", tmp_path / "alternate"
    values, manifest = opening(), {"version": 1, "events": []}
    pin = module.initial_head(values, manifest)
    module.create(path, values, manifest, pin)
    module.create(alternate, values, manifest, pin)
    expected = module.transact(path, "one", command("interest", amount=20, date="2024-11-02"), pin)
    module.transact(alternate, "one", command("interest", amount=21, date="2024-11-02"), pin)
    replacement = alternate.read_bytes()
    assert (
        json.loads(replacement)["transactions"][0]["input_hash"]
        != json.loads(path.read_bytes())["transactions"][0]["input_hash"]
    )
    path.write_bytes(replacement)
    with pytest.raises(ValueError, match="head"):
        module.read(path, expected["head"])
    with pytest.raises(ValueError, match="head"):
        module.transact(
            path, "another", command("interest", amount=1, date="2024-11-03"), expected["head"]
        )
    assert path.read_bytes() == replacement


def test_unbound_legacy_stop_requires_direct_caller_and_retained_pin(tmp_path: object) -> None:
    from pathlib import Path

    from test_journaled_ric_settlement import receipt

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    fixture = Path(__file__).with_name("fixtures") / "legacy-unbound-stop.json"
    before = fixture.read_bytes()
    path.write_bytes(before)
    # Captured from the independently run 59599859 reader, not derived from this journal.
    predecessor = "b4ed8da9c229659c6acd570eb4956673715064adeb7d230777466d625d83aca8"
    legacy_head = "fa9b8d8cb68236fd5c736113019a816e1f46cf9701a06b6fa264b26e89725e7d"
    stop_id = "receipt-conflict:5ecda7119dfd968c6f916fcb158b8a96525d776232df0d3e41521515c23b8871"
    changed = receipt()
    changed["inputs"]["source"] = "changed"
    assert module.read(path, legacy_head)["blocked"]
    with pytest.raises(ValueError, match="head"):
        module.transact(path, "settle", changed, predecessor, uncertain_retry=True)
    with pytest.raises(module.JournalBlocked) as blocked:
        module.transact(path, stop_id, changed, predecessor, uncertain_retry=True)
    assert blocked.value.result["head"] == legacy_head
    assert path.read_bytes() == before
