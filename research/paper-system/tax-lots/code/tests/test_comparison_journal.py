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
    remaining = module.transact(
        path, "four", command("sell", symbol="X", qty=1, price=60, date="2024-11-05")
    )
    assert (remaining["sales"][-1]["qty"], remaining["sales"][-1]["basis"]) == (1, 40)
    assert remaining["cash"] == 200
    assert module.transact(path, "one", interest) == remaining
    with pytest.raises(ValueError, match="transaction"):
        module.transact(path, "one", command("interest", amount=21, date="2024-11-02"))
    assert module.read(path) == remaining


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


def test_lock_name_cannot_replace_another_journals_lock(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    lock_path = tmp_path / "journal.lock"
    with pytest.raises(ValueError):
        module.create(lock_path, opening(), {"version": 1, "events": []})
    assert not lock_path.exists()
    module.create(path, opening(), {"version": 1, "events": []})
    inode = lock_path.stat().st_ino
    for operation in (
        lambda: module.create(lock_path, opening(), {"version": 1, "events": []}),
        lambda: module.read(lock_path),
        lambda: module.transact(lock_path, "x", command("interest", amount=1, date="2024-11-02")),
    ):
        with pytest.raises(ValueError):
            operation()
    assert lock_path.stat().st_ino == inode
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=worker, args=(str(path), name)) for name in ("a", "b")]
    for process in processes:
        process.start()
    for process in processes:
        process.join(10)
        assert process.exitcode == 0
    assert module.read(path)["cash"] == 140
    assert lock_path.stat().st_ino == inode


def test_duplicate_manifest_events_are_rejected_on_read(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), {"version": 1, "events": []})
    raw = path.read_text().replace('"events":[]', '"events":[{"id":"hidden"}],"events":[]')
    path.write_text(raw)
    with pytest.raises(ValueError):
        module.read(path)


@pytest.mark.parametrize("version", [True, 1.0])
@pytest.mark.parametrize("field", ["journal", "manifest"])
def test_versions_require_integer_one(tmp_path: object, version: object, field: str) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    if field == "manifest":
        with pytest.raises(ValueError):
            module.create(path, opening(), {"version": version, "events": []})
    module.create(path, opening(), {"version": 1, "events": []})
    data = json.loads(path.read_text())
    if field == "journal":
        data["version"] = version
    else:
        data["manifest"]["version"] = version
        data["opening_hash"] = module._hash(
            {"version": 1, "opening": data["opening"], "manifest": data["manifest"]}
        )
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.read(path)


@pytest.mark.parametrize("date", [20241102, "2024-11-2", "2024-11-02T00:00:00", "2024-02-30"])
def test_command_dates_are_canonical_on_apply_and_replay(tmp_path: object, date: object) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    initial = module.create(path, opening(), {"version": 1, "events": []})
    with pytest.raises(ValueError):
        module.transact(path, "bad", command("interest", amount=20, date=date))
    assert module.read(path) == initial
    module.transact(path, "good", command("interest", amount=20, date="2024-11-02"))
    data = json.loads(path.read_text())
    entry = data["transactions"][0]
    entry["command"]["inputs"]["date"] = date
    entry["input_hash"] = module._hash(entry["command"])
    entry["hash"] = module._hash({k: v for k, v in entry.items() if k != "hash"})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.read(path)


def test_existing_lock_named_journal_and_alias_are_rejected(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    forbidden = tmp_path / "other.lock"
    alias = tmp_path / "alias"
    module.create(path, opening(), {"version": 1, "events": []})
    path.rename(forbidden)
    alias.symlink_to(forbidden)
    original = forbidden.read_bytes()
    for candidate in (forbidden, alias):
        with pytest.raises(ValueError):
            module.read(candidate)
        with pytest.raises(ValueError):
            module.transact(candidate, "x", command("interest", amount=1, date="2024-11-02"))
    assert forbidden.read_bytes() == original


def test_lock_symlink_to_other_journal_is_rejected(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    other = tmp_path / "other.json"
    target = tmp_path / "journal.json"
    module.create(other, opening(), {"version": 1, "events": []})
    original = other.read_bytes()
    (tmp_path / "journal.json.lock").symlink_to(other)
    with pytest.raises(OSError):
        module.create(target, opening(), {"version": 1, "events": []})
    assert other.read_bytes() == original and not target.exists()


def manifest() -> dict:
    """Return the separately precommitted synthetic manifest."""
    return {
        "version": 2,
        "events": [
            {
                "id": "synthetic-X-1",
                "revision": "r1",
                "symbol": "X",
                "ex_date": "2024-11-05",
                "earliest_cash_date": "2024-11-10",
                "earliest_source": "synthetic-calendar-1",
            }
        ],
    }


def test_manifest_requires_registration_and_blocks_cash_boundary(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    module.transact(path, "interest", command("interest", amount=20, date="2024-11-04"))
    sale = command("sell", symbol="X", qty=1, price=60, date="2024-11-05")
    with pytest.raises(ValueError, match="register"):
        module.transact(path, "sale", sale)
    registration = command("register_event", id="synthetic-X-1", revision="r1", date="2024-11-05")
    module.transact(path, "register", registration)
    result = module.transact(path, "sale", sale)
    assert result["cash"] == 180
    assert result["sales"][-1]["gain"] == 10
    assert module.read(path) == result
    assert module.transact(path, "register", registration) == result
    with pytest.raises(ValueError, match="duplicate"):
        module.transact(path, "again", registration)
    with pytest.raises(ValueError, match="cash"):
        module.transact(path, "later", command("interest", amount=1, date="2024-11-10"))


def test_failed_registration_with_pending_receivable_persists_block(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    module.transact(
        path,
        "ordinary",
        command(
            "entitle_dividend",
            identifier="ordinary",
            symbol="X",
            shares=1,
            per_share=1,
            ex_date="2024-11-02",
            payable_date="2024-11-20",
            qualified=False,
            source="synthetic",
            known_date="2024-11-01",
        ),
    )
    with pytest.raises(ValueError, match="registration"):
        module.transact(
            path,
            "bad",
            command("register_event", id="synthetic-X-1", revision="wrong", date="2024-11-05"),
        )
    assert module.read(path)["blocked"]
    with pytest.raises(ValueError, match="registration"):
        module.transact(
            path,
            "bad",
            command("register_event", id="synthetic-X-1", revision="wrong", date="2024-11-05"),
        )
    with pytest.raises(ValueError, match="blocked"):
        module.transact(path, "later", command("interest", amount=1, date="2024-11-06"))


def test_early_receipt_invalidates_after_reopen(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    module.transact(
        path,
        "register",
        command("register_event", id="synthetic-X-1", revision="r1", date="2024-11-05"),
    )
    with pytest.raises(ValueError, match="receipt"):
        module.transact(
            path,
            "receipt",
            command("receipt", id="synthetic-X-1", revision="r1", date="2024-11-09"),
        )
    assert module.read(path)["blocked"]
    with pytest.raises(ValueError, match="blocked"):
        module.transact(path, "later", command("interest", amount=1, date="2024-11-06"))


def test_manifest_rejects_duplicate_identity(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    value = manifest()
    value["events"].append(dict(value["events"][0], revision="r2"))
    with pytest.raises(ValueError):
        module.create(tmp_path / "journal", opening(), value)


def test_conflicting_receipt_invalidates_and_valid_receipt_is_unsupported(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    module.transact(
        path,
        "registration",
        command("register_event", id="synthetic-X-1", revision="r1", date="2024-11-05"),
    )
    with pytest.raises(ValueError, match="unsupported"):
        module.transact(
            path,
            "valid",
            command("receipt", id="synthetic-X-1", revision="r1", date="2024-11-10"),
        )
    assert not module.read(path)["blocked"]
    with pytest.raises(ValueError, match="receipt"):
        module.transact(
            path,
            "conflict",
            command("receipt", id="synthetic-X-1", revision="r2", date="2024-11-10"),
        )
    assert module.read(path)["blocked"]


def registration_worker(path: str, ready: object, proceed: object, conflicting: bool) -> None:
    """Serialize two real writers with the valid registration committed first."""
    module = importlib.import_module("comparison_journal")
    if conflicting:
        ready.wait(10)
        try:
            module.transact(
                path,
                "conflict",
                command("register_event", id="synthetic-X-1", revision="r2", date="2024-11-05"),
            )
        except ValueError:
            pass
        proceed.set()
    else:
        module.transact(
            path,
            "valid",
            command("register_event", id="synthetic-X-1", revision="r1", date="2024-11-05"),
        )
        ready.set()
        assert proceed.wait(10)


@pytest.mark.parametrize(
    "ex_date,cash_date",
    [("2024-10-20", "2024-11-10"), ("2024-11-01", "2024-11-10"), ("2024-09-20", "2024-10-10")],
)
def test_opening_replay_rejects_known_event_before_or_on_window_start(
    tmp_path: object, ex_date: str, cash_date: str
) -> None:
    module = importlib.import_module("comparison_journal")
    value = manifest()
    value["events"][0].update(ex_date=ex_date, earliest_cash_date=cash_date)
    path = tmp_path / "journal"
    with pytest.raises(ValueError, match="opening"):
        module.create(path, opening(), value)
    assert not path.exists()


@pytest.mark.parametrize("kind", ["entitle_dividend", "pay_dividend"])
def test_ordinary_dividend_cannot_use_pinned_identity(tmp_path: object, kind: str) -> None:
    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    initial = module.create(path, opening(), manifest())
    if kind == "entitle_dividend":
        item = command(
            kind,
            identifier="synthetic-X-1",
            symbol="X",
            shares=1,
            per_share=1,
            ex_date="2024-11-02",
            payable_date="2024-11-03",
            qualified=False,
            source="synthetic",
            known_date="2024-11-01",
        )
    else:
        item = command(kind, identifier="synthetic-X-1", date="2024-11-03")
    with pytest.raises(ValueError, match="reserved"):
        module.transact(path, "ordinary", item)
    assert module.read(path) == initial


@pytest.mark.parametrize(
    "change", [{"revision": "r2"}, {"date": "2024-11-06"}, {"evidence": "different"}]
)
def test_conflicting_registration_after_valid_persists_block(
    tmp_path: object, change: dict
) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    registration = command("register_event", id="synthetic-X-1", revision="r1", date="2024-11-05")
    before = module.transact(path, "valid", registration)
    old = json.loads(path.read_text())
    assert module.transact(path, "valid", registration) == before
    assert json.loads(path.read_text()) == old
    with pytest.raises(ValueError, match="registration"):
        module.transact(
            path, "conflict", command("register_event", **(registration["inputs"] | change))
        )
    after = module.read(path)
    saved = json.loads(path.read_text())
    assert after["blocked"] and after["cash"] == before["cash"]
    assert saved["opening_hash"] == old["opening_hash"]
    assert saved["transactions"][:1] == old["transactions"]
    assert saved["transactions"][1]["previous"] == old["transactions"][0]["hash"]


def test_valid_first_two_writers_persist_conflicting_registration(tmp_path: object) -> None:
    import json

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    module.create(path, opening(), manifest())
    context = multiprocessing.get_context("spawn")
    ready, proceed = context.Event(), context.Event()
    processes = [
        context.Process(target=registration_worker, args=(str(path), ready, proceed, conflict))
        for conflict in (False, True)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
        assert process.exitcode == 0
    result = module.read(path)
    entries = json.loads(path.read_text())["transactions"]
    assert result["blocked"] and result["cash"] == 100
    assert [entry["id"] for entry in entries] == ["valid", "conflict"]
    assert entries[1]["previous"] == entries[0]["hash"]


def test_reopen_legacy_midnight_opening_preserves_hash(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    values = opening()
    values["window_start"] = "2024-11-01T00:00:00"
    manifest_value = {"version": 1, "events": []}
    ledger = module._opening(values)
    opening_hash = module._hash({"version": 1, "opening": values, "manifest": manifest_value})
    data = {
        "version": 1,
        "opening": values,
        "manifest": manifest_value,
        "opening_hash": opening_hash,
        "opening_event_head": ledger.events[-1].hash,
        "transactions": [],
    }
    path = tmp_path / "legacy.json"
    path.write_bytes(module._encoded(data))
    assert module.read(path)["cash"] == 100
    module.transact(path, "one", command("interest", amount=20, date="2024-11-02"))
    import json

    assert json.loads(path.read_text())["opening_hash"] == opening_hash
