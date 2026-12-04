"""Check journaled RIC settlement against the precommitted hand figures."""

import importlib

import pytest
from test_comparison_journal import command, opening

pytestmark = pytest.mark.study


def fixture() -> tuple[dict, dict]:
    """Return the precommitted opening and one pinned synthetic event."""
    values = opening()
    values["cash"] = 0
    values["lots"][0].update(qty=2, basis_per_share=3)
    manifest = {
        "version": 4,
        "events": [
            {
                "id": "ric-X",
                "revision": "r1",
                "symbol": "X",
                "ex_date": "2024-12-02",
                "earliest_cash_date": "2025-01-10",
                "earliest_source": "calendar-1",
                "issuer": "RIC",
                "declaration": "2024-11-15",
                "record": "2024-12-03",
                "scheduled": "2025-01-10",
                "cents_per_share": 500,
                "character": "nonqualified",
                "source": "distribution-1",
                "known_date": "2024-11-15",
            }
        ],
    }
    return values, manifest


def prepared(path: object) -> object:
    """Create the journal and perform the pre-receipt actions."""
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    module.transact(path, "interest", command("interest", amount=100, date="2024-11-20"))
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    module.transact(path, "sale", command("sell", symbol="X", qty=1, price=3, date="2024-12-03"))
    module.transact(path, "buy", command("buy", symbol="Y", qty=1, price=79, date="2024-12-04"))
    result = module.transact(
        path, "close", command("close_and_fund", year=2024, payment=24, date="2025-01-09")
    )
    assert result["cash"] == 0
    return module


def receipt(sales: list | None = None) -> dict:
    """Specify payment evidence and the optional actual-lot funding sale."""
    return command(
        "receipt",
        id="ric-X",
        revision="r1",
        actual_date="2025-01-10",
        observed_date="2025-01-15",
        source="receipt-1",
        receipt_id="receipt-id-1",
        receipt_revision="rev-1",
        observed_amount=10,
        as_of="2025-01-17",
        sales=sales or [],
        payment_date="2025-01-17",
    )


def test_receipt_revises_prior_year_and_survives_reopen_and_retry(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    before = module.read(path)
    with pytest.raises(ValueError, match="cash"):
        module.transact(path, "too-early", command("interest", amount=1, date="2025-01-10"))
    assert module.read(path) == before
    result = module.transact(path, "settle", receipt())
    assert result["cash"] == pytest.approx(7.60)
    assert result["assessments"]["2024"] == pytest.approx(26.40)
    assert result["paid"] == pytest.approx(26.40)
    assert result["ric"][0]["shares"] == 2
    assert result["ric"][0]["lots"] == [{"lot_id": "L000001", "qty": 2}]
    assert result["ric"][0]["actual_date"] == "2025-01-10"
    assert result["ric"][0]["observed_date"] == "2025-01-15"
    assert module.read(path) == result
    assert module.transact(path, "settle", receipt()) == result
    with pytest.raises(ValueError, match="duplicate"):
        module.transact(path, "duplicate", receipt())
    assert module.read(path) == result


def test_costed_sale_uses_owned_lot_and_commits_with_settlement(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    sale = {
        "symbol": "X",
        "lot_id": "L000001",
        "qty": 1,
        "price": 5.5,
        "cost_rate": 1 / 11,
        "date": "2025-01-16",
    }
    result = module.transact(path, "settle", receipt([sale]))
    assert result["cash"] == pytest.approx(12.60)
    assert result["sales"][-1]["lot_id"] == "L000001"
    assert result["sales"][-1]["basis"] == 3
    assert result["sales"][-1]["proceeds"] == pytest.approx(5)
    assert result["sales"][-1]["gain"] == pytest.approx(2)
    assert module.read(path) == result


@pytest.mark.parametrize(
    "change",
    [
        {"lot_id": "wrong"},
        {"qty": 2},
        {"price": 2},
        {"date": "2025-01-15"},
    ],
)
def test_invalid_funding_sale_rolls_back(tmp_path: object, change: dict) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    original = path.read_bytes()
    sale = {
        "symbol": "X",
        "lot_id": "L000001",
        "qty": 1,
        "price": 5.5,
        "cost_rate": 1 / 11,
        "date": "2025-01-16",
    } | change
    with pytest.raises(ValueError):
        module.transact(path, "settle", receipt([sale]))
    assert path.read_bytes() == original
    assert module.read(path)["cash"] == 0
    assert module.transact(path, "settle", receipt())["cash"] == pytest.approx(7.6)


def test_conflicting_receipt_persists_block(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    bad = receipt()
    bad["inputs"]["revision"] = "r2"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "conflict", bad)
    assert module.read(path)["blocked"]
    with pytest.raises(ValueError, match="blocked"):
        module.transact(path, "settle", receipt())


def test_settlement_records_dates_and_allows_later_valid_action(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    _, book, _, _ = module._load(path)
    events = book.events
    cash_event = next(e for e in events if e.kind == "ric_receipt")
    income = next(e for e in events if e.kind == "ric_income")
    adjustment = next(e for e in events if e.kind == "tax_adjustment")
    assert str(cash_event.date.date()) == "2025-01-10"
    assert str(income.date.date()) == str(adjustment.date.date()) == "2025-01-15"
    assert income.payload["recognition_date"].startswith("2024-12-31")
    assert adjustment.payload["amount"] == pytest.approx(2.4)
    result = module.transact(path, "later", command("interest", amount=1, date="2025-01-18"))
    assert result["cash"] == pytest.approx(8.6)
    assert module.read(path) == result


def test_conflict_after_settlement_persists_block_without_repeating_cash(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    result = module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "conflicting-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "conflict", changed)
    blocked = module.read(path)
    assert blocked["blocked"] and blocked["cash"] == result["cash"]
    assert blocked["assessments"] == result["assessments"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("character", "qualified"),
        ("known_date", "2024-12-03"),
        ("source", "unknown"),
        ("earliest_cash_date", "2025-01-11"),
    ],
)
def test_unsupported_or_late_manifest_fails_closed(
    tmp_path: object, field: str, value: str
) -> None:
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    manifest["events"][0][field] = value
    with pytest.raises(ValueError):
        module.create(tmp_path / "journal", values, manifest)


@pytest.mark.parametrize(
    "field,value",
    [
        ("observed_date", "2025-01-09"),
        ("actual_date", "2025-02-01"),
        ("payment_date", "2025-01-15"),
        ("source", "unknown"),
    ],
)
def test_unsupported_receipt_fails_without_accounting_mutation(
    tmp_path: object, field: str, value: str
) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    before = path.read_bytes()
    item = receipt()
    item["inputs"][field] = value
    with pytest.raises(ValueError):
        module.transact(path, "settle", item)
    assert path.read_bytes() == before


def test_settlement_write_failure_and_uncertain_retry(
    tmp_path: object, monkeypatch: object
) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    before = path.read_bytes()
    original = module.os.replace

    def failed_replace(source: object, target: object) -> None:
        raise OSError("before replacement")

    monkeypatch.setattr(module.os, "replace", failed_replace)
    with pytest.raises(OSError, match="before replacement"):
        module.transact(path, "settle", receipt())
    assert path.read_bytes() == before
    monkeypatch.setattr(module.os, "replace", original)
    sync = module._sync_directory

    def uncertain(directory: object) -> None:
        raise OSError("uncertain commit")

    monkeypatch.setattr(module, "_sync_directory", uncertain)
    with pytest.raises(OSError, match="uncertain"):
        module.transact(path, "settle", receipt())
    monkeypatch.setattr(module, "_sync_directory", sync)
    result = module.transact(path, "settle", receipt())
    assert result["cash"] == pytest.approx(7.6)
    assert module.read(path) == result


def test_initial_close_requires_full_payment_and_rolls_back(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    module.transact(path, "interest", command("interest", amount=100, date="2024-11-20"))
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    before = path.read_bytes()
    with pytest.raises(ValueError, match="fully paid"):
        module.transact(
            path, "short-close", command("close_and_fund", year=2024, payment=1, date="2025-01-09")
        )
    assert path.read_bytes() == before


def test_loss_sale_is_rejected_and_does_not_change_journal(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Loss"):
        module.transact(
            path, "loss", command("sell", symbol="X", qty=1, price=2, date="2024-11-20")
        )
    assert path.read_bytes() == before


def test_tolerance_overpayment_is_rejected_as_unsupported_refund(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    module.transact(path, "interest", command("interest", amount=100, date="2024-11-20"))
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    before = path.read_bytes()
    with pytest.raises(ValueError, match="refund"):
        module.transact(
            path,
            "overpay",
            command("close_and_fund", year=2024, payment=24.00000000005, date="2025-01-09"),
        )
    assert path.read_bytes() == before


def competing_receipt(path: str, ready: object, done: object, conflict: bool) -> None:
    """Run ordered independent writers against the same journal lock."""
    module = importlib.import_module("comparison_journal")
    if conflict:
        assert ready.wait(10)
        item = receipt()
        item["inputs"]["source"] = "other-source"
        try:
            module.transact(path, "conflict", item)
        except ValueError:
            pass
        done.set()
    else:
        module.transact(path, "settle", receipt())
        ready.set()
        assert done.wait(10)


def test_independent_receipt_writers_preserve_conflict_block(tmp_path: object) -> None:
    import multiprocessing

    path = tmp_path / "journal"
    module = prepared(path)
    ctx = multiprocessing.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    processes = [
        ctx.Process(target=competing_receipt, args=(str(path), ready, done, conflict))
        for conflict in (False, True)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
        assert process.exitcode == 0
    result = module.read(path)
    assert result["blocked"] and result["cash"] == pytest.approx(7.6)
    assert result["assessments"]["2024"] == pytest.approx(26.4)


def test_registration_without_owned_lot_persists_block(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    manifest["events"][0]["symbol"] = "Z"
    module.create(path, values, manifest)
    with pytest.raises(ValueError, match="registration"):
        module.transact(
            path,
            "register",
            command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
        )
    assert module.read(path)["blocked"]
    with pytest.raises(ValueError, match="blocked"):
        module.transact(path, "later", command("interest", amount=1, date="2024-12-03"))


def test_same_transaction_changed_receipt_persists_stop(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    result = module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    assert module.read(path)["blocked"]
    assert module.read(path)["cash"] == result["cash"]
    data, _, head, _ = module._load(path)
    assert data["transactions"][-1]["previous"] == data["transactions"][-2]["hash"]
    assert data["transactions"][-1]["hash"] == head


def test_duplicate_ordinary_entitlement_is_rejected(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    before = path.read_bytes()
    with pytest.raises(ValueError, match="manifest"):
        module.transact(
            path,
            "duplicate-event",
            command(
                "entitle_dividend",
                identifier="other",
                symbol="X",
                shares=2,
                per_share=5,
                ex_date="2024-12-02",
                payable_date="2024-12-31",
                qualified=False,
                source="other",
                known_date="2024-11-15",
            ),
        )
    assert path.read_bytes() == before


def test_tiny_unpaid_close_rejected_atomically(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    module.create(path, values, manifest)
    module.transact(path, "interest", command("interest", amount=100, date="2024-11-20"))
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    before = path.read_bytes()
    with pytest.raises(ValueError):
        module.transact(
            path,
            "short",
            command("close_and_fund", year=2024, payment=23.99999999995, date="2025-01-09"),
        )
    assert path.read_bytes() == before


def test_receipt_requires_observed_amount_and_cutoff(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    before = path.read_bytes()
    item = receipt()
    del item["inputs"]["observed_amount"]
    with pytest.raises(ValueError):
        module.transact(path, "missing-evidence", item)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("observed_amount", 9),
        ("observed_amount", True),
        ("receipt_id", "unknown"),
        ("receipt_revision", ""),
        ("as_of", "2025-01-16"),
    ],
)
def test_receipt_evidence_is_validated_atomically(
    tmp_path: object, field: str, value: object
) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    before = path.read_bytes()
    item = receipt()
    item["inputs"][field] = value
    with pytest.raises(ValueError):
        module.transact(path, "settle", item)
    assert path.read_bytes() == before
    assert module.read(path)["cash"] == 0


def test_cutoff_prevents_actions_using_future_knowledge(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    item = receipt()
    item["inputs"]["as_of"] = "2025-01-20"
    module.transact(path, "settle", item)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="as.of"):
        module.transact(path, "early", command("interest", amount=1, date="2025-01-18"))
    assert path.read_bytes() == before


def test_fractional_receipt_accepts_roundoff_but_rejects_real_mismatch(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    values["lots"][0]["qty"] = 0.1 + 0.2
    manifest["events"][0]["cents_per_share"] = 100
    module.create(path, values, manifest)
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    module.transact(
        path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-09")
    )
    item = receipt()
    item["inputs"]["observed_amount"] = 0.300001
    before = path.read_bytes()
    with pytest.raises(ValueError, match="amount"):
        module.transact(path, "settle", item)
    assert path.read_bytes() == before
    item["inputs"]["observed_amount"] = 0.30
    result = module.transact(path, "settle", item)
    assert result["cash"] == pytest.approx(0.228)
    assert module.read(path) == result


def test_same_id_numeric_representation_conflict_persists_stop(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    result = module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["observed_amount"] = 10.0
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    assert module.read(path)["blocked"]
    assert module.read(path)["cash"] == result["cash"]


def test_conflict_id_cannot_collide_with_existing_caller_id(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    collision = "receipt-conflict:" + module._hash({"id": "settle", "command": changed})
    module.transact(path, collision, command("interest", amount=1, date="2025-01-09"))
    module.transact(path, "settle", receipt())
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    assert module.read(path)["blocked"]
    import json

    entries = json.loads(path.read_text())["transactions"]
    assert entries[-1]["id"] == collision + ":1"
    assert entries[-1]["conflict_origin"]["caller_id"] == "settle"


def test_conflict_retry_syncs_directory_after_uncertain_replace(
    tmp_path: object, monkeypatch: object
) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    original = module._sync_directory

    def uncertain(directory: object) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(module, "_sync_directory", uncertain)
    with pytest.raises(OSError, match="sync failed"):
        module.transact(path, "settle", changed)
    before = path.read_bytes()
    with pytest.raises(OSError, match="sync failed"):
        module.transact(path, "settle", changed)
    assert path.read_bytes() == before
    monkeypatch.setattr(module, "_sync_directory", original)
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    assert module.read(path)["blocked"]


@pytest.mark.parametrize("name", ["manifest_v3_settled.json", "manifest_v3_original_settled.json"])
def test_legacy_v3_fails_closed_without_changing_bytes(tmp_path: object, name: str) -> None:
    from pathlib import Path

    module = importlib.import_module("comparison_journal")
    path = tmp_path / "journal"
    path.write_bytes((Path(__file__).parent / "fixtures" / name).read_bytes())
    before = path.read_bytes()
    with pytest.raises(ValueError, match="version 3.*independent evidence"):
        module.read(path)
    with pytest.raises(ValueError, match="version 3.*independent evidence"):
        module.transact(path, "later", command("interest", amount=1, date="2025-01-18"))
    assert path.read_bytes() == before


def test_legacy_v3_create_rejected(tmp_path: object) -> None:
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    manifest["version"] = 3
    path = tmp_path / "journal"
    with pytest.raises(ValueError, match="version 3.*independent evidence"):
        module.create(path, values, manifest)
    assert not path.exists()


def test_receipt_rejects_large_integer_dollar_mismatch(tmp_path: object) -> None:
    path = tmp_path / "journal"
    module = importlib.import_module("comparison_journal")
    values, manifest = fixture()
    values["lots"][0]["qty"] = 2**53
    manifest["events"][0]["cents_per_share"] = 100
    module.create(path, values, manifest)
    module.transact(
        path,
        "registration",
        command("register_event", id="ric-X", revision="r1", date="2024-12-02"),
    )
    module.transact(
        path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-09")
    )
    item = receipt()
    item["inputs"]["observed_amount"] = 2**53 + 1
    before = path.read_bytes()
    with pytest.raises(ValueError, match="amount"):
        module.transact(path, "settle", item)
    assert path.read_bytes() == before


def test_conflict_stop_binds_original_request_and_predecessor(tmp_path: object) -> None:
    import json

    path = tmp_path / "journal"
    module = prepared(path)
    settled = module.transact(path, "settle", receipt())
    before = json.loads(path.read_text())
    predecessor = before["transactions"][-1]["hash"]
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    entry = json.loads(path.read_text())["transactions"][-1]
    assert entry.get("conflict_origin") == {
        "version": 1,
        "caller_id": "settle",
        "command_hash": module._hash(changed),
        "previous": predecessor,
    }
    assert module.read(path)["cash"] == settled["cash"]


def test_generated_looking_caller_stop_is_not_another_request_retry(
    tmp_path: object, monkeypatch: object
) -> None:
    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    collision = "receipt-conflict:" + module._hash({"id": "settle", "command": changed})
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, collision, changed)
    before = path.read_bytes()

    def no_sync(directory: object) -> None:
        raise AssertionError("unrelated stop must not be acknowledged")

    monkeypatch.setattr(module, "_sync_directory", no_sync)
    with pytest.raises(ValueError, match="Conflicting transaction ID"):
        module.transact(path, "settle", changed)
    assert path.read_bytes() == before


def test_unbound_historical_conflict_is_readable_but_cannot_prove_retry(
    tmp_path: object, monkeypatch: object
) -> None:
    import json

    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    data = json.loads(path.read_text())
    entry = data["transactions"][-1]
    entry.pop("conflict_origin", None)
    entry["hash"] = module._hash({key: value for key, value in entry.items() if key != "hash"})
    path.write_bytes(module._encoded(data))
    before = path.read_bytes()
    assert module.read(path)["blocked"]
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, entry["id"], changed)
    assert path.read_bytes() == before

    def no_sync(directory: object) -> None:
        raise AssertionError("unbound stop must not be acknowledged")

    monkeypatch.setattr(module, "_sync_directory", no_sync)
    with pytest.raises(ValueError, match="Conflicting transaction ID"):
        module.transact(path, "settle", changed)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["version", "caller_id", "command_hash", "previous", "relation"])
def test_replay_rejects_rehashed_false_conflict_origin(tmp_path: object, change: str) -> None:
    import json

    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    data = json.loads(path.read_text())
    entry = data["transactions"][-1]
    assert "conflict_origin" in entry
    origin = entry["conflict_origin"]
    if change == "relation":
        origin["caller_id"] = data["transactions"][0]["id"]
    else:
        origin[change] = {
            "version": 2,
            "caller_id": "missing",
            "command_hash": "0" * 64,
            "previous": "0" * 64,
        }[change]
    entry["hash"] = module._hash({key: value for key, value in entry.items() if key != "hash"})
    path.write_bytes(module._encoded(data))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        module.read(path)
    with pytest.raises(ValueError):
        module.transact(path, "another", changed)
    assert path.read_bytes() == before


def test_replay_rejects_conflict_origin_on_normal_transaction(tmp_path: object) -> None:
    import json

    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    data = json.loads(path.read_text())
    entry = data["transactions"][-1]
    entry["conflict_origin"] = {
        "version": 1,
        "caller_id": data["transactions"][0]["id"],
        "command_hash": entry["input_hash"],
        "previous": entry["previous"],
    }
    entry["hash"] = module._hash({key: value for key, value in entry.items() if key != "hash"})
    path.write_bytes(module._encoded(data))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        module.read(path)
    assert path.read_bytes() == before


def test_generated_bound_stop_id_cannot_be_used_as_caller_retry(
    tmp_path: object, monkeypatch: object
) -> None:
    import json

    path = tmp_path / "journal"
    module = prepared(path)
    module.transact(path, "settle", receipt())
    changed = receipt()
    changed["inputs"]["source"] = "other-source"
    with pytest.raises(ValueError, match="receipt"):
        module.transact(path, "settle", changed)
    stop_id = json.loads(path.read_text())["transactions"][-1]["id"]
    before = path.read_bytes()

    def no_sync(directory: object) -> None:
        raise AssertionError("generated stop must not be acknowledged as caller retry")

    monkeypatch.setattr(module, "_sync_directory", no_sync)
    with pytest.raises(ValueError, match="Conflicting transaction ID"):
        module.transact(path, stop_id, changed)
    assert path.read_bytes() == before
