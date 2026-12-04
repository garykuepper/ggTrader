"""Exercise precommitted synthetic RIC qualification through the journal."""

from pathlib import Path

import pytest
from journal_client import JournalClient
from test_comparison_journal import command
from test_journaled_ric_settlement import fixture, receipt

pytestmark = pytest.mark.study


def test_prefixed_v5_journal_fails_closed_without_changing_bytes(tmp_path: Path) -> None:
    """A pre-fix reader accepted this independently pinned opening."""
    from comparison_journal import read

    source = Path(__file__).with_name("fixtures") / "pre-fix-v5-95009ba1.json"
    path = tmp_path / "journal.json"
    original = source.read_bytes()
    path.write_bytes(original)
    head = "5faed8d9cb0de15c97df8b2fa684436e66b453bfa1c23fd57491c8babe6d396f"
    with pytest.raises(ValueError, match="RIC facts predate declaration"):
        read(path, head)
    assert path.read_bytes() == original


def setup_qualified(path: object) -> JournalClient:
    """Build the dated four-share hand example."""
    book = JournalClient()
    values, manifest = fixture()
    values["cash"] = 12
    values["lots"] = []
    manifest["version"] = 5
    event = manifest["events"][0]
    event["character"] = "unclassified"
    event["security_type"] = "common"
    book.create(path, values, manifest)
    book.transact(path, "buy", command("buy", symbol="X", qty=4, price=3, date="2024-11-02"))
    book.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    book.transact(path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-01"))
    book.transact(path, "sell60", command("sell", symbol="X", qty=1, price=3, date="2025-01-01"))
    book.transact(path, "sell61", command("sell", symbol="X", qty=1, price=3, date="2025-01-02"))
    return book


def classified_receipt() -> dict:
    """Add separately dated issuer classification to receipt evidence."""
    item = receipt()
    item["inputs"].update(
        observed_amount=20,
        observed_date="2025-02-01",
        as_of="2025-02-02",
        payment_date="2025-02-02",
        eligible_fraction=0.5,
        character_source="issuer-1",
        character_revision="r1",
        character_available="2025-02-01",
        no_diminished_risk=True,
        complete_holding_history=True,
        distribution_character="ordinary",
    )
    return item


def test_later_character_and_partial_sales_qualify_original_shares(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = setup_qualified(path)
    result = book.transact(path, "receipt", classified_receipt())
    assert result["ric"][0]["qualified_shares"] == 3
    assert result["ric"][0]["lots"] == [{"lot_id": "L000001", "qty": 4, "acquired": "2024-11-02"}]
    assert [sale["qty"] for sale in result["sales"]] == [1, 1]
    assert result["ric"][0]["qualified_income"] == pytest.approx(7.5)
    assert result["ric"][0]["ordinary_income"] == pytest.approx(12.5)
    assert result["assessments"]["2024"] == pytest.approx(4.125)
    assert result["cash"] == pytest.approx(21.875)
    assert book.read(path) == result
    sold = book.transact(
        path, "remaining", command("sell", symbol="X", qty=2, price=3, date="2025-02-03")
    )
    assert sold["sales"][-1]["basis"] == 6
    assert sold["cash"] == pytest.approx(27.875)


@pytest.mark.parametrize(
    "field,value",
    [
        ("eligible_fraction", None),
        ("eligible_fraction", 1.1),
        ("character_source", "unknown"),
        ("character_available", "2025-02-02"),
        ("character_available", "2024-11-14"),
        ("observed_date", "2025-01-09"),
        ("no_diminished_risk", False),
        ("complete_holding_history", False),
        ("distribution_character", "unknown"),
    ],
)
def test_missing_late_or_invalid_classification_fails_atomically(
    tmp_path: object, field: str, value: object
) -> None:
    path = tmp_path / "journal"
    book = setup_qualified(path)
    item = classified_receipt()
    item["inputs"][field] = value
    before = path.read_bytes()
    with pytest.raises(ValueError):
        book.transact(path, "receipt", item)
    assert path.read_bytes() == before


def test_hedged_or_unknown_security_fails_at_creation(tmp_path: object) -> None:
    for field, value in [("security_type", "unknown")]:
        values, manifest = fixture()
        manifest["version"] = 5
        manifest["events"][0].update(character="unclassified", security_type="common")
        manifest["events"][0][field] = value
        with pytest.raises(ValueError):
            JournalClient().create(tmp_path / field, values, manifest)


def test_acquisition_dates_and_window_start_are_counted_per_lot(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = JournalClient()
    values, manifest = fixture()
    manifest["version"] = 5
    manifest["events"][0].update(character="unclassified", security_type="common")
    values.update(cash=6, history_start="2024-09-01", lots=[])
    values["history"] = [
        {"kind": "buy", "symbol": "X", "qty": 1, "price": 3, "date": "2024-10-02"},
        {"kind": "buy", "symbol": "X", "qty": 1, "price": 3, "date": "2024-10-03"},
    ]
    book.create(path, values, manifest)
    book.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    book.transact(path, "sell", command("sell", symbol="X", qty=2, price=3, date="2024-12-02"))
    book.transact(path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-09"))
    item = classified_receipt()
    item["inputs"]["observed_amount"] = 10
    result = book.transact(path, "receipt", item)
    assert result["ric"][0]["qualified_shares"] == 1
    assert result["ric"][0]["qualified_income"] == pytest.approx(2.5)
    assert result["assessments"]["2024"] == pytest.approx(2.175)
    assert result["cash"] == pytest.approx(13.825)


def test_last_window_day_required_for_newest_eligible_share(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = JournalClient()
    values, manifest = fixture()
    values.update(cash=3, lots=[])
    manifest["version"] = 5
    manifest["events"][0].update(character="unclassified", security_type="common")
    book.create(path, values, manifest)
    book.transact(path, "buy", command("buy", symbol="X", qty=1, price=3, date="2024-12-01"))
    book.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    book.transact(path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-09"))
    item = classified_receipt()
    item["inputs"].update(
        observed_amount=5,
        observed_date="2025-01-30",
        character_available="2025-01-30",
        payment_date="2025-01-31",
    )
    before = path.read_bytes()
    with pytest.raises(ValueError):
        book.transact(path, "early", item)
    assert path.read_bytes() == before
    item["inputs"].update(payment_date="2025-02-01")
    result = book.transact(path, "receipt", item)
    assert result["ric"][0]["qualified_shares"] == 1
    assert result["assessments"]["2024"] == pytest.approx(0.975)
    assert result["cash"] == pytest.approx(4.025)


def test_receipt_observation_precedes_later_classification_and_revision(tmp_path: object) -> None:
    from comparison_journal import _load

    path = tmp_path / "journal"
    book = setup_qualified(path)
    item = classified_receipt()
    item["inputs"]["observed_date"] = "2025-01-15"
    result = book.transact(path, "receipt", item)
    assert result["ric"][0]["observed_date"] == "2025-01-15"
    assert result["ric"][0]["character_available"] == "2025-02-01"
    events = _load(path)[1]._journal_opening_book().events
    assert (
        next(e for e in events if e.kind == "ric_receipt").payload["observed_date"] == "2025-01-15"
    )
    assert next(e for e in events if e.kind == "ric_income").date.date().isoformat() == "2025-02-01"
    assert (
        next(e for e in events if e.kind == "tax_adjustment").date.date().isoformat()
        == "2025-02-01"
    )
    assert book.read(path) == result


@pytest.mark.parametrize("known", ["2024-11-14", "2024-12-03"])
def test_v5_manifest_rejects_known_date_outside_declaration_and_ex_date(
    tmp_path: object, known: str
) -> None:
    values, manifest = fixture()
    manifest["version"] = 5
    manifest["events"][0].update(character="unclassified", security_type="common", known_date=known)
    with pytest.raises(ValueError):
        JournalClient().create(tmp_path / "journal", values, manifest)


def test_close_cannot_assess_before_receipt_as_of(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = setup_qualified(path)
    item = classified_receipt()
    item["inputs"]["as_of"] = "2026-02-01"
    book.transact(path, "receipt", item)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        book.transact(
            path, "close2025", command("close_and_fund", year=2025, payment=0, date="2026-02-02")
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize("year", ["2025", 0, 10000, 10**20])
def test_close_rejects_invalid_year_after_receipt(tmp_path: object, year: object) -> None:
    path = tmp_path / "journal"
    book = setup_qualified(path)
    book.transact(path, "receipt", classified_receipt())
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Year must be an integer"):
        book.transact(
            path,
            "invalid-close",
            command("close_and_fund", year=year, payment=0, date="2026-02-02"),
        )
    assert path.read_bytes() == before


def test_fractional_lot_sales_reconcile_with_gross(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = JournalClient()
    values, manifest = fixture()
    values.update(cash=0.9, lots=[])
    manifest["version"] = 5
    manifest["events"][0].update(character="unclassified", security_type="common")
    book.create(path, values, manifest)
    book.transact(path, "buy", command("buy", symbol="X", qty=0.3, price=3, date="2024-11-02"))
    book.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    book.transact(path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-01"))
    book.transact(path, "sale1", command("sell", symbol="X", qty=0.1, price=3, date="2025-01-02"))
    book.transact(path, "sale2", command("sell", symbol="X", qty=0.2, price=3, date="2025-01-03"))
    item = classified_receipt()
    item["inputs"].update(observed_amount=1.5, eligible_fraction=1)
    result = book.transact(path, "receipt", item)
    ric = result["ric"][0]
    assert ric["qualified_income"] == pytest.approx(1.5)
    assert ric["ordinary_income"] >= 0
    assert ric["qualified_income"] + ric["ordinary_income"] == ric["amount"]
    assert book.read(path) == result


def test_material_entitlement_lot_mismatch_is_rejected(tmp_path: object) -> None:
    from comparison_journal import _load
    from journal_ric import settle

    path = tmp_path / "journal"
    setup_qualified(path)
    data, book, _, state = _load(path)
    entitlement = dict(state["ric"][0], shares=4.1)
    item = classified_receipt()["inputs"]
    item["observed_amount"] = 20.5
    before = path.read_bytes()
    with pytest.raises(ValueError):
        settle(book._journal_opening_book(), data["manifest"]["events"][0], entitlement, item)
    assert path.read_bytes() == before


def test_fractional_roundoff_does_not_create_negative_ordinary_income(tmp_path: object) -> None:
    import math

    from comparison_journal import _load
    from journal_ric import settle

    path = tmp_path / "journal"
    book = JournalClient()
    values, manifest = fixture()
    values["lots"][0]["qty"] = 0.3
    manifest["version"] = 5
    manifest["events"][0].update(character="unclassified", security_type="common")
    book.create(path, values, manifest)
    book.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    book.transact(path, "close", command("close_and_fund", year=2024, payment=0, date="2025-01-09"))
    data, replayed, _, state = _load(path)
    entitlement = dict(state["ric"][0], shares=math.nextafter(0.3, 0))
    item = classified_receipt()["inputs"]
    item.update(observed_amount=1.5, eligible_fraction=1)
    result = settle(
        replayed._journal_opening_book(), data["manifest"]["events"][0], entitlement, item
    )
    assert result["ordinary_income"] >= 0
    assert result["qualified_income"] + result["ordinary_income"] == result["amount"]


def test_receipt_revision_waits_for_latest_observation_and_funding(tmp_path: object) -> None:
    from comparison_journal import _load

    path = tmp_path / "journal"
    book = setup_qualified(path)
    item = classified_receipt()
    item["inputs"].update(
        observed_date="2025-02-03",
        character_available="2025-01-15",
        payment_date="2025-02-05",
        as_of="2025-02-05",
        sales=[dict(symbol="X", lot_id="L000001", qty=1, price=3, cost_rate=0, date="2025-02-02")],
    )
    before = path.read_bytes()
    with pytest.raises(ValueError):
        book.transact(path, "early-sale", item)
    assert path.read_bytes() == before
    item["inputs"]["sales"][0]["date"] = "2025-02-04"
    book.transact(path, "receipt", item)
    events = _load(path)[1]._journal_opening_book().events
    assert next(e for e in events if e.kind == "ric_income").date.date().isoformat() == "2025-02-03"


def test_close_assessment_on_receipt_as_of_is_allowed(tmp_path: object) -> None:
    path = tmp_path / "journal"
    book = setup_qualified(path)
    item = classified_receipt()
    item["inputs"]["as_of"] = "2025-12-31"
    book.transact(path, "receipt", item)
    result = book.transact(
        path, "close2025", command("close_and_fund", year=2025, payment=0, date="2026-01-02")
    )
    assert result["assessments"]["2025"] == 0
    assert book.read(path) == result
