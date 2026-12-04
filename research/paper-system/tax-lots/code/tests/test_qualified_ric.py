"""Exercise precommitted synthetic RIC qualification through the journal."""

import pytest
from journal_client import JournalClient
from test_comparison_journal import command
from test_journaled_ric_settlement import fixture, receipt

pytestmark = pytest.mark.study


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
        ("observed_date", "2025-01-30"),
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
        observed_amount=5, observed_date="2025-01-30", character_available="2025-01-30"
    )
    before = path.read_bytes()
    with pytest.raises(ValueError):
        book.transact(path, "early", item)
    assert path.read_bytes() == before
    item["inputs"].update(observed_date="2025-01-31", character_available="2025-01-31")
    result = book.transact(path, "receipt", item)
    assert result["ric"][0]["qualified_shares"] == 1
    assert result["assessments"]["2024"] == pytest.approx(0.975)
    assert result["cash"] == pytest.approx(4.025)
