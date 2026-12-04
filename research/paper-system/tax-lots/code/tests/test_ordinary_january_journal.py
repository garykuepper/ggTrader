"""Check the precommitted synthetic ordinary distribution in the owned journal."""

from pathlib import Path

import pytest
from tests.tax_lot_test_support import JournalClient, command, january_inputs, receipt

pytestmark = pytest.mark.study

SOURCE = "synthetic-ordinary-january-v1"
PAY_DATE = "2025-01-02"


def _ordinary_inputs() -> tuple[dict, dict]:
    """Supply the explicitly synthetic issuer and recognition convention."""
    opening, manifest = january_inputs()
    manifest["version"] = 11
    manifest["events"][0].update(
        id="ordinary-X",
        issuer="synthetic_non_ric_non_reit",
        character="ordinary_on_receipt",
        declaration="2024-11-29",
        known_date="2024-11-29",
        record="2024-12-03",
        source=SOURCE,
        earliest_source=SOURCE,
    )
    return opening, manifest


@pytest.mark.parametrize(
    "version, change",
    [
        (10, {}),
        (11, {"issuer": "RIC"}),
        (11, {"issuer": "REIT"}),
        (11, {"character": "nonqualified"}),
        (11, {"source": "external"}),
        (11, {"known_date": "2024-12-03"}),
    ],
)
def test_ordinary_manifest_rejects_other_issuer_and_recognition_facts(
    tmp_path: Path, version: int, change: dict
) -> None:
    """Reject the new model facts on historical versions and reject unsupported input."""
    path = tmp_path / "journal"
    opening, manifest = _ordinary_inputs()
    manifest["version"] = version
    manifest["events"][0].update(change)
    with pytest.raises(ValueError, match="Unsupported synthetic ordinary|Unsupported RIC"):
        JournalClient().create(path, opening, manifest)
    assert not path.exists()


def test_ordinary_january_receipt_stays_in_receipt_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require chronological receipt, exact posting and replayable atomic updates."""
    path = tmp_path / "journal"
    opening, manifest = _ordinary_inputs()
    journal = JournalClient()
    journal.create(path, opening, manifest)
    entitled = journal.transact(
        path,
        "register",
        command("register_event", id="ordinary-X", revision="r1", date="2024-12-02"),
    )
    assert entitled["ordinary_distribution"][0]["lots"] == [{"lot_id": "L000001", "qty": 1}]
    assert entitled["cash"] == 0
    opened = journal.transact(
        path, "close", command("close_and_fund", year=2024, payment=0, date="2024-12-31")
    )
    assert opened["assessments"] == {"2024": 0}
    assert opened["cash"] == opened["paid"] == 0
    assert opened["remaining_basis"] == 100
    raw = path.read_bytes()
    sale = command("sell", symbol="X", qty=1, price=150, date=PAY_DATE)
    with pytest.raises(ValueError, match="cash date"):
        journal.transact(path, "sell", sale)
    values = receipt()["inputs"] | dict.fromkeys(
        ("actual_date", "observed_date", "payment_date", "as_of"), PAY_DATE
    )
    values.update(id="ordinary-X", source=SOURCE)
    with pytest.raises(ValueError, match="receipt amount"):
        journal.transact(path, "receipt", command("receipt", **(values | {"observed_amount": 11})))
    valid_receipt = command("receipt", **values)
    with pytest.raises(ValueError, match="head"):
        journal.module.transact(path, "receipt", valid_receipt, "0" * 64)

    def fail_replace(source_path: Path, destination: Path) -> None:
        raise OSError("before replacement")

    with monkeypatch.context() as patch:
        patch.setattr(journal.os, "replace", fail_replace)
        with pytest.raises(OSError, match="before replacement"):
            journal.transact(path, "receipt", valid_receipt)
    assert path.read_bytes() == raw
    assert journal.read(path) == opened
    paid = journal.transact(path, "receipt", valid_receipt)
    assert paid["cash"] == 10
    assert paid["paid"] == 0
    assert paid["assessments"] == {"2024": 0}
    raw = path.read_bytes()
    with pytest.raises(ValueError, match="duplicate"):
        journal.transact(path, "duplicate", valid_receipt)
    assert path.read_bytes() == raw
    sold = journal.transact(path, "sell", sale)
    assert sold["cash"] == 160
    assert sold["remaining_basis"] == 0
    assert [
        (item["lot_id"], item["basis"], item["term"], item["gain"]) for item in sold["sales"]
    ] == [("L000001", 100, "ST", 50)]
    closed = journal.transact(
        path,
        "terminal",
        command(
            "terminal_liquidate", date="2025-12-31", prices={}, source=SOURCE, price_kind="raw"
        ),
    )
    assert closed["cash"] == pytest.approx(145.60)
    assert closed["paid"] == pytest.approx(14.40)
    assert closed["remaining_basis"] == 0
    assert closed["assessments"] == {"2024": 0, "2025": pytest.approx(14.40)}
    assert journal.read(path) == closed
    _, book, _, _ = journal._load(path)
    postings = [
        event
        for event in book.events
        if event.kind in {"ordinary_receipt", "ordinary_income", "sell"}
    ]
    assert [event.kind for event in postings] == ["ordinary_receipt", "ordinary_income", "sell"]
    assert [event.date.date().isoformat() for event in postings] == [PAY_DATE] * 3
    assert [event.payload["amount"] for event in postings[:2]] == [10, 10]
    assert postings[1].payload["recognition_date"][:10] == PAY_DATE
