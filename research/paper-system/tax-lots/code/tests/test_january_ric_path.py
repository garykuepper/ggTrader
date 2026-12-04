"""Run the precommitted January dividend and sale through the owned journal."""

from pathlib import Path

import pytest
from journal_client import JournalClient
from test_comparison_journal import command, opening
from test_journaled_ric_settlement import fixture, receipt

pytestmark = pytest.mark.study


def _inputs() -> tuple[dict, dict]:
    """Provide new synthetic issuer facts without amending the old hand case."""
    values = opening()
    values["cash"] = 0
    values["lots"][0]["basis_per_share"] = 100
    _, manifest = fixture()
    manifest["version"] = 6
    manifest["events"][0].update(
        earliest_cash_date="2025-01-02", scheduled="2025-01-02", cents_per_share=1000
    )
    return values, manifest


def test_january_receipt_precedes_same_day_owned_sale(tmp_path: Path) -> None:
    """Book January cash and the prior-year RIC tax before the January sale."""
    path = tmp_path / "journal"
    journal = JournalClient()
    journal.create(path, *_inputs())
    journal.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    close = journal.transact(
        path, "close-2024", command("close_and_fund", year=2024, payment=0, date="2024-12-31")
    )
    assert (close["cash"], close["assessments"]) == (0, {"2024": 0})
    original = path.read_bytes()
    sale = command("sell", symbol="X", qty=1, price=150, date="2025-01-02")
    with pytest.raises(ValueError, match="cash"):
        journal.transact(path, "premature-sale", sale)
    valid = receipt()["inputs"] | dict.fromkeys(
        ("actual_date", "observed_date", "payment_date", "as_of"), "2025-01-02"
    )
    for invalid in (
        valid | {"observed_date": "2025-01-03"},
        valid | {"sales": [sale["inputs"]]},
        {key: value for key, value in valid.items() if key != "source"},
    ):
        with pytest.raises(ValueError, match="receipt"):
            journal.transact(path, "invalid-receipt", command("receipt", **invalid))
        assert path.read_bytes() == original
        assert journal.read(path) == close
    paid = journal.transact(path, "receipt", command("receipt", **valid))
    assert paid["cash"] == pytest.approx(7.60)
    assert paid["assessments"] == {"2024": pytest.approx(2.40)}
    assert paid["ric"][0]["actual_date"] == paid["ric"][0]["observed_date"] == "2025-01-02"
    with pytest.raises(ValueError, match="flat"):
        journal.transact(
            path, "premature-terminal", command("terminal_liquidate", date="2025-12-31")
        )
    assert journal.read(path) == paid
    sold = journal.transact(path, "january-sale", sale)
    assert sold["cash"] == pytest.approx(157.60)
    before_alternate_close = path.read_bytes()
    with pytest.raises(ValueError, match="requires terminal liquidation"):
        journal.transact(
            path,
            "alternate-close",
            command("close_and_fund", year=2025, payment=12, date="2026-01-02"),
        )
    assert path.read_bytes() == before_alternate_close
    realization = sold["sales"][-1]
    assert (realization["lot_id"], realization["qty"], realization["basis"]) == ("L000001", 1, 100)
    assert (realization["term"], realization["gain"]) == ("ST", 50)
    with pytest.raises(ValueError):
        journal.transact(path, "oversell", sale)
    closed = journal.transact(path, "close-2025", command("terminal_liquidate", date="2025-12-31"))
    assert closed["cash"] == pytest.approx(145.60)
    assert closed["assessments"] == {"2024": pytest.approx(2.40), "2025": 12}
    assert closed["paid"] == pytest.approx(14.40)
    assert journal.read(path) == closed
    _, book, _, _ = journal._load(path)
    events = book.events
    cash_event = next(event for event in events if event.kind == "ric_receipt")
    tax_event = next(event for event in events if event.kind == "ric_income")
    sale_event = next(event for event in events if event.kind == "sell")
    adjustment = next(event for event in events if event.kind == "tax_adjustment")
    payment = next(event for event in events if event.kind == "tax_payment")
    assert cash_event.seq < tax_event.seq < adjustment.seq < payment.seq < sale_event.seq
    assert cash_event.date == tax_event.date == adjustment.date == payment.date == sale_event.date
    assert tax_event.payload["recognition_date"] == "2024-12-31T00:00:00"
    with pytest.raises(ValueError, match="sealed"):
        journal.transact(path, "after-terminal", command("interest", amount=1, date="2026-01-02"))
    assert journal.read(path) == closed


def test_january_manifest_rejects_other_issuers(tmp_path: Path) -> None:
    """The same-day settlement contract is reserved for this RIC path."""
    values, manifest = _inputs()
    manifest["events"][0]["issuer"] = "REIT"
    path = tmp_path / "journal"
    with pytest.raises(ValueError, match="issuer"):
        JournalClient().create(path, values, manifest)
    assert not path.exists()
