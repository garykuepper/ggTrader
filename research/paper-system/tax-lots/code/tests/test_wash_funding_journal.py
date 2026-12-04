"""Check pre-window wash and a funded annual close in one owned journal."""

import json
from pathlib import Path

import pytest
from journal_client import JournalClient
from tax_lots import InsufficientCash
from test_comparison_journal import command
from test_january_ric_path import _inputs
from test_journaled_ric_settlement import receipt

pytestmark = pytest.mark.study


def _opening(qty: float = 1, version: int = 8) -> tuple[dict, dict]:
    """Supply synthetic lots and an evidenced January receipt schedule."""
    values, manifest = _inputs()
    manifest["version"] = version
    values["cash"] = 80
    old = values["lots"][0]
    values["lots"].append(old | dict(symbol="Y", purchase_id="Y", purchase_order=2))
    old.update(acquired="2024-01-02", purchased="2024-01-02")
    values["history"] = [dict(kind="buy", symbol="X", qty=qty, price=80, date="2024-10-20")]
    return values, manifest


def test_fractional_fully_matched_wash_is_accepted(tmp_path: Path) -> None:
    """Keep the fractional adjustment visible and exclude its residue from tax."""
    values, manifest = _opening(qty=0.1, version=9)
    values["cash"] = 0.2
    values["lots"][0].update(qty=0.1, basis_per_share=2)
    values["history"][0]["price"] = 2
    journal, path = JournalClient(), tmp_path / "journal"
    journal.create(path, values, manifest)
    result = journal.transact(
        path, "wash", command("sell", symbol="X", qty=0.1, price=1, date="2024-11-05")
    )
    assert result["wash_adjustments"][0]["disallowed"] == 0.10000000000000002
    assert result["sales"][0]["gain"] == -0.1
    assert result["wash_adjustments"][0]["basis_per_share"] == 3
    journal.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    closed = journal.transact(
        path, "close", command("close_and_fund", year=2024, payment=0, date="2024-12-31")
    )
    assert closed["assessments"] == {"2024": 0}
    assert closed["paid"] == 0
    evidence = receipt()["inputs"] | dict.fromkeys(
        ("actual_date", "observed_date", "payment_date", "as_of"), "2025-01-02"
    )
    evidence["observed_amount"] = 1
    settled = journal.transact(path, "receipt", command("receipt", **evidence))
    assert settled["assessments"] == {"2024": 0.24}
    assert settled["paid"] == 0.24
    assert settled["cash"] == pytest.approx(0.86)
    assert settled["wash_adjustments"] == result["wash_adjustments"]
    assert journal.read(path) == settled


def test_fractional_wash_distributes_residual_across_replacement_lots(tmp_path: Path) -> None:
    """Handle fractional replacement quantities whose subtraction leaves one float step."""
    values, manifest = _opening(qty=0.1, version=9)
    values["cash"] = 0.8
    values["lots"][0].update(qty=0.4, basis_per_share=2)
    values["history"][0]["price"] = 2
    values["history"].append(dict(kind="buy", symbol="X", qty=0.3, price=2, date="2024-10-21"))
    journal, path = JournalClient(), tmp_path / "journal"
    journal.create(path, values, manifest)
    washed = journal.transact(
        path, "wash", command("sell", symbol="X", qty=0.4, price=1, date="2024-11-05")
    )
    adjustments = washed["wash_adjustments"]
    assert [item["qty"] for item in adjustments] == [0.1, 0.3]
    assert sum(item["disallowed"] for item in adjustments) == pytest.approx(0.4)
    assert [item["basis_per_share"] for item in adjustments] == pytest.approx([3, 3])
    assert journal.read(path) == washed


def test_fractional_wash_keeps_v8_loss_rejection(tmp_path: Path) -> None:
    """Keep the historical policy for existing v8 journals."""
    values, manifest = _opening(qty=0.1, version=8)
    values["cash"] = 0.2
    values["lots"][0].update(qty=0.1, basis_per_share=2)
    values["history"][0]["price"] = 2
    journal, path = JournalClient(), tmp_path / "journal"
    opened = journal.create(path, values, manifest)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Loss"):
        journal.transact(
            path, "wash", command("sell", symbol="X", qty=0.1, price=1, date="2024-11-05")
        )
    assert path.read_bytes() == original
    assert journal.read(path) == opened


def test_pinned_v8_journal_replays(tmp_path: Path) -> None:
    """Read the committed whole-share history against its recorded terminal head."""
    audit = Path(__file__).resolve().parents[4] / "audits" / "b5-c8-accounting" / "evidence"
    evidence = json.loads((audit / "_wash_funding_journal_results.json").read_text())
    data = evidence["journal"]
    path = tmp_path / "journal"
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    terminal = data["transactions"][-1]
    expected = terminal["result"] | {"head": terminal["hash"]}
    assert JournalClient().module.read(path, terminal["hash"]) == expected
    assert path.read_bytes() == original


@pytest.mark.parametrize("version", [8, 9])
def test_wash_funding_receipt_and_terminal_replay(tmp_path: Path, version: int) -> None:
    """Keep replacement basis and funding gains in their correct tax years."""
    journal, path = JournalClient(), tmp_path / "journal"
    journal.create(path, *_opening(version=version))
    washed = journal.transact(
        path, "wash", command("sell", symbol="X", qty=1, price=70, date="2024-11-05")
    )
    assert (washed["cash"], washed["remaining_basis"]) == (70, 210)
    assert washed["wash_adjustments"] == [
        dict(
            date="2024-11-05",
            ref_seq=washed["sales"][0]["seq"],
            sold_lot_id="L000001",
            replacement_lot_id="L000003",
            qty=1,
            disallowed=30,
            acquired="2023-12-17",
            basis_per_share=110,
        )
    ]
    journal.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    journal.transact(path, "income", command("interest", amount=100, date="2024-12-03"))
    invested = journal.transact(
        path, "buy-Z", command("buy", symbol="Z", qty=1, price=170, date="2024-12-03")
    )
    assert invested["cash"] == 0
    sale = dict(symbol="Y", qty=1, price=150, cost_rate=0.10, date="2025-01-01")
    funding = dict(year=2024, payment=24, date="2025-01-01", sales=[sale], max_sales=1)
    original = path.read_bytes()
    with pytest.raises(InsufficientCash, match="payment exceeds book cash"):
        journal.transact(
            path, "fund", command("close_and_fund", **(funding | {"sales": [sale | {"price": 20}]}))
        )
    assert path.read_bytes() == original
    assert journal.read(path) == invested
    with pytest.raises(ValueError, match="cash"):
        journal.transact(
            path, "fund", command("close_and_fund", **(funding | {"date": "2025-01-02"}))
        )
    assert path.read_bytes() == original
    for update, reason in (
        ({"payment": 25}, "exceeds assessed unpaid tax"),
        ({"max_sales": 0}, "sale limit"),
        ({"sales": [sale | {"price": 80}]}, "Loss"),
    ):
        with pytest.raises(ValueError, match=reason):
            journal.transact(path, "fund", command("close_and_fund", **(funding | update)))
        assert path.read_bytes() == original
        assert journal.read(path) == invested
    funded = journal.transact(path, "fund", command("close_and_fund", **funding))
    assert (funded["cash"], funded["remaining_basis"]) == (111, 280)
    assert funded["assessments"] == {"2024": 24}
    assert [(e["kind"], e["date"]) for e in funded["tax_timeline"]] == [
        ("tax_assessment", "2024-12-31"),
        ("funding_sale", "2025-01-01"),
        ("tax_payment", "2025-01-01"),
    ]
    assessment, funding_sale, payment = funded["tax_timeline"]
    assert assessment["seq"] < funding_sale["seq"] < funded["sales"][-1]["seq"] < payment["seq"]
    assert funded["sales"][-1]["lot_id"] == "L000002"
    assert funded["sales"][-1]["gain"] == 35
    observed = receipt()["inputs"] | dict.fromkeys(
        ("actual_date", "observed_date", "payment_date", "as_of"), "2025-01-02"
    )
    settled = journal.transact(path, "receipt", command("receipt", **observed))
    assert settled["cash"] == pytest.approx(118.60)
    assert settled["assessments"] == {"2024": pytest.approx(26.40)}
    closed = journal.transact(
        path,
        "terminal",
        command(
            "terminal_liquidate",
            date="2025-12-31",
            prices={"X": 120, "Z": 170},
            source="hand-case",
            price_kind="raw",
        ),
    )
    assert closed["remaining_basis"] == 0
    assert closed["cash"] == pytest.approx(398.70)
    assert closed["assessments"] == {"2024": pytest.approx(26.40), "2025": pytest.approx(9.90)}
    assert closed["paid"] == pytest.approx(36.30)
    assert [(e["symbol"], e["basis"], e["gain"], e["term"]) for e in closed["sales"]] == [
        ("X", 100, -30, "ST"),
        ("Y", 100, 35, "ST"),
        ("X", 110, 10, "LT"),
        ("Z", 170, 0, "LT"),
    ]
    assert journal.read(path) == closed


@pytest.mark.parametrize(("qty", "version"), [(0.5, 9), (0.5, 8), (1, 7)])
def test_rejected_loss_keeps_bytes_and_head(tmp_path: Path, qty: float, version: int) -> None:
    """Reject unmatched losses and prevent v8 capability from leaking into v7."""
    journal, path = JournalClient(), tmp_path / "journal"
    opened = journal.create(path, *_opening(qty, version))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="[Ll]oss"):
        journal.transact(
            path, "wash", command("sell", symbol="X", qty=1, price=70, date="2024-11-05")
        )
    assert path.read_bytes() == original
    assert journal.read(path) == opened


def test_unknown_manifest_version_fails_closed(tmp_path: Path) -> None:
    """Reject an unsupported manifest before writing a journal."""
    journal, path = JournalClient(), tmp_path / "journal"
    with pytest.raises(ValueError, match="Unsupported manifest"):
        journal.create(path, *_opening(version=10))
    assert not path.exists()


def test_opening_loss_history_fails_closed(tmp_path: Path) -> None:
    """Require the wash sale itself to be observed in the comparison window."""
    journal, path = JournalClient(), tmp_path / "journal"
    values, manifest = _opening()
    values["history"].append(dict(kind="sell", symbol="X", qty=1, price=70, date="2024-10-25"))
    with pytest.raises(ValueError, match="Opening loss"):
        journal.create(path, values, manifest)
    assert not path.exists()
