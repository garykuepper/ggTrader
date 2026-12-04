"""Exercise January settlement and mixed-term liquidation on the same journal."""

from pathlib import Path

import pytest
from tax_lots import InsufficientCash
from tests.tax_lot_test_support import JournalClient, command, january_inputs, receipt

pytestmark = pytest.mark.study


def _open(path: Path, version: int = 7) -> JournalClient:
    """Start the selected version with the old Y lot and original January dividend."""
    values, manifest = january_inputs()
    manifest["version"] = version
    values["lots"].append(
        values["lots"][0]
        | dict(symbol="Y", acquired="2023-01-02", purchased="2023-01-02", purchase_id="Y")
    )
    journal = JournalClient()
    journal.create(path, values, manifest)
    journal.transact(
        path, "register", command("register_event", id="ric-X", revision="r1", date="2024-12-02")
    )
    journal.transact(
        path, "close-2024", command("close_and_fund", year=2024, payment=0, date="2024-12-31")
    )
    return journal


def _january(journal: JournalClient, path: Path) -> dict:
    """Settle the receipt, sell X and buy the short-term Y lot."""
    paid = journal.transact(
        path,
        "receipt",
        command(
            "receipt",
            **(
                receipt()["inputs"]
                | dict.fromkeys(
                    ("actual_date", "observed_date", "payment_date", "as_of"), "2025-01-02"
                )
            ),
        ),
    )
    assert paid["assessments"] == {"2024": pytest.approx(2.40)}
    assert paid["cash"] == pytest.approx(7.60)
    journal.transact(
        path, "sell-X", command("sell", symbol="X", qty=1, price=150, date="2025-01-02")
    )
    return journal.transact(
        path, "buy-Y", command("buy", symbol="Y", qty=1, price=100, date="2025-01-02")
    )


def test_mixed_term_terminal_preserves_lot_dates_and_tax(tmp_path: Path) -> None:
    """The January dividend and open-lot terminal proceeds reconcile after replay."""
    path = tmp_path / "journal"
    journal = _open(path)
    marks = dict(date="2025-12-31", prices={"Y": 150}, source="hand-case", price_kind="raw")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="cash"):
        journal.transact(path, "unsettled", command("terminal_liquidate", **marks))
    assert path.read_bytes() == original

    opened = _january(journal, path)
    assert opened["cash"] == pytest.approx(57.60)
    assert opened["remaining_basis"] == 200
    original = path.read_bytes()
    for change, error in (
        ({"source": "unknown"}, "source"),
        ({"price_kind": "adjusted"}, "raw"),
        ({"prices": {}}, "prices"),
        ({"prices": {"X": 150, "Y": 150}}, "prices"),
        ({"prices": {"Y": True}}, "prices"),
        ({"prices": {"Y": 90}}, "Loss"),
        ({"date": "2025-12-30"}, "year-end"),
        ({"date": "2025-01-01"}, "predates"),
    ):
        with pytest.raises(ValueError, match=error):
            journal.transact(path, "invalid", command("terminal_liquidate", **(marks | change)))
        assert path.read_bytes() == original
        assert journal.read(path) == opened
    valid = command("terminal_liquidate", **marks)
    with pytest.raises(ValueError, match="head"):
        journal.module.transact(path, "terminal", valid, "0" * 64)
    assert path.read_bytes() == original
    closed = journal.transact(path, "terminal", valid)
    assert closed["cash"] == pytest.approx(326.10)
    assert closed["assessments"] == {"2024": pytest.approx(2.40), "2025": 31.50}
    assert closed["paid"] == pytest.approx(33.90)
    assert closed["remaining_basis"] == 0
    x_sale, *terminal_sales = closed["sales"]
    assert (x_sale["symbol"], x_sale["term"], x_sale["gain"]) == ("X", "ST", 50)
    assert [
        (sale["symbol"], sale["qty"], sale["basis"], sale["term"], sale["gain"])
        for sale in terminal_sales
    ] == [("Y", 1, 100, "LT", 50), ("Y", 1, 100, "ST", 50)]
    assert len({sale["lot_id"] for sale in closed["sales"]}) == 3
    assert journal.read(path) == closed
    with pytest.raises(ValueError, match="sealed"):
        journal.transact(path, "after-close", command("interest", amount=1, date="2025-12-31"))
    assert journal.read(path) == closed


@pytest.mark.parametrize("version", [7, 10])
def test_insolvent_mixed_term_terminal_rolls_back_and_retries(tmp_path: Path, version: int) -> None:
    """A staged terminal tax payment failure leaves the head retryable."""
    path = tmp_path / "journal"
    journal = _open(path, version=version)
    _january(journal, path)
    journal.transact(path, "interest", command("interest", amount=100, date="2025-12-30"))
    opened = journal.transact(
        path, "buy-Z", command("buy", symbol="Z", qty=1, price=157.60, date="2025-12-30")
    )
    assert opened["cash"] == 0
    assert opened["remaining_basis"] == pytest.approx(357.60)
    original = path.read_bytes()
    marks = dict(date="2025-12-31", source="hand-case", price_kind="raw")
    with pytest.raises(InsufficientCash, match="payment exceeds book cash"):
        journal.transact(
            path, "terminal", command("terminal_liquidate", **marks, prices={"Y": 0, "Z": 0})
        )
    assert path.read_bytes() == original
    assert journal.read(path) == opened
    retry = journal.transact(
        path, "terminal", command("terminal_liquidate", **marks, prices={"Y": 150, "Z": 157.60})
    )
    assert retry["cash"] == pytest.approx(402.10)
    assert retry["assessments"] == {"2024": pytest.approx(2.40), "2025": 55.50}
    assert retry["remaining_basis"] == 0
    assert journal.read(path) == retry


def test_terminal_losses_offset_gains_and_replay(tmp_path: Path) -> None:
    """Realize mixed-term losses only on the sealed owned path."""
    path = tmp_path / "journal"
    journal = _open(path, version=10)
    _january(journal, path)
    terminal = command(
        "terminal_liquidate",
        date="2025-12-31",
        prices={"Y": 90},
        source="hand-case",
        price_kind="raw",
    )
    closed = journal.transact(path, "terminal", terminal)
    assert closed["assessments"] == {"2024": pytest.approx(2.40), "2025": pytest.approx(7.20)}
    assert closed["cash"] == pytest.approx(230.40)
    assert closed["paid"] == pytest.approx(9.60)
    assert closed["remaining_basis"] == 0
    assert [(sale["term"], sale["gain"]) for sale in closed["sales"]] == [
        ("ST", 50),
        ("LT", -10),
        ("ST", -10),
    ]
    assert journal.read(path) == closed
    with pytest.raises(ValueError, match="sealed"):
        journal.transact(
            path, "replacement", command("buy", symbol="Y", qty=1, price=90, date="2025-12-31")
        )


@pytest.mark.parametrize("version", [9, 10])
def test_terminal_loss_with_recent_replacement_rolls_back(tmp_path: Path, version: int) -> None:
    """Fail closed for a recent purchase or a manifest with no terminal loss policy."""
    path = tmp_path / "journal"
    journal = _open(path, version=version)
    before = _january(journal, path)
    if version == 10:
        before = journal.transact(
            path, "recent-Y", command("buy", symbol="Y", qty=1, price=50, date="2025-12-01")
        )
        assert before["cash"] == pytest.approx(7.60)
        assert before["remaining_basis"] == 250
        assert before["paid"] == pytest.approx(2.40)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="recent purchase" if version == 10 else "Loss"):
        journal.transact(
            path,
            "terminal",
            command(
                "terminal_liquidate",
                date="2025-12-31",
                prices={"Y": 90},
                source="hand-case",
                price_kind="raw",
            ),
        )
    assert path.read_bytes() == original
    assert journal.read(path) == before
