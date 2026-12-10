"""Verify the historical comparison with a recording cursor and held-file fixtures."""

from datetime import date
from pathlib import Path

import pytest

pytestmark = pytest.mark.study


def test_historical_comparison_reports_counts_and_membership_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inventory_comparison
    from inventory import HELD_SOURCE_SPECS, SourceRow

    class Cursor:
        def __init__(self) -> None:
            self.statements: list[tuple[str, tuple[int, ...]]] = []
            self.results = iter([(4, date(1996, 1, 2), date(2026, 12, 4)), (1271,)])

        def __enter__(self) -> "Cursor":
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def execute(self, statement: str, params: tuple[int, ...] = ()) -> None:
            self.statements.append((statement, params))

        def fetchone(self) -> tuple[int, ...] | tuple[int, date, date]:
            return next(self.results)

        def fetchall(self) -> list[tuple[str, int]]:
            return [("kaggle_crsp.daily", 1200), ("public.ohlcv", 1400)]

    class Connection:
        def cursor(self) -> Cursor:
            return cursor

    cursor = Cursor()
    counts = {
        "sp500-membership-vintages": 4,
        "forward-collection": 203_280,
        "sec-load-4": 100,
        "sec-load-5": 200,
    }
    rows = [
        SourceRow(
            spec.source_id,
            "",
            "",
            "",
            "",
            "none",
            "",
            counts.get(spec.source_id, 10),
            "none",
            "",
            "",
            "",
        )
        for spec in HELD_SOURCE_SPECS
    ]
    holdings = tmp_path / "s-and-p-500-holdings-and-weights-spy-2000-2024"
    holdings.mkdir()
    (holdings / "2020.csv").touch()
    (holdings / "README.txt").touch()
    monkeypatch.setattr(inventory_comparison, "EXPLORE", tmp_path)

    result = inventory_comparison.historical_comparison(Connection(), rows)

    assert result["exact_counts"]["sp500-membership-vintages"] == {"previous": 3, "current": 4}
    assert result["exact_counts"]["sp500-latest-vintage-periods"] == {
        "previous": 1269,
        "current": 1271,
    }
    assert result["exact_counts"]["forward-collection"] == {"previous": 0, "current": 203_280}
    assert result["exact_counts"]["sec-loads-4-through-9"]["current"] == 340
    assert result["exact_counts"]["sec-saved-responses"]["current"] == 300
    assert result["exact_counts"]["spy-holdings-files"]["current"] == 1
    assert result["previous_sp500_vintage_end"] == "2026-11-04"
    assert result["latest_sp500_vintage"] == {
        "load_id": 4,
        "start": "1996-01-02",
        "end": "2026-12-04",
    }
    assert result["whole_hypertable_bytes"]["public.ohlcv"] == 1400
    assert len(cursor.statements) == 3
    assert all(statement.startswith("SELECT") for statement, _ in cursor.statements)
    assert cursor.statements[1][1] == (4, 4)
