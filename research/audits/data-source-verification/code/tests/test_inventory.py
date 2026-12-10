"""Check the inventory against the source list and the previous audit data."""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from ggTrader.utils.study import repo_root

pytestmark = pytest.mark.study
SUMMARY = repo_root(__file__) / "research/audits/free-data-lead-audit/_summary.json"


def test_candidate_rows_cover_25_audit_leads() -> None:
    from inventory import candidate_rows

    rows = candidate_rows(SUMMARY)

    assert len(rows) == len({row.source_id for row in rows}) == 25
    assert {row.status for row in rows} == {"candidate"}


def test_every_row_has_public_date_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    import inventory
    from table_profile import TableProfile

    profile = TableProfile(1, ("date",), "date", "2020-01-01", "2020-01-01", None, 0)

    def stub_profile(*args: Any, **kwargs: Any) -> TableProfile:
        return profile

    monkeypatch.setattr(inventory, "_measure", stub_profile)
    rows = inventory.build_inventory(None, SUMMARY)

    assert len(rows) == len(inventory.HELD_SOURCE_SPECS) + 25
    assert all(row.public_date_column.strip() for row in rows)
    assert all("public-date" in row.note for row in rows if row.public_date_column == "none")


def test_held_specs_cover_spec_list() -> None:
    from inventory import HELD_SOURCE_SPECS

    required = {
        "crsp-daily",
        "mcgill",
        "yahoo-daily",
        "frozen-yahoo",
        "spy-1993-99",
        "sec-load-4",
        "sec-load-5",
        "sec-load-6",
        "sec-load-7",
        "sec-load-8",
        "sec-load-9",
        "sec-load-11",
        "spread",
        "osap-predictors",
        "sp500-membership",
        "forward-collection",
        "gu-kelly-xiu",
        "insider-trades",
        "sec-company-facts",
        "spy-holdings",
        "sp500-membership-features",
        "quandl-wiki",
        "stooq",
        "arandkei",
        "finzdata",
        "fama-french",
        "shiller",
        "alpaca-spy-minute-bars",
        "alpaca-sip",
        "massive",
        "state-street",
        "proshares",
    }
    ids = [spec.source_id for spec in HELD_SOURCE_SPECS]

    assert required <= set(ids)
    assert len(ids) == len(set(ids))


def test_csv_contains_every_source_row(tmp_path: Path) -> None:
    import csv

    from inventory import candidate_rows, write_inventory_csv

    path = tmp_path / "inventory.csv"
    rows = candidate_rows(SUMMARY)
    write_inventory_csv(rows, path)

    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    assert [row["source_id"] for row in written] == [row.source_id for row in rows]
    assert all(row["public_date_column"] for row in written)


def test_inventory_resume_reuses_only_held_file_measurements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inventory
    from table_profile import TableProfile

    profile = TableProfile(1, ("date",), "date", "2020-01-01", "2020-01-01", None, 0)

    def measure(*args: Any) -> TableProfile:
        return profile

    monkeypatch.setattr(inventory, "_measure", measure)
    original = {row.source_id: row for row in inventory.build_inventory(None, SUMMARY)}
    saved = {
        source_id: dataclasses.replace(original[source_id], rows=5)
        for source_id in ("crsp-daily", "stooq")
    }

    rows = {row.source_id: row for row in inventory._iter_inventory(None, SUMMARY, cached=saved)}

    assert rows["crsp-daily"].rows == 1
    assert rows["stooq"] == saved["stooq"]
