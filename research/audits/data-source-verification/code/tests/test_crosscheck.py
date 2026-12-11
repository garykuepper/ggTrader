"""Exercise date-aligned comparisons and historical evidence checks."""

from pathlib import Path

import pandas as pd
import pytest
from crosscheck import DEAD_STOCK_PROBES, compare_series, probe_presence, validate_pit_table

pytestmark = pytest.mark.study


def test_compare_series_finds_first_mismatch_on_shared_dates() -> None:
    ours = pd.Series(
        [5.0, 1.0, 7.0, 8.0],
        index=pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-06", "2020-01-07"]),
    )
    other = pd.Series(
        [2.0, 5.01, 8.5, 10.0],
        index=pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-07", "2020-01-08"]),
    )
    result = compare_series(ours, other, tolerance=0.02)
    assert result["n_shared"] == 3
    assert result["max_abs_diff"] == 1
    assert result["share_within_tol"] == pytest.approx(1 / 3)
    assert result["first_mismatch_date"] == "2020-01-01"


def test_compare_series_rejects_duplicate_dates() -> None:
    duplicate = pd.Series([1.0, 2.0], index=["2020-01-01", "2020-01-01"])
    with pytest.raises(ValueError, match="duplicate"):
        compare_series(duplicate, duplicate, tolerance=0.02)


def test_dead_stock_probe_distinguishes_reused_ticker() -> None:
    probe = next(row for row in DEAD_STOCK_PROBES if row.name == "Washington Mutual")
    assert not probe_presence({"WM": ("Waste Management", "2026-01-02")}, probe)
    assert not probe_presence({"WM": ("Waste Management", "2024-01-02")}, probe)
    assert probe_presence({"WM": ("WASHINGTON MUT INC", "2008-09-25")}, probe)
    assert probe_presence({"WM": ("", "2008-09-25")}, probe)
    assert not probe_presence({"WM": ("", "2018-03-27")}, probe)
    assert len(DEAD_STOCK_PROBES) == 11


def test_pit_table_requires_five_distinct_dated_events() -> None:
    rows = [
        {
            "source_id": "sample",
            "event_date": f"2020-01-0{day}",
            "evidence": f"https://example.com/{day}",
            "matches": "yes",
        }
        for day in range(1, 6)
    ]
    assert validate_pit_table(rows) == []
    assert any("five" in item for item in validate_pit_table([rows[0]] * 5))
    rows[0]["evidence"] = ""
    assert any("evidence" in item for item in validate_pit_table(rows))


def test_french_archive_compares_monthly_table_only(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from held_crosschecks import french_monthly

    archive = tmp_path / "factors.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(
            "factors.csv",
            "CRSP description\n\n,Mkt-RF,SMB,HML,RF\n202401,1,2,3,4\n"
            "202402,5,-99.99,7,8\n\n2024,9,10,11,12\n",
        )

    frame = french_monthly(archive)

    assert frame.index.tolist() == ["2024-01", "2024-02"]
    assert frame.loc["2024-01", "RF"] == 4
    assert pd.isna(frame.loc["2024-02", "SMB"])


def test_vintage_reader_checks_the_release_date_in_the_header(tmp_path: Path) -> None:
    from macro_crosschecks import read_nfci

    path = tmp_path / "vintage.csv"
    path.write_text("observation_date,NFCI_20110525\n2011-05-13,-0.56\n2011-05-20,.\n")

    series = read_nfci(path, "NFCI_20110525")

    assert series.to_dict() == {"2011-05-13": -0.56}
    with pytest.raises(ValueError, match="NFCI_20110524"):
        read_nfci(path, "NFCI_20110524")


def test_gdp_duplicates_distinguish_exact_copies_from_conflicts() -> None:
    from lead_crosschecks import summarize_gdp_rows

    assert summarize_gdp_rows(
        [
            ["one", "2020m1", "3"],
            ["one", "2020m1", "3"],
            ["two", "2020m1", "4"],
            ["two", "2020m1", "5"],
        ]
    ) == {
        "rows": 4,
        "distinct_rows": 3,
        "distinct_keys": 2,
        "exact_repeat_rows": 1,
        "keys_with_conflicting_rows": 1,
    }
