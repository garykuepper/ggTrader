"""Tests for the retained-source comparisons."""

import csv
from pathlib import Path

import pytest
from small_fixes import compare_exits, scan_stooq

pytestmark = pytest.mark.study


def test_stooq_uses_minimum_date_and_preserves_reused_ids(tmp_path: Path) -> None:
    """Count files by their earliest valid date, retaining duplicate identifiers."""
    for folder, rows in [("one", "20050301\n18710101\n"), ("two", "20040202\n")]:
        path = tmp_path / folder / "abc.txt"
        path.parent.mkdir()
        path.write_text("<TICKER>,<DATE>\n" + "".join(f"ABC,{x}\n" for x in rows.splitlines()))
    result = scan_stooq(tmp_path)
    assert result["before_2005_02_25"] == 2
    assert result["ambiguous_ids"]["ABC"] == 2
    assert result["earliest_date"] == "1871-01-01"


def test_exit_comparison_keeps_ticker_matches_unconfirmed(tmp_path: Path) -> None:
    """Show signed gaps without claiming that matching tickers identify a company."""
    arandkei = tmp_path / "ABC_selected.csv"
    arandkei.write_text("TICKER,DATE\nABC,20010101\nABC,bad\nABC,20010105\n")
    history = tmp_path / "history.csv"
    with history.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["ticker", "last_trading_date"], ["ABC", "2001-01-03"]])
    result = compare_exits([arandkei], history)
    assert result["invalid_dates"] == 1
    assert result["candidates"][0]["gap_days"] == 2
    assert result["candidates"][0]["identity_confirmed"] is False


def test_wiki_last_date_is_only_a_ticker_candidate(tmp_path: Path) -> None:
    """Keep an archive's last quote separate from a verified exit."""
    from small_fixes import wiki_candidates

    path = tmp_path / "wiki.csv"
    path.write_text("ticker,date,close\nABC,2010-01-02,1\nABC,2010-01-01,2\n")
    rows = wiki_candidates({"ABC": "2010-01-05"}, path)
    assert rows[0]["gap_days"] == 3
    assert rows[0]["identity_confirmed"] is False


def test_mismatched_ticker_excludes_incomplete_exit(tmp_path: Path) -> None:
    """A file with conflicting tickers cannot establish its final price date."""
    path = tmp_path / "ABC_prices.csv"
    path.write_text("TICKER,DATE\nABC,20100101\n0,20100102\n")
    history = tmp_path / "history.csv"
    history.write_text("ticker,last_trading_date\nABC,2010-01-01\n")
    result = compare_exits([path], history)
    assert result["selected"] == {}
    assert result["excluded_incomplete_tickers"] == ["ABC"]
    assert result["candidates"] == []


def test_csv_fingerprint_counts_quoted_multiline_records(tmp_path: Path) -> None:
    """A quoted newline does not count as another data record."""
    from small_fixes import csv_fingerprint

    path = tmp_path / "quotes.csv"
    path.write_text('name,value\n"two\nlines",1\nlast,2\n')
    result = csv_fingerprint(path)
    assert result["columns"] == ["name", "value"]
    assert result["rows"] == 2
    assert len(result["sha256"]) == 64


def test_csv_first_differences_includes_missing_rows(tmp_path: Path) -> None:
    """Identify mismatched and missing records with one-based row numbers."""
    from small_fixes import first_csv_differences

    left = tmp_path / "left.csv"
    right = tmp_path / "right.csv"
    left.write_text("a,b\n1,2\n3,4\n")
    right.write_text("a,b\n1,7\n")
    result = first_csv_differences(left, right, 5)
    assert result == [
        {"row": 2, "held": ["1", "2"], "publisher": ["1", "7"]},
        {"row": 3, "held": ["3", "4"], "publisher": None},
    ]


def test_csv_fingerprint_counts_unterminated_last_line(tmp_path: Path) -> None:
    """Count the final data record when there is no trailing newline."""
    from small_fixes import csv_fingerprint

    path = tmp_path / "prices.csv"
    path.write_text("symbol,price\nABC,1\nDEF,2")
    result = csv_fingerprint(path)
    assert result["rows"] == 2
    assert result["quoted_fields"] is False
