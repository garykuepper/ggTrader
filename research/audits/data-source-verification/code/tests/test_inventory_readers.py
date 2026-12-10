"""Exercise the audit's file formats with small offline inputs."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import xlrd

pytestmark = pytest.mark.study


def test_french_reads_return_sections_and_counts_bad_dates(tmp_path: Path) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    path = tmp_path / "french.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "factors.csv",
            "Description, with metadata\n\n,Market,Size\n202002,1,2\n,3,4\n"
            "bad,5,6\n\n,Annual\n2019,7\n\nCopyright, text\n",
        )

    profile = measure(None, Input(path, "period", reader="french"), tmp_path)

    assert profile is not None
    assert profile.columns == ("period", "Market", "Size", "Annual")
    assert profile.rows == 4
    assert (profile.date_min, profile.date_max) == ("2019-01-01", "2020-02-01")
    assert profile.unparseable_dates == 2


def test_shiller_reads_data_rows_and_releases_workbook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    class Sheet:
        values = [
            *([[""]] * 7),
            ["Date", "Price"],
            [2020.01, 100],
            ["bad", 101],
            ["", 102],
            [2020.10, 103],
            ["", "Footer text"],
        ]
        nrows = len(values)

        def row_values(self, index: int) -> list[str | float]:
            return self.values[index]

    class Workbook:
        released = False

        def sheet_by_name(self, name: str) -> Sheet:
            assert name == "Data"
            return Sheet()

        def release_resources(self) -> None:
            self.released = True

    path = tmp_path / "shiller.xls"
    path.touch()
    workbook = Workbook()

    def open_workbook(filename: Path, *, on_demand: bool) -> Workbook:
        assert filename == path
        assert on_demand
        return workbook

    monkeypatch.setattr(xlrd, "open_workbook", open_workbook)
    profile = measure(None, Input(path, "Date", reader="shiller"), tmp_path)

    assert workbook.released
    assert profile is not None
    assert profile.columns == ("Date", "Price")
    assert profile.rows == 4
    assert (profile.date_min, profile.date_max) == ("2020-01-01", "2020-10-01")
    assert profile.unparseable_dates == 2


def test_distributions_reads_shared_strings_and_missing_dates(tmp_path: Path) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    path = tmp_path / "distribution.xlsx"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{ns}"><si><t>TICKER</t></si><si><t>EX-DATE</t></si>'
            "<si><t>SPY</t></si><si><t>01/02/2020</t></si></sst>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{ns}"><sheetData>'
            '<row><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row><c r="A2" t="s"><v>2</v></c><c r="B2" t="s"><v>3</v></c></row>'
            '<row><c r="A3" t="s"><v>2</v></c></row>'
            '<row><c r="B4" t="s"><v>3</v></c></row></sheetData></worksheet>',
        )

    profile = measure(None, Input(path, "EX-DATE", reader="distributions"), tmp_path)

    assert profile is not None
    assert profile.columns == ("TICKER", "EX-DATE")
    assert profile.rows == 2
    assert (profile.date_min, profile.date_max) == ("2020-01-02", "2020-01-02")
    assert profile.unparseable_dates == 1


def test_holdings_reader_uses_filename_year(tmp_path: Path) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    (tmp_path / "2020.csv").write_text("ticker,weight\nA,1\nB,2\n")
    (tmp_path / "2021.csv").write_text("ticker,weight\nA,1\n")
    profile = measure(None, Input(Path("*.csv"), "file year", reader="holdings"), tmp_path)

    assert profile is not None
    assert profile.rows == 3
    assert (profile.date_min, profile.date_max) == ("2020", "2021")
    assert profile.unparseable_dates == 0


def test_alpaca_reader_counts_missing_timestamp(tmp_path: Path) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    path = tmp_path / "bars.json"
    path.write_text(json.dumps({"records": [{"t": "2020-01-02T16:00Z", "c": 1}, {"c": 2}]}))
    profile = measure(None, Input(path, "t", reader="bars"), tmp_path)

    assert profile is not None
    assert profile.columns == ("t", "c")
    assert profile.rows == 2
    assert (profile.date_min, profile.date_max) == ("2020-01-02", "2020-01-02")
    assert profile.unparseable_dates == 1


def test_massive_reader_counts_prices_with_no_session_date(tmp_path: Path) -> None:
    from inventory_readers import measure
    from inventory_specs import Input

    for i, record in enumerate(
        [
            {"session_date": "2020-01-02", "price_basis": "adjusted", "price": 1},
            {"event_type": "memo"},
            {"price_basis": "adjusted", "price": 2},
        ]
    ):
        (tmp_path / f"{i}.json").write_text(json.dumps(record))
    profile = measure(None, Input(Path("*.json"), "session_date", reader="massive"), tmp_path)

    assert profile is not None
    assert profile.rows == 2
    assert (profile.date_min, profile.date_max) == ("2020-01-02", "2020-01-02")
    assert profile.unparseable_dates == 1
