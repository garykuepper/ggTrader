"""Exercise bounded lead retries without network access."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from download import DownloadRecord
from retry import AttemptRecord, extract_data_links, run_phase_four, run_retries
from sec_fetch import SecUserAgentMissing

pytestmark = pytest.mark.study
URLS = [f"https://example.invalid/{number}.csv" for number in range(3)]


def test_extract_data_links_resolves_relative_urls() -> None:
    html = """
      <A HREF="../reports/table.XLS?download=1&amp;source=a#data">dataset</A>
      <a href="//data.example.invalid/rates.csv">rates</a>
      <a href="//data.example.invalid/rates.csv#heading">duplicate</a>
      <a href="javascript:fake.csv">invalid</a>
      <a href="guide.htm?file=rates.csv">guide</a>
      <img src="payload.zip">
    """

    assert extract_data_links(html, "https://example.invalid/data/archive/index.html") == [
        "https://example.invalid/data/reports/table.XLS?download=1&source=a",
        "https://data.example.invalid/rates.csv",
    ]


def test_run_retries_stops_after_two_attempts() -> None:
    fetch = Mock(side_effect=lambda lead, url: AttemptRecord(lead, url, "http_error", 404, 0, ""))

    assert len(run_retries({"sample": URLS}, fetch, max_attempts=3)["sample"]) == 2
    assert [call.args[1] for call in fetch.call_args_list] == URLS[:2]


def test_run_retries_stops_early_on_success() -> None:
    fetch = Mock(side_effect=lambda lead, url: AttemptRecord(lead, url, "retrieved", 200, 1, "x"))

    assert len(run_retries({"sample": URLS}, fetch)["sample"]) == 1
    fetch.assert_called_once_with("sample", URLS[0])


@pytest.mark.parametrize("status", [401, 403, 429])
def test_blocked_lead_not_retried(status: int) -> None:
    fetch = Mock(
        side_effect=lambda lead, url: AttemptRecord(lead, url, "http_error", status, 0, "")
    )

    assert all(len(records) == 1 for records in run_retries({"a": URLS, "b": URLS}, fetch).values())
    assert fetch.call_count == 2


def test_phase_four_preserves_source_failures_and_sec_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import retry

    def fake_download(url: str, dest: Path, *, source_id: str, timeout: float) -> DownloadRecord:
        assert "sec.gov" not in url
        if source_id == "fraser-h15":
            assert timeout == 120.0
        if source_id == "eia-natgas" and dest.suffix == ".html":
            body = b'<a href="xls/NG_PRI_FUT_S1_D.xls">Data</a>'
            dest.write_bytes(body)
            return DownloadRecord(
                source_id,
                url,
                str(dest),
                "fixture",
                len(body),
                len(body),
                200,
                "text/html",
                True,
                None,
            )
        return DownloadRecord(
            source_id, url, str(dest), "", 0, None, 429, "text/html", False, "blocked:HTTP 429"
        )

    sec = Mock(side_effect=SecUserAgentMissing("private details must never enter evidence"))
    monkeypatch.setattr(retry, "DOWNLOAD_ROOT", tmp_path)
    monkeypatch.setattr(retry, "download_file", fake_download)
    monkeypatch.setattr(retry, "download_sec_file", sec)

    payload = json.loads(run_phase_four(tmp_path / "study").read_text())

    assert set(payload["leads"]) == {
        "eia-natgas",
        "eia-heating-oil",
        "bis-cbpol",
        "fraser-h15",
        "marketparquet",
        "finra-reg-sho",
        "osbap-bond-panel",
        "sffed-usmpd",
        "turtletrader-futures",
        "sec-edgar-logs",
        "sec-nport",
    }
    gas = payload["leads"]["eia-natgas"]
    assert len(gas["attempts"]) == 2
    assert gas["attempts"][-1]["url"].endswith("/xls/NG_PRI_FUT_S1_D.xls")
    assert gas["outcome"] == "blocked"
    assert sec.call_count == 2
    assert "private details" not in json.dumps(payload)
    assert payload["leads"]["sec-nport"]["outcome"] == "blocked"


def test_profile_xlsx_uses_named_event_sheets(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from retry import SPREADSHEET_REL_NS, USMPD_SHEETS, _profiles

    path = tmp_path / "events.xlsx"
    names = ["README", *sorted(USMPD_SHEETS)]
    sheets = "".join(
        f'<sheet name="{label}" r:id="r{index}"/>' for index, label in enumerate(names)
    )
    relations = "".join(
        f'<Relationship Id="r{index}" Target="worksheets/{index}.xml"/>'
        for index in range(len(names))
    )
    xml = (
        '<worksheet><sheetData><row r="1">'
        '<c t="inlineStr"><is><t>Date</t></is></c><c t="inlineStr"><is><t>MP1</t></is></c>'
        '</row><row r="2"><c><v>34369</v></c><c><v>1.0</v></c></row></sheetData></worksheet>'
    )
    with ZipFile(path, "w") as book:
        book.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns:r="{SPREADSHEET_REL_NS[1:-1]}"><sheets>{sheets}</sheets></workbook>',
        )
        book.writestr("xl/_rels/workbook.xml.rels", f"<Relationships>{relations}</Relationships>")
        book.writestr("xl/worksheets/0.xml", "<worksheet/>")
        for index in range(1, len(names)):
            book.writestr(f"xl/worksheets/{index}.xml", xml)

    profiles = _profiles(path, "sffed-usmpd", tmp_path)

    assert profiles.keys() == USMPD_SHEETS
    assert {(item.rows, item.date_min, item.date_max) for item in profiles.values()} == {
        (1, "1994-02-04", "1994-02-04")
    }


def test_csv_profile_recognizes_bis_column_label(tmp_path: Path) -> None:
    from retry import _profiles

    path = tmp_path / "rates.csv"
    path.write_text(
        "TIME_PERIOD:Time period or range,OBS_VALUE\n1954-07-01,1.5\n", encoding="utf-8"
    )

    profile = _profiles(path, "bis-cbpol", tmp_path)[path.name]

    assert profile.date_min == profile.date_max == "1954-07-01"


def test_turtle_profiles_named_contracts_with_mixed_date_formats(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from retry import _profiles

    archive_path = tmp_path / "heating-oil.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("HO99Z.txt", "980601,1,2,1,2,10,15\n")
        archive.writestr(
            "HO00H.txt",
            '"Date","Open","High","Low","Close","Volume","OpenInt"\n'
            "06/01/1998,0.1,0.2,0.1,0.2,7,12\n",
        )

    profile = _profiles(archive_path, "turtletrader-futures", tmp_path)[
        "2 heating-oil contract files"
    ]

    assert profile.rows == 2
    assert profile.duplicate_keys == 0
    assert profile.date_min == profile.date_max == "1998-06-01"


def test_nport_keeps_filing_date_separate_from_report_date(tmp_path: Path) -> None:
    from zipfile import ZipFile

    from retry import _nport_dates

    archive_path = tmp_path / "2026q3_nport.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "SUBMISSION.tsv",
            "FILING_DATE\tREPORT_ENDING_PERIOD\tREPORT_DATE\n"
            "24-JUL-2026\t31-AUG-2026\t31-MAY-2026\n",
        )

    profiles = _nport_dates(archive_path, tmp_path)

    assert profiles["SUBMISSION.tsv FILING_DATE"].date_min == "2026-07-24"
    assert profiles["SUBMISSION.tsv REPORT_ENDING_PERIOD"].date_min == "2026-08-31"
    assert profiles["SUBMISSION.tsv REPORT_DATE"].date_min == "2026-05-31"
