"""Exercise Option A provider shapes and ledger capture without network calls."""

import io
import json
from datetime import UTC, date, datetime, timedelta
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from ggTrader.lab import etf_provider_contract as contract
from ggTrader.lab import research_accounting_journal as journal
from ggTrader.lab.etf_capture import CaptureError, verify_ledger
from ggTrader.lab.etf_provider_adapter import (
    apply_c8_session_to_caller,
    resolve_c8_session_bundle,
    resolve_c8_session_bundles,
)
from ggTrader.lab.research_accounting_caller import DurableCaller

DAY = date(2025, 11, 20)
AT = datetime(2025, 11, 22, 2, tzinfo=UTC)
TICKERS = ("SPY", "SSO")
SPLIT = {"id": "split-1", "execution_date": DAY.isoformat(), "split_from": 1, "split_to": 2}
DIVIDEND = {
    "id": "div-1",
    "ex_dividend_date": DAY.isoformat(),
    "pay_date": "2025-12-03",
    "cash_amount": 0.5,
}


def _bar(day: date, price: float = 50.0) -> dict[str, Any]:
    """Build a synthetic raw bar stamped at New York midnight in winter."""
    utc = datetime.combine(day, datetime.min.time(), UTC) + timedelta(hours=5)
    return {"t": int(utc.timestamp() * 1000), "o": price, "c": price + 1, "adjusted": False}


@pytest.mark.parametrize(
    ("stamp", "session"),
    [
        ("2025-07-10T00:00:00-04:00", date(2025, 7, 10)),
        ("2025-11-20T00:00:00-05:00", DAY),
        ("2026-12-06T21:00:00-05:00", date(2026, 12, 7)),
        ("2026-12-07T21:00:00-05:00", date(2026, 12, 8)),
    ],
)
def test_massive_daily_stamp_uses_utc_session(stamp: str, session: date) -> None:
    epoch_ms = int(datetime.fromisoformat(stamp).timestamp() * 1000)
    assert contract.massive_agg_session_date({"t": epoch_ms}) == session


@pytest.mark.parametrize(
    "bar",
    [
        {},
        {"t": True},
        {"t": "1763614800000"},
        {"t": 1763658000000},
        {"t": 1763614800001},
        {"t": int(datetime.fromisoformat("2026-12-08T20:00:00-05:00").timestamp() * 1000)},
        {"t": int(datetime.fromisoformat("2026-12-07T21:05:00-05:00").timestamp() * 1000)},
    ],
)
def test_massive_daily_stamp_rejects_malformed_or_intraday_rows(bar: dict[str, Any]) -> None:
    with pytest.raises(CaptureError, match="Massive.*timestamp"):
        contract.massive_agg_session_date(bar)


def _workbook() -> bytes:
    """Build a small workbook with shared strings, sparse rows and Excel serial dates."""
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    headers = (
        "TICKER",
        "EX-DATE",
        "RECORD DATE",
        "PAYABLE DATE",
        "DIVIDEND ($)",
        "SHORT TERM CAPITAL GAIN ($)",
        "LONG TERM CAPITAL GAIN ($)",
        "FREQUENCY",
    )
    strings = ET.Element("sst", xmlns=namespace)
    for value in (*headers, "SPY", "BIL", "11/20/2025", "12/03/2025"):
        ET.SubElement(ET.SubElement(strings, "si"), "t").text = value
    sheet = ET.Element("worksheet", xmlns=namespace)
    rows = ET.SubElement(sheet, "sheetData")
    for index, fields in enumerate(
        [
            {column: ("s", value) for value, column in enumerate("ABCDEFGH")},
            {"A": ("s", 9)},
            {
                "A": ("s", 8),
                "B": ("s", 10),
                "C": ("n", (DAY - date(1899, 12, 30)).days),
                "D": ("s", 11),
                "E": ("n", 0.50),
                "G": ("n", 0.02),
                "H": ("inlineStr", "Quarterly"),
            },
        ],
        start=1,
    ):
        row = ET.SubElement(rows, "row", r=str(index))
        for column, (kind, value) in fields.items():
            cell = ET.SubElement(row, "c", r=f"{column}{index}", t=kind)
            if kind == "inlineStr":
                ET.SubElement(ET.SubElement(cell, "is"), "t").text = str(value)
            else:
                ET.SubElement(cell, "v").text = str(value)
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
        archive.writestr("xl/sharedStrings.xml", ET.tostring(strings))
    return output.getvalue()


def test_ssga_workbook_respects_column_positions_and_filters_spy() -> None:
    assert contract.parse_ssga_spy_distributions_xlsx(_workbook()) == [
        {
            "ticker": "SPY",
            "ex_date": DAY.isoformat(),
            "record_date": DAY.isoformat(),
            "pay_date": "2025-12-03",
            "dividend": 0.50,
            "stcg": 0.0,
            "ltcg": 0.02,
            "frequency": "Quarterly",
        }
    ]


def test_proshares_issuer_parsers_filter_sso_and_normalize_dates() -> None:
    csv_bytes = (
        b"Symbol,Name,Pre Split Cusip,Post Split Cusip,Split Type,Ratio,Date of Split\n"
        b"SSO,Synthetic A,1,2,Forward,2:1,11/20/2025\n"
        b"TQQQ,Synthetic B,3,4,Forward,3:1,11/20/2025\n"
        b"SSO,Synthetic A,2,1,Reverse,1:4,03/09/2026\n"
    )
    assert contract.parse_proshares_sso_splits_csv(csv_bytes) == [
        {"ticker": "SSO", "execution_date": "2025-11-20", "ratio": 2.0},
        {"ticker": "SSO", "execution_date": "2026-03-09", "ratio": 0.25},
    ]
    json_bytes = json.dumps(
        [
            {"Symbol": "TQQQ"},
            {
                "Symbol": "SSO",
                "ExDate": "2025-09-24T00:00:00",
                "RecordDate": "2025-09-24T00:00:00",
                "PayableDate": "09/30/2025",
                "CashDividendPerShare": "0.25",
                "ShortTermCapGains": 0.01,
            },
        ]
    ).encode()
    assert contract.parse_proshares_sso_distributions_json(json_bytes) == [
        {
            "ticker": "SSO",
            "ex_date": "2025-09-24",
            "record_date": "2025-09-24",
            "pay_date": "2025-09-30",
            "dividend": 0.25,
            "stcg": 0.01,
            "ltcg": 0.0,
        }
    ]
    assert contract.parse_proshares_sso_distributions_json(b"[]") == []


def test_massive_paces_pagination_and_retries_429() -> None:
    from ggTrader.lab.massive_c8_client import MassiveBasicClient

    elapsed = 0.0
    requests: list[tuple[float, str]] = []
    headers = Message()
    headers["Retry-After"] = "19"
    pages = iter(
        [
            HTTPError("https://api.massive.com", 429, "limited", headers, None),
            {"adjusted": False, "results": [_bar(DAY)], "next_url": "/v2/page?cursor=next"},
            {"adjusted": False, "results": []},
            {"results": [DIVIDEND]},
            {"results": [SPLIT]},
        ]
    )

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def monotonic() -> float:
        return elapsed

    def urlopen(request: Request, *, timeout: float) -> io.BytesIO:
        assert request.get_header("Authorization") == "Bearer test-only"
        requests.append((elapsed, request.full_url))
        page = next(pages)
        if isinstance(page, HTTPError):
            raise page
        return io.BytesIO(json.dumps(page).encode())

    client = MassiveBasicClient(
        "test-only", urlopen_fn=urlopen, sleep_fn=sleep, monotonic_fn=monotonic
    )
    assert client.fetch_daily_bars("SSO", DAY, DAY) == [_bar(DAY)]
    assert client.fetch_dividends("SSO", ex_date_gte=DAY) == [DIVIDEND]
    assert client.fetch_splits("SSO") == [SPLIT]
    assert [stamp for stamp, _ in requests] == [0, 19, 32, 45, 58]
    assert requests[0][1].endswith("?adjusted=false&sort=asc&limit=5000")
    assert requests[2][1] == "https://api.massive.com/v2/page?cursor=next"
    assert "ex_dividend_date.gte=2025-11-20" in requests[3][1]


def test_massive_bounds_429_retries_and_uses_default_backoff() -> None:
    from ggTrader.lab.massive_c8_client import MassiveBasicClient

    sleeps: list[float] = []

    def urlopen(request: Request, *, timeout: float) -> io.BytesIO:
        raise HTTPError(request.full_url, 429, "limited", Message(), None)

    with pytest.raises(HTTPError, match="429"):
        MassiveBasicClient(
            "test-only",
            max_retries=2,
            urlopen_fn=urlopen,
            sleep_fn=sleeps.append,
            monotonic_fn=lambda: sum(sleeps),
        ).fetch_splits("SPY")
    assert sleeps == [15, 15]


def test_massive_rejects_adjusted_pages_and_foreign_pagination() -> None:
    from ggTrader.lab.massive_c8_client import MassiveBasicClient

    for page, error in (
        ({"adjusted": True, "results": [_bar(DAY)]}, "adjusted=false"),
        ({"results": [], "next_url": "https://other.example/page"}, "pagination"),
    ):
        requests = []

        def urlopen(request: Request, *, timeout: float) -> io.BytesIO:
            requests.append(request)
            return io.BytesIO(json.dumps(page).encode())

        with pytest.raises(CaptureError, match=error):
            client = MassiveBasicClient("test-only", urlopen_fn=urlopen)
            if "adjusted" in page:
                client.fetch_daily_bars("SSO", DAY, DAY)
            else:
                client.fetch_splits("SSO")
        assert len(requests) == 1


def test_issuer_fetchers_use_public_endpoints_without_massive_auth() -> None:
    from ggTrader.lab.massive_c8_client import (
        fetch_proshares_distributions,
        fetch_proshares_splits,
        fetch_ssga_workbook,
    )

    urls = []

    def urlopen(request: Request, *, timeout: float) -> io.BytesIO:
        assert request.get_header("Authorization") is None
        assert (request.get_header("User-agent") or "").startswith("Mozilla/5.0")
        urls.append(request.full_url)
        return io.BytesIO(b"synthetic response")

    assert fetch_ssga_workbook(urlopen_fn=urlopen) == b"synthetic response"
    assert fetch_proshares_distributions(2025, urlopen_fn=urlopen) == b"synthetic response"
    assert fetch_proshares_splits(urlopen_fn=urlopen) == b"synthetic response"
    assert urls[0].endswith("/spdr-etf-historical-distributions.xlsx")
    assert urls[1].endswith("/api/distributionsummary/?fund=SSO&year=2025")
    assert urls[2].endswith("/etf_splits.csv")


@pytest.mark.parametrize("empty_response", [{"status": "OK"}, {}])
def test_verify_option_a_window_rejects_unattested_empty_actions(
    empty_response: dict[str, Any],
) -> None:
    from ggTrader.lab.massive_c8_client import MassiveBasicClient, verify_option_a_window

    def open_massive(request: Request, *, timeout: float) -> io.BytesIO:
        if "/range/" in request.full_url:
            response = {"adjusted": False, "results": [_bar(DAY)]}
        elif "/dividends" in request.full_url and "ticker=SPY" in request.full_url:
            response = {"results": [{**DIVIDEND, "cash_amount": 0.52}]}
        else:
            response = empty_response
        return io.BytesIO(json.dumps(response).encode())

    def open_issuer(request: Request, *, timeout: float) -> io.BytesIO:
        assert request.get_header("Authorization") is None
        if request.full_url.endswith(".xlsx"):
            return io.BytesIO(_workbook())
        if request.full_url.endswith(".csv"):
            return io.BytesIO(b"Symbol,Ratio,Date of Split\n")
        return io.BytesIO(b"[]")

    elapsed = 0.0

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    client = MassiveBasicClient(
        "test-only", urlopen_fn=open_massive, sleep_fn=sleep, monotonic_fn=lambda: elapsed
    )
    if empty_response:
        report = verify_option_a_window(client, start=DAY, end=DAY, urlopen_fn=open_issuer)
        assert report["ok"] is True
        assert report["calendar_days"] == 1
        assert "test-only" not in json.dumps(report)
    else:
        with pytest.raises(CaptureError, match="invalid Massive results"):
            verify_option_a_window(client, start=DAY, end=DAY, urlopen_fn=open_issuer)


def test_reconciliation_accepts_nominal_or_cumulative_split_adjusted_sso() -> None:
    from ggTrader.lab.massive_c8_client import reconcile_option_a_window

    prior = date(2025, 11, 19)
    sso_pre = {**DIVIDEND, "id": "pre", "ex_dividend_date": prior.isoformat(), "cash_amount": 1}
    spy = {**sso_pre, "id": "spy-div"}
    sso_issuer = [
        {"ex_date": prior.isoformat(), "dividend": 0.5, "pay_date": DIVIDEND["pay_date"]},
        {"ex_date": DAY.isoformat(), "dividend": 0.5, "pay_date": DIVIDEND["pay_date"]},
    ]
    inputs = {
        "start": prior,
        "end": DAY,
        "bars_by_ticker": {ticker: [_bar(prior), _bar(DAY)] for ticker in TICKERS},
        "dividends_by_ticker": {"SPY": [spy], "SSO": [sso_pre, DIVIDEND]},
        "splits_by_ticker": {"SPY": [], "SSO": [SPLIT]},
        "ssga_distributions": [{**sso_issuer[0], "dividend": 1}],
        "proshares_distributions": sso_issuer,
        "proshares_splits": [{"execution_date": DAY.isoformat(), "ratio": 2}],
    }
    assert reconcile_option_a_window(**inputs)["ok"] is True
    sso_issuer[0]["dividend"] = 1
    with pytest.raises(CaptureError, match="dividend"):
        reconcile_option_a_window(**inputs)
    inputs["proshares_splits"].append({"execution_date": "2026-03-09", "ratio": 2})
    sso_issuer[0]["dividend"] = 0.25
    sso_issuer[1]["dividend"] = 0.25
    assert reconcile_option_a_window(**inputs)["ok"] is True
    sso_issuer[0]["dividend"] = 0.6
    report = reconcile_option_a_window(**inputs, strict=False)
    assert report["ok"] is False
    assert report["dividend_mismatches"]["SSO"][0]["ex_date"] == prior.isoformat()
    with pytest.raises(CaptureError, match="dividend"):
        reconcile_option_a_window(**inputs)


def test_reconciliation_reports_calendar_price_and_action_gaps() -> None:
    from ggTrader.lab.massive_c8_client import reconcile_option_a_window

    weekend = date(2025, 11, 22)
    inputs = {
        "start": DAY,
        "end": DAY,
        "bars_by_ticker": {"SPY": [_bar(DAY, 0)], "SSO": [_bar(weekend)]},
        "dividends_by_ticker": {"SPY": [], "SSO": []},
        "splits_by_ticker": {"SPY": [], "SSO": [SPLIT]},
        "ssga_distributions": [],
        "proshares_distributions": [],
        "proshares_splits": [],
    }
    report = reconcile_option_a_window(**inputs, strict=False)
    assert report["missing_days"]["SSO"] == [DAY.isoformat()]
    assert report["extra_days"]["SSO"] == [weekend.isoformat()]
    assert report["aligned"] is False
    assert report["price_errors"]["SPY"]
    assert report["split_mismatches"]
    with pytest.raises(CaptureError, match="missing_days"):
        reconcile_option_a_window(**inputs)


def test_capture_option_a_resolves_split_dividend_and_updates_incrementally(tmp_path: Path) -> None:
    from ggTrader.lab.massive_c8_client import capture_option_a_window

    root = tmp_path / "ledger"
    ex_day = DAY + timedelta(days=1)
    bars = {
        "SPY": [_bar(DAY, 100), _bar(ex_day, 100)],
        "SSO": [_bar(DAY), _bar(ex_day, 51)],
    }
    dividend = {**DIVIDEND, "ex_dividend_date": ex_day.isoformat(), "pay_date": "2026-01-05"}
    capture_inputs = {
        "start": DAY,
        "end": ex_day,
        "bars_by_ticker": bars,
        "dividends_by_ticker": {"SPY": [], "SSO": [dividend]},
        "splits_by_ticker": {"SPY": [], "SSO": [SPLIT]},
        "extra_issuer_records": [
            {
                "instrument": "SSO",
                "source": "proshares",
                "source_id": "issuer-div-1",
                "row": {"event_id": "div-1", "pay_date": "2026-01-05"},
            }
        ],
    }

    first = capture_option_a_window(root, **capture_inputs, observed_at=AT)
    assert first["record_count"] == first["added_count"] == 15
    assert first["calendar_days"] == 2
    assert first["sessions"] == [DAY.isoformat(), ex_day.isoformat()]
    records = verify_ledger(root, expected_pin=first["ledger_pin"])
    payable = next(record for record in records if record["record_kind"] == "payable")

    later = AT + timedelta(hours=1)
    second = capture_option_a_window(
        root, **capture_inputs, observed_at=later, expected_pin=first["ledger_pin"]
    )
    assert second == {**first, "added_count": 0}
    bars["SSO"][0]["c"] = 52
    third = capture_option_a_window(
        root, **capture_inputs, observed_at=later, expected_pin=second["ledger_pin"]
    )
    assert third["record_count"] == 16 and third["added_count"] == 1
    with pytest.raises(CaptureError, match="external ledger pin"):
        capture_option_a_window(
            root, **capture_inputs, observed_at=later, expected_pin=first["ledger_pin"]
        )

    with pytest.raises(CaptureError):
        resolve_c8_session_bundle(
            root,
            expected_pin=third["ledger_pin"],
            instruments=TICKERS,
            session_date=DAY,
            decision_at=AT - timedelta(seconds=1),
        )
    split_bundle, dividend_bundle = resolve_c8_session_bundles(
        root,
        expected_pin=third["ledger_pin"],
        instruments=TICKERS,
        sessions=((DAY, later), (ex_day, later)),
    )
    assert split_bundle.prices["SSO"] == (50, 52)
    assert split_bundle.splits[0]["ratio"] == 2
    assert dividend_bundle.distributions[0]["per_share"] == 0.5
    assert dividend_bundle.distributions[0]["payable_record_sha256"] == payable["record_sha256"]

    entitlement = {
        "ident": "div-1",
        "economic_id": "div-1",
        "symbol": "SSO",
        "per_share": 0.5,
        "ex_date": ex_day.isoformat(),
        "pay_date": dividend["pay_date"],
        "source_pin": "synthetic",
        "issuer": "ric",
        "ric_facts": {
            "declaration": DAY.isoformat(),
            "record": ex_day.isoformat(),
            "known_date": DAY.isoformat(),
            "earliest_cash_date": dividend["pay_date"],
        },
    }
    caller = DurableCaller.create(
        tmp_path / "caller.json",
        tmp_path / "journal.json",
        journal,
        {"cash": 1000, "source_pin": "synthetic"},
        {
            "version": 24,
            "events": [{"revision": "r1", "known_date": DAY.isoformat(), "inputs": entitlement}],
        },
    )
    caller.transact(
        "prior-fill",
        {
            "kind": "fill",
            "inputs": {
                "day": "2025-11-19",
                "symbol": "SSO",
                "side": "buy",
                "qty": 2,
                "price": 100,
                "cost": 1,
                "source_pin": "synthetic",
            },
        },
    )
    apply_c8_session_to_caller(
        caller,
        split_bundle,
        [
            {
                "kind": "split",
                "inputs": {
                    "day": DAY.isoformat(),
                    "symbol": "SSO",
                    "ratio": 2,
                    "source_pin": "synthetic",
                },
            },
        ],
    )
    result = apply_c8_session_to_caller(
        caller,
        dividend_bundle,
        [
            {"kind": "entitle", "inputs": {**entitlement, "manifest_revision": "r1"}},
            {
                "kind": "mark",
                "inputs": {
                    "day": ex_day.isoformat(),
                    "prices": {"SSO": 52},
                    "price_basis": "raw",
                    "source_pin": "synthetic",
                },
            },
        ],
    )
    assert result["cash"] == 799
    assert result["mark"]["value"] == 1009


def _ssga_spy_bil_workbook() -> bytes:
    """Build a synthetic SSGA workbook with pre-window BIL STCG and an in-window BIL dividend."""
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    headers = (
        "TICKER",
        "EX-DATE",
        "RECORD DATE",
        "PAYABLE DATE",
        "DIVIDEND ($)",
        "SHORT TERM CAPITAL GAIN ($)",
        "LONG TERM CAPITAL GAIN ($)",
        "FREQUENCY",
    )
    values_list = [
        *headers,
        "SPY",
        "BIL",
        "12/29/2009",
        "01/07/2010",
        "11/20/2025",
        "12/03/2025",
    ]
    strings = ET.Element("sst", xmlns=namespace)
    for value in values_list:
        ET.SubElement(ET.SubElement(strings, "si"), "t").text = value
    sheet = ET.Element("worksheet", xmlns=namespace)
    rows = ET.SubElement(sheet, "sheetData")
    spec = [
        {column: ("s", idx) for idx, column in enumerate("ABCDEFGH")},
        # 2009 BIL row with STCG outside modern window
        {
            "A": ("s", 9),
            "B": ("s", 10),
            "C": ("s", 10),
            "D": ("s", 11),
            "E": ("n", 0.0),
            "F": ("n", 0.0038),
            "G": ("n", 0.0),
            "H": ("inlineStr", "Monthly"),
        },
        # In-window SPY row
        {
            "A": ("s", 8),
            "B": ("s", 12),
            "C": ("s", 12),
            "D": ("s", 13),
            "E": ("n", 0.50),
            "H": ("inlineStr", "Quarterly"),
        },
        # In-window BIL ordinary dividend only
        {
            "A": ("s", 9),
            "B": ("s", 12),
            "C": ("s", 12),
            "D": ("s", 13),
            "E": ("n", 0.30),
            "F": ("n", 0.0),
            "G": ("n", 0.0),
            "H": ("inlineStr", "Monthly"),
        },
    ]
    for index, fields in enumerate(spec, start=1):
        row = ET.SubElement(rows, "row", r=str(index))
        for column, (kind, value) in fields.items():
            cell = ET.SubElement(row, "c", r=f"{column}{index}", t=kind)
            if kind == "inlineStr":
                ET.SubElement(ET.SubElement(cell, "is"), "t").text = str(value)
            else:
                ET.SubElement(cell, "v").text = str(value)
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
        archive.writestr("xl/sharedStrings.xml", ET.tostring(strings))
    return output.getvalue()


def test_b5_ssga_start_filter_skips_prewindow_bil_stcg_and_fails_on_inwindow() -> None:
    wb = _ssga_spy_bil_workbook()
    with pytest.raises(CaptureError, match="unmodeled BIL"):
        contract.parse_ssga_distributions_xlsx(wb, symbol="BIL")
    rows = contract.parse_ssga_distributions_xlsx(wb, symbol="BIL", start=DAY, end=DAY)
    assert rows == [
        {
            "ticker": "BIL",
            "ex_date": DAY.isoformat(),
            "record_date": DAY.isoformat(),
            "pay_date": "2025-12-03",
            "dividend": 0.30,
            "stcg": 0.0,
            "ltcg": 0.0,
            "frequency": "Monthly",
        }
    ]
    with pytest.raises(CaptureError, match="unmodeled BIL"):
        contract.parse_ssga_distributions_xlsx(wb, symbol="BIL", start=date(2009, 1, 1), end=DAY)


def test_b5_verify_and_capture_action_end_split_phases(tmp_path: Path) -> None:
    from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS, resolve_b5_session_bundles
    from ggTrader.lab.massive_c8_client import (
        MassiveBasicClient,
        capture_option_a_window,
        verify_option_a_window,
    )

    wb = _ssga_spy_bil_workbook()
    next_day = DAY + timedelta(days=1)
    spy_div = {
        **DIVIDEND,
        "id": "spy-d1",
        "declaration_date": "2025-01-09",
        "record_date": DAY.isoformat(),
    }
    bil_div = {
        **DIVIDEND,
        "id": "bil-d1",
        "cash_amount": 0.30,
        "declaration_date": "2025-01-09",
        "record_date": DAY.isoformat(),
    }

    def open_massive(request: Request, *, timeout: float) -> io.BytesIO:
        if "/range/" in request.full_url:
            response = {"adjusted": False, "results": [_bar(DAY, 100)]}
        elif "/dividends" in request.full_url and "ticker=SPY" in request.full_url:
            response = {"results": [spy_div]}
        elif "/dividends" in request.full_url and "ticker=BIL" in request.full_url:
            response = {"results": [bil_div]}
        else:
            response = {"results": []}
        return io.BytesIO(json.dumps(response).encode())

    def open_issuer(request: Request, *, timeout: float) -> io.BytesIO:
        assert request.get_header("Authorization") is None
        assert request.full_url.endswith(".xlsx")
        return io.BytesIO(wb)

    elapsed = 0.0

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    client = MassiveBasicClient(
        "test-only", urlopen_fn=open_massive, sleep_fn=sleep, monotonic_fn=lambda: elapsed
    )
    report = verify_option_a_window(
        client, start=DAY, end=DAY, issuers=_B5_ISSUERS, urlopen_fn=open_issuer
    )
    assert report["ok"] is True
    assert set(report["missing_days"]) == {"SPY", "BIL"}

    # Capture morning actions for next_day before 09:00 ET while prices only cover DAY
    root = tmp_path / "b5-ledger"
    morning_obs = datetime.fromisoformat("2025-11-21T08:40:00-05:00")
    cap1 = capture_option_a_window(
        root,
        start=DAY,
        end=DAY,
        action_end=next_day,
        bars_by_ticker={"SPY": [_bar(DAY, 500)], "BIL": [_bar(DAY, 91)]},
        dividends_by_ticker={"SPY": [spy_div], "BIL": [bil_div]},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=morning_obs,
        issuer_distributions={
            "SPY": contract.parse_ssga_distributions_xlsx(
                wb, symbol="SPY", start=DAY, end=next_day
            ),
            "BIL": contract.parse_ssga_distributions_xlsx(
                wb, symbol="BIL", start=DAY, end=next_day
            ),
        },
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    assert cap1["sessions"] == [DAY.isoformat()]
    assert cap1["action_sessions"] == [DAY.isoformat(), next_day.isoformat()]

    # Capture evening bar for next_day before 20:30 ET without changing morning coverage time
    evening_obs = datetime.fromisoformat("2025-11-21T20:20:00-05:00")
    cap2 = capture_option_a_window(
        root,
        start=DAY,
        end=next_day,
        bars_by_ticker={
            "SPY": [_bar(DAY, 500), _bar(next_day, 502)],
            "BIL": [_bar(DAY, 91), _bar(next_day, 91)],
        },
        dividends_by_ticker={"SPY": [spy_div], "BIL": [bil_div]},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=evening_obs,
        expected_pin=cap1["ledger_pin"],
        issuer_distributions={
            "SPY": contract.parse_ssga_distributions_xlsx(
                wb, symbol="SPY", start=DAY, end=next_day
            ),
            "BIL": contract.parse_ssga_distributions_xlsx(
                wb, symbol="BIL", start=DAY, end=next_day
            ),
        },
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    bundles = resolve_b5_session_bundles(
        root,
        expected_pin=cap2["ledger_pin"],
        instruments=("SPY", "BIL"),
        sessions=(
            (
                next_day,
                datetime.fromisoformat("2025-11-21T09:00:00-05:00"),
                datetime.fromisoformat("2025-11-21T20:30:00-05:00"),
            ),
        ),
    )
    assert bundles[0].prices["SPY"] == (502, 503)
    assert bundles[0].prices["BIL"] == (91, 92)


def test_b5_rejects_unapproved_issuers_splits_missing_issuer_and_bad_action_end(
    tmp_path: Path,
) -> None:
    from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS
    from ggTrader.lab.massive_c8_client import capture_option_a_window, reconcile_option_a_window

    wb = _ssga_spy_bil_workbook()
    spy_ssga = contract.parse_ssga_distributions_xlsx(wb, symbol="SPY", start=DAY, end=DAY)
    bil_ssga = contract.parse_ssga_distributions_xlsx(wb, symbol="BIL", start=DAY, end=DAY)

    with pytest.raises(CaptureError, match="approved C8 or B5"):
        reconcile_option_a_window(
            start=DAY,
            end=DAY,
            bars_by_ticker={},
            dividends_by_ticker={},
            splits_by_ticker={},
            issuer_distributions={},
            issuers={"SPY": "state_street", "QQQ": "invesco"},
        )
    with pytest.raises(CaptureError, match="requires issuer_distributions"):
        reconcile_option_a_window(
            start=DAY,
            end=DAY,
            bars_by_ticker={"SPY": [_bar(DAY)], "SSO": [_bar(DAY)]},
            dividends_by_ticker={"SPY": [], "SSO": []},
            splits_by_ticker={"SPY": [], "SSO": []},
        )
    with pytest.raises(CaptureError, match="missing dividend inputs"):
        reconcile_option_a_window(
            start=DAY,
            end=DAY,
            bars_by_ticker={"SPY": [_bar(DAY)], "BIL": [_bar(DAY)]},
            dividends_by_ticker={"SPY": []},
            splits_by_ticker={"SPY": [], "BIL": []},
            issuer_distributions={"SPY": spy_ssga, "BIL": bil_ssga},
            issuers=_B5_ISSUERS,
        )

    with pytest.raises(CaptureError, match="requires issuer_distributions"):
        capture_option_a_window(
            tmp_path / "missing-issuer",
            start=DAY,
            end=DAY,
            bars_by_ticker={"SPY": [_bar(DAY)], "BIL": [_bar(DAY)]},
            dividends_by_ticker={"SPY": [], "BIL": []},
            splits_by_ticker={"SPY": [], "BIL": []},
            observed_at=AT,
            issuers=_B5_ISSUERS,
        )
    with pytest.raises(CaptureError, match="Massive and issuer dividends disagree"):
        capture_option_a_window(
            tmp_path / "mismatched-div",
            start=DAY,
            end=DAY,
            bars_by_ticker={"SPY": [_bar(DAY)], "BIL": [_bar(DAY)]},
            dividends_by_ticker={
                "SPY": [{**DIVIDEND, "id": "spy-d1", "cash_amount": 0.99}],
                "BIL": [],
            },
            splits_by_ticker={"SPY": [], "BIL": []},
            observed_at=AT,
            issuer_distributions={"SPY": spy_ssga, "BIL": []},
            issuers=_B5_ISSUERS,
        )
    for split_ticker in ("SPY", "BIL"):
        splits_map = {"SPY": [], "BIL": []}
        splits_map[split_ticker] = [SPLIT]
        with pytest.raises(CaptureError, match=f"splits disagree for {split_ticker}"):
            capture_option_a_window(
                tmp_path / f"unexpected-split-{split_ticker}",
                start=DAY,
                end=DAY,
                bars_by_ticker={"SPY": [_bar(DAY)], "BIL": [_bar(DAY)]},
                dividends_by_ticker={"SPY": [], "BIL": []},
                splits_by_ticker=splits_map,
                observed_at=AT,
                issuer_distributions={"SPY": [], "BIL": []},
                issuers=_B5_ISSUERS,
            )
    with pytest.raises(CaptureError, match="action end date must not precede"):
        capture_option_a_window(
            tmp_path / "bad-action-end",
            start=DAY,
            end=DAY + timedelta(days=1),
            action_end=DAY,
            bars_by_ticker={"SPY": [_bar(DAY)], "BIL": [_bar(DAY)]},
            dividends_by_ticker={"SPY": [], "BIL": []},
            splits_by_ticker={"SPY": [], "BIL": []},
            observed_at=AT,
            issuer_distributions={"SPY": [], "BIL": []},
            issuers=_B5_ISSUERS,
        )


def test_ssga_bil_rejects_inwindow_return_of_capital_and_bad_dates() -> None:
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    headers = (
        "TICKER",
        "EX-DATE",
        "RECORD DATE",
        "PAYABLE DATE",
        "DIVIDEND ($)",
        "SHORT TERM CAPITAL GAIN ($)",
        "LONG TERM CAPITAL GAIN ($)",
        "RETURN OF CAPITAL ($)",
        "FREQUENCY",
    )

    def build_roc(ex_str: str, roc: float) -> bytes:
        vals = [*headers, "BIL", ex_str, "12/03/2025"]
        strings = ET.Element("sst", xmlns=namespace)
        for v in vals:
            ET.SubElement(ET.SubElement(strings, "si"), "t").text = v
        sheet = ET.Element("worksheet", xmlns=namespace)
        rows = ET.SubElement(sheet, "sheetData")
        spec = [
            {col: ("s", i) for i, col in enumerate("ABCDEFGHI")},
            {
                "A": ("s", 9),
                "B": ("s", 10),
                "C": ("s", 10),
                "D": ("s", 11),
                "E": ("n", 0.30),
                "F": ("n", 0.0),
                "G": ("n", 0.0),
                "H": ("n", roc),
                "I": ("inlineStr", "Monthly"),
            },
        ]
        for idx, fields in enumerate(spec, start=1):
            r = ET.SubElement(rows, "row", r=str(idx))
            for col, (k, val) in fields.items():
                c = ET.SubElement(r, "c", r=f"{col}{idx}", t=k)
                if k == "inlineStr":
                    ET.SubElement(ET.SubElement(c, "is"), "t").text = str(val)
                else:
                    ET.SubElement(c, "v").text = str(val)
        buf = io.BytesIO()
        with ZipFile(buf, "w") as zf:
            zf.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
            zf.writestr("xl/sharedStrings.xml", ET.tostring(strings))
        return buf.getvalue()

    with pytest.raises(CaptureError, match="unmodeled BIL"):
        contract.parse_ssga_distributions_xlsx(
            build_roc("11/20/2025", 0.01), symbol="BIL", start=DAY, end=DAY
        )
    with pytest.raises(CaptureError, match="invalid issuer ex_date"):
        contract.parse_ssga_distributions_xlsx(
            build_roc("not-a-date", 0.0), symbol="BIL", start=DAY, end=DAY
        )
