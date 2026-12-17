"""Tests for the Alpaca 2016-2026 historical SIP capture, reconciliation, and replay driver."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas_market_calendars as mcal
import pytest

from ggTrader.utils.study import bootstrap

ROOT = bootstrap(__file__)

pytestmark = pytest.mark.study


def _nyse_days(start: str, end: str) -> list[date]:
    """Return ordered NYSE trading session dates between start and end inclusive."""
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return [ts.date() for ts in schedule.index]


class _FakeResponse:
    """Minimal HTTP response double for mocked requests.Session calls."""

    def __init__(
        self, status_code: int, payload: dict[str, Any] | None = None, text: str = ""
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("no JSON payload")
        return self._payload


class _FakeSession:
    """Minimal requests.Session double recording GET calls and returning scripted responses."""

    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers or {}),
                "params": dict(params or {}),
                "timeout": timeout,
            }
        )
        assert self._responses, "unexpected extra HTTP request"
        return self._responses.pop(0)


def _minimal_ssga_xlsx(rows: list[list[str]]) -> bytes:
    """Build a minimal valid SSGA-schema XLSX workbook in memory for unit tests."""
    headers = [
        "Ticker",
        "Ex-Date",
        "Record Date",
        "Payable Date",
        "Dividend ($)",
        "Short Term Capital Gain ($)",
        "Long Term Capital Gain ($)",
        "Frequency",
    ]
    all_rows = [headers, *rows]
    col_letters = "ABCDEFGH"
    xml_rows: list[str] = []
    for row_idx, values in enumerate(all_rows, start=1):
        cells = []
        for col_idx, val in enumerate(values):
            ref = f"{col_letters[col_idx]}{row_idx}"
            cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{val}</t></is></c>')
        xml_rows.append(f'<row r="{row_idx}">{"".join(cells)}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(xml_rows)}</sheetData>"
        "</worksheet>"
    )
    buf = io.BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


def test_alpaca_fetcher_paginates_and_stops_cleanly_on_http_block() -> None:
    """Fetcher paginates next_page_token with raw SIP params and fails closed on 401/403/429."""
    import b5_c8_hist_alpaca as alpaca

    fake_key = "PK_TEST_SECRET_KEY_12345"
    fake_secret = "SK_TEST_SECRET_TOKEN_98765"

    session = _FakeSession(
        [
            _FakeResponse(
                200,
                {
                    "bars": {
                        "SPY": [
                            {"t": "2016-07-05T04:00:00Z", "o": 208.95, "c": 208.41},
                            {"t": "2016-01-04T05:00:00Z", "o": 200.49, "c": 201.02},
                        ],
                        "SSO": [
                            {"t": "2016-01-04T05:00:00Z", "o": 62.10, "c": 62.45},
                        ],
                    },
                    "next_page_token": "tok-page-2",
                },
            ),
            _FakeResponse(
                200,
                {
                    "bars": {
                        "SSO": [
                            {"t": "2016-07-05T04:00:00Z", "o": 64.20, "c": 64.10},
                        ],
                        "BIL": [
                            {"t": "2016-01-04T05:00:00Z", "o": 45.70, "c": 45.71},
                            {"t": "2016-07-05T04:00:00Z", "o": 45.72, "c": 45.73},
                        ],
                    },
                    "next_page_token": None,
                },
            ),
        ]
    )

    result = alpaca.fetch_alpaca_raw_bars(
        ("SPY", "SSO", "BIL"),
        date(2016, 1, 4),
        date(2016, 7, 5),
        api_key=fake_key,
        api_secret=fake_secret,
        session=session,
    )

    assert len(session.calls) == 2
    first_call, second_call = session.calls
    assert first_call["url"] == alpaca.ALPACA_BARS_URL
    assert first_call["params"]["symbols"] == "SPY,SSO,BIL"
    assert first_call["params"]["timeframe"] == "1Day"
    assert first_call["params"]["adjustment"] == "raw"
    assert first_call["params"]["feed"] == "sip"
    assert first_call["params"]["start"] == "2016-01-04"
    assert first_call["params"]["end"] == "2016-07-05"
    assert "page_token" not in first_call["params"]
    assert first_call["headers"]["APCA-API-KEY-ID"] == fake_key
    assert first_call["headers"]["APCA-API-SECRET-KEY"] == fake_secret
    assert second_call["params"]["page_token"] == "tok-page-2"

    assert [bar.session_date for bar in result["SPY"]] == [date(2016, 1, 4), date(2016, 7, 5)]
    assert result["SPY"][0].open_price == pytest.approx(200.49)
    assert result["SPY"][0].close_price == pytest.approx(201.02)
    assert result["SPY"][0].source_tag == "alpaca_sip_raw"
    assert [bar.session_date for bar in result["SSO"]] == [date(2016, 1, 4), date(2016, 7, 5)]
    assert [bar.session_date for bar in result["BIL"]] == [date(2016, 1, 4), date(2016, 7, 5)]

    for status in (401, 403, 429):
        blocked_session = _FakeSession(
            [
                _FakeResponse(
                    status,
                    text=f"blocked {fake_key} {fake_secret}",
                ),
                _FakeResponse(200, {"bars": {}}),
            ]
        )
        with pytest.raises(RuntimeError) as exc_info:
            alpaca.fetch_alpaca_raw_bars(
                ("SPY",),
                date(2016, 1, 4),
                date(2016, 1, 5),
                api_key=fake_key,
                api_secret=fake_secret,
                session=blocked_session,
            )
        msg = str(exc_info.value)
        assert str(status) in msg
        assert fake_key not in msg
        assert fake_secret not in msg
        assert len(blocked_session.calls) == 1


def test_reconcile_alpaca_vs_massive_overlap_reports_max_diff(tmp_path: Path) -> None:
    """Overlap check computes exact match counts, max/mean close diffs, and tolerance flags."""
    import b5_c8_hist_alpaca as alpaca
    import b5_c8_hist_ledger as hist

    sessions = _nyse_days("2025-01-02", "2025-01-08")
    assert len(sessions) == 5

    massive_prices = {
        "SPY": [
            hist.HistoricalBar(day, 580.0 + i, 581.0 + i, "massive_raw")
            for i, day in enumerate(sessions)
        ],
        "SSO": [
            hist.HistoricalBar(day, 90.0 + i, 90.5 + i, "massive_raw")
            for i, day in enumerate(sessions)
        ],
    }
    ledger_root = tmp_path / "massive_ledger"
    hist.build_historical_ledger(
        ledger_root,
        tmp_path / "massive_pin.json",
        prices=massive_prices,
        dividends={"SPY": [], "SSO": []},
        splits={"SPY": [], "SSO": []},
        source_name="massive_test",
        instruments=("SPY", "SSO"),
        include_settlements=False,
    )

    within_bars = {
        "SPY": [
            hist.HistoricalBar(
                day, 580.0 + i, 581.0 + i + (0.01 if i == 2 else 0.0), "alpaca_sip_raw"
            )
            for i, day in enumerate(sessions)
        ],
        "SSO": [
            hist.HistoricalBar(
                day, 90.0 + i, 90.5 + i - (0.015 if i == 4 else 0.0), "alpaca_sip_raw"
            )
            for i, day in enumerate(sessions)
        ],
    }
    ok_report = alpaca.reconcile_alpaca_vs_massive_overlap(within_bars, ledger_root)
    assert ok_report["within_tolerance"] is True
    assert ok_report["overlap_days"] == 5
    assert ok_report["max_abs_close_diff"] == pytest.approx(0.015, abs=1e-12)
    assert ok_report["exceedances"] == []
    assert ok_report["by_symbol"]["SPY"]["overlap_days"] == 5
    assert ok_report["by_symbol"]["SPY"]["max_abs_close_diff"] == pytest.approx(0.01, abs=1e-12)
    assert ok_report["by_symbol"]["SPY"]["mean_abs_close_diff"] == pytest.approx(0.002, abs=1e-12)
    assert ok_report["by_symbol"]["SSO"]["max_abs_close_diff"] == pytest.approx(0.015, abs=1e-12)

    shifted_bars = {
        "SPY": [
            hist.HistoricalBar(
                day, 580.0 + i, 581.0 + i + (0.05 if i == 1 else 0.0), "alpaca_sip_raw"
            )
            for i, day in enumerate(sessions)
        ],
        "SSO": within_bars["SSO"],
    }
    bad_report = alpaca.reconcile_alpaca_vs_massive_overlap(shifted_bars, ledger_root)
    assert bad_report["within_tolerance"] is False
    assert bad_report["overlap_days"] == 5
    assert bad_report["max_abs_close_diff"] == pytest.approx(0.05, abs=1e-12)
    assert bad_report["by_symbol"]["SPY"]["within_tolerance"] is False
    assert bad_report["by_symbol"]["SSO"]["within_tolerance"] is True
    assert len(bad_report["exceedances"]) == 1
    assert bad_report["exceedances"][0]["symbol"] == "SPY"
    assert bad_report["exceedances"][0]["session_date"] == sessions[1].isoformat()


def test_proshares_sso_dividends_unadjusted_across_future_splits(tmp_path: Path) -> None:
    """ProShares SSO dividends scale back to raw cash; SSGA stays nominal; BIL 1:2 included."""
    import b5_c8_hist_alpaca as alpaca

    ssga_bytes = _minimal_ssga_xlsx(
        [
            ["SPY", "03/18/2016", "03/22/2016", "04/29/2016", "1.05", "0", "0", "Quarterly"],
            ["BIL", "11/01/2017", "11/02/2017", "11/09/2017", "0.035", "0", "0", "Monthly"],
            ["BIL", "12/01/2017", "12/04/2017", "12/11/2017", "0.066", "0", "0", "Monthly"],
            ["BIL", "02/01/2016", "02/03/2016", "02/09/2016", "0.0", "0", "0", "Monthly"],
        ]
    )
    proshares_splits_csv = (
        b"Symbol,Ratio,Date of Split\nSSO,2:1,08/18/2020\nSSO,2:1,01/13/2022\nSSO,2:1,11/20/2025\n"
    )
    proshares_by_year = {
        2019: json.dumps(
            [
                {
                    "Symbol": "SSO",
                    "ExDate": "2019-12-24T00:00:00",
                    "RecordDate": "2019-12-24T00:00:00",
                    "PayableDate": "01/02/2020",
                    "CashDividendPerShare": "0.05",
                }
            ]
        ).encode("utf-8"),
        2025: json.dumps(
            [
                {
                    "Symbol": "SSO",
                    "ExDate": "2025-09-24T00:00:00",
                    "RecordDate": "2025-09-24T00:00:00",
                    "PayableDate": "09/30/2025",
                    "CashDividendPerShare": "0.10",
                },
                {
                    "Symbol": "SSO",
                    "ExDate": "2025-12-24T00:00:00",
                    "RecordDate": "2025-12-24T00:00:00",
                    "PayableDate": "12/31/2025",
                    "CashDividendPerShare": "0.12",
                },
            ]
        ).encode("utf-8"),
    }

    divs, splits, meta = alpaca.load_issuer_actions(
        start=date(2016, 1, 4),
        end=date(2025, 12, 31),
        ssga_bytes=ssga_bytes,
        proshares_splits_bytes=proshares_splits_csv,
        proshares_distributions_by_year={
            year: proshares_by_year.get(year, b"[]") for year in range(2016, 2026)
        },
        cache_dir=tmp_path / "raw_cache",
        spy_eligible_fraction=1.0,
    )

    assert len(splits["BIL"]) == 1
    assert splits["BIL"][0].effective_date == date(2017, 11, 30)
    assert splits["BIL"][0].split_from == pytest.approx(2.0)
    assert splits["BIL"][0].split_to == pytest.approx(1.0)
    assert [s.effective_date for s in splits["SSO"]] == [
        date(2020, 8, 18),
        date(2022, 1, 13),
        date(2025, 11, 20),
    ]

    sso_by_ex = {d.ex_date: d for d in divs["SSO"]}
    # 2019-12-24 precedes three 2:1 splits (2 * 2 * 2 = 8x raw nominal cash per share),
    # and its 2020-01-02 year-turn payable advances to 2020-01-03 for v25 close_and_fund.
    assert sso_by_ex[date(2019, 12, 24)].cash_amount == pytest.approx(0.40, abs=1e-12)
    assert sso_by_ex[date(2019, 12, 24)].pay_date == date(2020, 1, 3)
    # 2025-09-24 precedes one 2:1 split (2x raw nominal cash per share).
    assert sso_by_ex[date(2025, 9, 24)].cash_amount == pytest.approx(0.20, abs=1e-12)
    # 2025-12-24 is after all splits (1x).
    assert sso_by_ex[date(2025, 12, 24)].cash_amount == pytest.approx(0.12, abs=1e-12)

    # Zero-amount BIL dividend is omitted; positive SSGA rows remain nominal.
    assert [d.cash_amount for d in divs["BIL"]] == [pytest.approx(0.035), pytest.approx(0.066)]
    assert divs["SPY"][0].eligible_fraction == pytest.approx(1.0)
    assert meta["sso_split_count"] == 3


def test_select_settled_eval_end_trims_unsettled_and_60d_qualified() -> None:
    """Eval end trims before any distribution whose pay_date or 60d QDI window exceeds capture."""
    import b5_c8_hist_alpaca as alpaca
    import b5_c8_hist_ledger as hist

    sessions = _nyse_days("2026-09-01", "2026-12-22")
    divs = {
        "SPY": [
            hist.HistoricalDividend(
                ex_date=date(2026, 9, 18),
                pay_date=date(2026, 10, 30),
                cash_amount=1.80,
                issuer="state_street",
                eligible_fraction=1.0,
                ordinary=1.80,
                tax_basis="modeled_ssga_spy_qdi",
            ),
            hist.HistoricalDividend(
                ex_date=date(2026, 12, 18),
                pay_date=date(2027, 1, 29),
                cash_amount=1.90,
                issuer="state_street",
                eligible_fraction=1.0,
                ordinary=1.90,
                tax_basis="modeled_ssga_spy_qdi",
            ),
        ],
        "BIL": [],
    }
    # 2026-12-18 has pay_date 2027-01-29 > 2026-12-22, so eval_end trims to 2026-12-17.
    c8_end = alpaca.select_settled_eval_end(
        sessions, divs, eval_start=date(2026, 9, 2), require_60d_for_qualified=False
    )
    assert c8_end == date(2026, 12, 17)

    # Capture ends 2026-11-10: 2026-09-18 + 60d = 2026-11-17 > 2026-11-10 -> trim before Sep 18.
    short_sessions = [d for d in sessions if d <= date(2026, 11, 10)]
    b5_end = alpaca.select_settled_eval_end(
        short_sessions, divs, eval_start=date(2026, 9, 2), require_60d_for_qualified=True
    )
    assert b5_end == date(2026, 9, 17)


def test_run_alpaca_replay_records_fractional_split_block_and_runs_post_split(
    tmp_path: Path,
) -> None:
    """Full 2016 B5 v26 fractional reverse-split block is recorded and post-split B5 runs."""
    import b5_c8_hist_alpaca as alpaca
    import b5_c8_hist_ledger as hist

    # Span 2016-01-04 through 2019-03-01 (~795 sessions): enough for 273 warm-up both from 2016
    # and from 2017-12-01 (post BIL 2017-11-30 reverse split).
    sessions = _nyse_days("2016-01-04", "2019-03-01")
    bars = {
        "SPY": [
            hist.HistoricalBar(d, 200.0 + i * 0.1, 200.5 + i * 0.1, "alpaca_sip_raw")
            for i, d in enumerate(sessions)
        ],
        "SSO": [
            hist.HistoricalBar(d, 60.0 + i * 0.05, 60.2 + i * 0.05, "alpaca_sip_raw")
            for i, d in enumerate(sessions)
        ],
        "BIL": [
            hist.HistoricalBar(
                d,
                45.7 if d < date(2017, 11, 30) else 91.4,
                45.71 if d < date(2017, 11, 30) else 91.42,
                "alpaca_sip_raw",
            )
            for d in sessions
        ],
    }
    divs: dict[str, list[hist.HistoricalDividend]] = {"SPY": [], "SSO": [], "BIL": []}
    splits = {"SPY": [], "SSO": [], "BIL": [alpaca.bil_reverse_split()]}

    invocations: list[list[str]] = []

    def fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        invocations.append(list(cmd))
        out_idx = cmd.index("--out") + 1
        out_path = Path(cmd[out_idx])
        script = Path(cmd[1]).name
        if script == "run.py" and "b5_full_2016" in str(out_path):
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="ValueError: A split producing fractional shares is unsupported\n",
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"stub_script": script, "ok": True}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    bundle = alpaca.prepare_alpaca_ledgers(
        tmp_path / "work",
        bars=bars,
        dividends=divs,
        splits=splits,
        spy_eligible_fraction=1.0,
    )
    # Flat B5 pins must match the two-key schema expected by b5-volatility-overlay/code/run.py.
    for flat_pin_path in (bundle.b5_full_flat_pin_file, bundle.b5_post_split_flat_pin_file):
        flat_pin = json.loads(flat_pin_path.read_text(encoding="utf-8"))
        assert set(flat_pin) == {"record_count", "final_record_sha256"}

    # Prefix must end strictly before eval_start for both full and post-split B5 windows.
    post_prefix = json.loads(bundle.b5_post_split_prefix_file.read_text(encoding="utf-8"))
    assert len(post_prefix["sessions"]) == 273
    assert date.fromisoformat(post_prefix["sessions"][-1]) < bundle.b5_post_split_eval_start
    assert date.fromisoformat(post_prefix["sessions"][0]) == date(2017, 12, 1)

    report = alpaca.run_alpaca_replay(bundle, subprocess_runner=fake_runner)
    assert len(invocations) == 3
    assert report["b5_full_2016"]["status"] == "blocked_fractional_reverse_split"
    assert "fractional shares" in report["b5_full_2016_block_reason"]
    assert report["b5_post_split"]["status"] == "ok"
    assert report["b5_post_split"]["payload"]["ok"] is True
    assert report["c8"]["status"] == "ok"
    assert report["c8"]["payload"]["ok"] is True

    # Must refuse writing inside data/b5_option_a or data/c8_option_a.
    with pytest.raises(ValueError, match="live prospective Option A"):
        alpaca.prepare_alpaca_ledgers(
            tmp_path / "data" / "b5_option_a" / "bad",
            bars=bars,
            dividends=divs,
            splits=splits,
        )


def test_cli_help() -> None:
    """CLI --help exits cleanly without reading .env or touching the network."""
    script = ROOT / "research/allocation/b5-c8-historical-backtests/code/b5_c8_hist_alpaca.py"
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith("APCA_") and key != "MASSIVE_API_KEY"
    }
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--start" in proc.stdout
    assert "--end" in proc.stdout
    assert "--out" in proc.stdout
    assert "--spy-eligible-fraction" in proc.stdout
