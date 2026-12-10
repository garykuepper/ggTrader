"""Tests for the B5 Option A Massive Basic + State Street pilot and collector."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from urllib.request import Request
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import b5_option_a_pilot
import pytest
from volatility_signal import EASTERN, compute_prefix_sha256, nyse_sessions_between

from ggTrader.lab.etf_capture import CaptureError, verify_ledger
from ggTrader.lab.massive_c8_client import MassiveBasicClient

pytestmark = pytest.mark.study


def _bar(day: date, open_price: float, close_price: float) -> dict[str, Any]:
    """Build a synthetic Massive adjusted=false daily aggregate bar."""
    eastern_midnight = datetime.combine(day, time(0), EASTERN)
    return {
        "t": int(eastern_midnight.timestamp() * 1000),
        "o": open_price,
        "c": close_price,
        "adjusted": False,
    }


def _empty_ssga_workbook() -> bytes:
    """Build a minimal valid State Street workbook with zero distribution rows."""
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
    for value in headers:
        ET.SubElement(ET.SubElement(strings, "si"), "t").text = value
    sheet = ET.Element("worksheet", xmlns=namespace)
    rows = ET.SubElement(sheet, "sheetData")
    row = ET.SubElement(rows, "row", r="1")
    for idx, column in enumerate("ABCDEFGH"):
        cell = ET.SubElement(row, "c", r=f"{column}1", t="s")
        ET.SubElement(cell, "v").text = str(idx)
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
        archive.writestr("xl/sharedStrings.xml", ET.tostring(strings))
    return output.getvalue()


def test_b5_pilot_build_prefix_dry_run_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = nyse_sessions_between(date(2025, 10, 1), date(2026, 12, 9))
    window = sessions[-278:]
    start, end = window[0], window[-1]
    spy_bars = [
        _bar(day, 500.0 + idx * 0.25, 500.5 + idx * 0.25 + (idx % 3) * 0.1)
        for idx, day in enumerate(window)
    ]
    bil_bars = [_bar(day, 91.5, 91.51) for day in window]
    wb = _empty_ssga_workbook()
    fake_secret = "fake-massive-secret-do-not-leak"
    env_file = tmp_path / ".env"
    env_file.write_text(f"MASSIVE_API_KEY={fake_secret}\n")

    def fake_urlopen(request: Request, *, timeout: float = 30.0) -> io.BytesIO:
        url = request.full_url
        if "ssga.com" in url:
            return io.BytesIO(wb)
        assert request.get_header("Authorization") == f"Bearer {fake_secret}"
        if "/range/" in url and "/SPY/" in url:
            return io.BytesIO(json.dumps({"adjusted": False, "results": spy_bars}).encode())
        if "/range/" in url and "/BIL/" in url:
            return io.BytesIO(json.dumps({"adjusted": False, "results": bil_bars}).encode())
        return io.BytesIO(json.dumps({"results": []}).encode())

    monkeypatch.setattr(
        b5_option_a_pilot,
        "MassiveBasicClient",
        lambda api_key: MassiveBasicClient(
            api_key,
            urlopen_fn=fake_urlopen,
            sleep_fn=lambda _: None,
            monotonic_fn=lambda: 0.0,
        ),
    )
    monkeypatch.setattr(
        "ggTrader.lab.massive_c8_client.urlopen",
        fake_urlopen,
    )
    monkeypatch.setattr(b5_option_a_pilot, "fetch_ssga_workbook", lambda **_: wb)

    ledger_root = tmp_path / "b5_ledger"
    out_json = tmp_path / "pilot_summary.json"
    prefix_out = tmp_path / "frozen_prefix.json"

    rc = b5_option_a_pilot.main(
        [
            "--mode",
            "capture-and-dry-run",
            "--start",
            start.isoformat(),
            "--end",
            end.isoformat(),
            "--ledger-root",
            str(ledger_root),
            "--env-file",
            str(env_file),
            "--opening-wealth",
            "10000",
            "--frozen-prefix-out",
            str(prefix_out),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    raw_summary = out_json.read_text()
    assert fake_secret not in raw_summary
    summary = json.loads(raw_summary)
    probe = summary["calibration_prefix_probe"]
    assert probe["pilot_prefix"]["close_count"] == 273
    assert probe["pilot_prefix"]["return_count"] == 272
    assert probe["trailing_baseline_prefix"]["last_session"] == end.isoformat()
    assert probe["post_prefix_scored_sessions_available"] == 5
    assert summary["live_clean_window"]["opening_wealth"] == 10000.0
    assert set(summary["live_clean_window"]["arms"]) == {
        "monthly_75_25",
        "spy_buy_hold",
        "overlay",
    }
    assert "daily_marks" not in json.dumps(summary["live_clean_window"])

    prefix_data = json.loads(prefix_out.read_text())
    assert len(prefix_data["sessions"]) == 273
    assert len(prefix_data["returns"]) == 272
    assert prefix_data["sha256"] == compute_prefix_sha256(
        [date.fromisoformat(s) for s in prefix_data["sessions"]],
        prefix_data["returns"],
    )

    with pytest.raises(CaptureError, match="vendor-derived"):
        b5_option_a_pilot._refuse_tracked_prefix_path(
            b5_option_a_pilot.ROOT / "research" / "allocation" / "bad_prefix.json"
        )


def test_b5_pilot_morning_and_evening_pending_today_phases(tmp_path: Path) -> None:
    d1, d2 = date(2026, 12, 9), date(2026, 12, 10)
    wb = _empty_ssga_workbook()
    bars_by_call = {
        ("SPY", d2): [_bar(d1, 600.0, 601.0)],
        ("BIL", d2): [_bar(d1, 91.5, 91.5)],
    }

    def open_massive(request: Request, *, timeout: float = 30.0) -> io.BytesIO:
        url = request.full_url
        if "/range/" in url:
            ticker = "SPY" if "/SPY/" in url else "BIL"
            return io.BytesIO(
                json.dumps({"adjusted": False, "results": bars_by_call[(ticker, d2)]}).encode()
            )
        return io.BytesIO(json.dumps({"results": []}).encode())

    client = MassiveBasicClient(
        "test-only",
        urlopen_fn=open_massive,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )
    ledger_root = tmp_path / "prospective"

    # Evening run when d2 bar is still pending falls back to d1 prices cleanly
    pin1, recon1, _, pending1 = b5_option_a_pilot._capture_b5(
        ledger_root,
        d1,
        d2,
        client,
        None,
        phase="evening",
        allow_pending_today=True,
        urlopen_fn=lambda *_, **__: io.BytesIO(wb),
    )
    assert pending1 is True
    assert recon1["end"] == d1.isoformat()
    assert recon1["action_end"] == d2.isoformat()

    # Morning run captures d2 actions + d1 fallback prices without error
    pin2, recon2, _, pending2 = b5_option_a_pilot._capture_b5(
        ledger_root,
        d1,
        d2,
        client,
        pin1,
        phase="morning",
        urlopen_fn=lambda *_, **__: io.BytesIO(wb),
    )
    assert pending2 is True
    assert pin2 == pin1
    records = verify_ledger(ledger_root, expected_pin=pin2)
    assert any(
        r["record_kind"] == "action_coverage" and r["source_id"] == f"distribution:{d2.isoformat()}"
        for r in records
    )
