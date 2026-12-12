"""Tests for the B5 Option A Massive Basic + State Street pilot and collector."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.request import Request
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import b5_option_a_pilot
import b5_volatility_overlay
import pytest
from volatility_signal import EASTERN, compute_prefix_sha256, nyse_sessions_between

from ggTrader.lab.etf_capture import (
    CaptureError,
    _verify_ledger,
    capture_raw,
    ledger_pin,
    verify_ledger,
)
from ggTrader.lab.etf_provider_adapter import _B5_ISSUERS, resolve_b5_session_bundles
from ggTrader.lab.etf_provider_contract import parse_ssga_distributions_xlsx
from ggTrader.lab.massive_c8_client import MassiveBasicClient, capture_option_a_window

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


def _ssga_workbook(spy_rows: tuple[tuple[str, str, str, float], ...] = ()) -> bytes:
    """Build a valid State Street workbook with optional SPY distribution rows."""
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
    shared_vals = list(headers) + ["SPY"]
    for ex_s, rec_s, pay_s, _ in spy_rows:
        shared_vals.extend([ex_s, rec_s, pay_s])
    strings = ET.Element("sst", xmlns=namespace)
    for value in shared_vals:
        ET.SubElement(ET.SubElement(strings, "si"), "t").text = value
    sheet = ET.Element("worksheet", xmlns=namespace)
    rows = ET.SubElement(sheet, "sheetData")
    header_row = ET.SubElement(rows, "row", r="1")
    for idx, column in enumerate("ABCDEFGH"):
        cell = ET.SubElement(header_row, "c", r=f"{column}1", t="s")
        ET.SubElement(cell, "v").text = str(idx)
    for row_idx, (_, _, _, div_amt) in enumerate(spy_rows, start=2):
        base = 9 + (row_idx - 2) * 3
        spec = {
            "A": ("s", 8),
            "B": ("s", base),
            "C": ("s", base + 1),
            "D": ("s", base + 2),
            "E": ("n", div_amt),
            "F": ("n", 0.0),
            "G": ("n", 0.0),
            "H": ("inlineStr", "Quarterly"),
        }
        r = ET.SubElement(rows, "row", r=str(row_idx))
        for col, (kind, val) in spec.items():
            c = ET.SubElement(r, "c", r=f"{col}{row_idx}", t=kind)
            if kind == "inlineStr":
                ET.SubElement(ET.SubElement(c, "is"), "t").text = str(val)
            else:
                ET.SubElement(c, "v").text = str(val)
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
        archive.writestr("xl/sharedStrings.xml", ET.tostring(strings))
    return output.getvalue()


def test_b5_pilot_dry_run_sidecar_paths_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    sessions = nyse_sessions_between(date(2025, 10, 1), date(2026, 12, 9))
    window = sessions[-278:]
    start, end = window[0], window[-1]
    spy_bars = [
        _bar(day, 500.0 + idx * 0.25, 500.5 + idx * 0.25 + (idx % 3) * 0.1)
        for idx, day in enumerate(window)
    ]
    bil_bars = [_bar(day, 91.5, 91.51) for day in window]
    wb = _ssga_workbook()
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
    monkeypatch.setattr("ggTrader.lab.massive_c8_client.urlopen", fake_urlopen)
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
            "--historical-market-clock",
            "--frozen-prefix-out",
            str(prefix_out),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    summary = json.loads(out_json.read_text())
    probe = summary["calibration_prefix_probe"]
    assert probe["pilot_prefix"]["close_count"] == 273
    assert probe["pilot_prefix"]["return_count"] == 272
    assert probe["trailing_baseline_prefix"]["last_session"] == end.isoformat()
    assert probe["post_prefix_scored_sessions_available"] == 5
    assert summary["live_clean_window"]["opening_wealth"] == 10000.0
    assert (
        summary["live_clean_window"]["input_provenance"]["clock_mode"]
        == "reclocked_historical_pilot"
    )
    assert set(summary["live_clean_window"]["arms"]) == {
        "monthly_75_25",
        "spy_buy_hold",
        "overlay",
    }
    assert "daily_marks" not in json.dumps(summary["live_clean_window"])
    ssga_sha = summary["reconciliation"]["ssga_workbook_sha256"]
    assert (ledger_root / "issuer" / f"ssga-{ssga_sha[:12]}.xlsx").exists()

    # Sidecar pin is written automatically and subsequent capture enforces it against rollback
    sidecar = tmp_path / "b5_ledger-latest.json"
    assert sidecar.exists()
    assert json.loads(sidecar.read_text())["ledger_pin"] == summary["ledger_pin"]
    tampered_pin = tmp_path / "tampered-pin.json"
    tampered_pin.write_text(json.dumps({"record_count": 1, "final_record_sha256": "0" * 64}))
    with pytest.raises(CaptureError, match="external ledger pin"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "capture",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--ledger-pin",
                str(tampered_pin),
                "--env-file",
                str(env_file),
            ]
        )

    prefix_data = json.loads(prefix_out.read_text())
    assert len(prefix_data["sessions"]) == 273
    assert len(prefix_data["returns"]) == 272
    assert prefix_data["sha256"] == compute_prefix_sha256(
        [date.fromisoformat(s) for s in prefix_data["sessions"]],
        prefix_data["returns"],
    )

    # Verify missing explicit pin path, existing unpinned ledger, and out==pin collision reject
    with pytest.raises(CaptureError, match="explicit --ledger-pin does not exist"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "capture",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--ledger-pin",
                str(tmp_path / "typo-pin.json"),
                "--env-file",
                str(env_file),
            ]
        )
    with pytest.raises(CaptureError, match="out must differ from the sidecar pin"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "capture",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--out",
                str(sidecar),
                "--env-file",
                str(env_file),
            ]
        )
    saved_sidecar = sidecar.read_bytes()
    for bad_payload in (
        {"ledger_pin": None},
        {"record_count": 2, "final_record_sha256": "a" * 64, "extra": 1},
    ):
        sidecar.write_text(json.dumps(bad_payload))
        with pytest.raises(CaptureError, match="invalid external pin payload"):
            b5_option_a_pilot.main(
                [
                    "--mode",
                    "capture",
                    "--start",
                    start.isoformat(),
                    "--end",
                    end.isoformat(),
                    "--ledger-root",
                    str(ledger_root),
                    "--env-file",
                    str(env_file),
                ]
            )
    sidecar.write_bytes(saved_sidecar)
    with pytest.raises(CaptureError, match="must not live inside --ledger-root"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "verify",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--out",
                str(ledger_root / "observations.jsonl"),
                "--env-file",
                str(env_file),
            ]
        )
    with pytest.raises(CaptureError, match="must not live inside --ledger-root"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "dry-run",
                "--ledger-root",
                str(ledger_root),
                "--frozen-prefix-out",
                str(ledger_root / "observations.jsonl"),
            ]
        )
    with pytest.raises(CaptureError, match="frozen-prefix-out must differ"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "dry-run",
                "--ledger-root",
                str(ledger_root),
                "--frozen-prefix-out",
                str(sidecar),
            ]
        )
    sidecar.unlink()
    with pytest.raises(CaptureError, match="existing ledger requires an existing pin file"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "capture",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--env-file",
                str(env_file),
            ]
        )
    sidecar.write_bytes(saved_sidecar)
    # Secret redaction actually masks secret substrings
    redacted = b5_option_a_pilot._redact_secrets(
        {"err": f"bearer {fake_secret}", "items": [fake_secret]}, [fake_secret]
    )
    assert fake_secret not in json.dumps(redacted)
    assert redacted["err"] == "bearer [REDACTED]"

    # Guard tracked repo paths and tracked pilot JSON
    for bad in (
        b5_option_a_pilot.ROOT / "research" / "allocation" / "bad_prefix.json",
        b5_option_a_pilot.ROOT / "src" / "bad_ledger",
    ):
        with pytest.raises(CaptureError, match="vendor-derived"):
            b5_option_a_pilot._require_untracked_b5_path(bad, "test-path")

    with pytest.raises(CaptureError, match="refusing to overwrite"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "capture",
                "--start",
                start.isoformat(),
                "--end",
                end.isoformat(),
                "--ledger-root",
                str(ledger_root),
                "--env-file",
                str(env_file),
                "--out",
                str(b5_option_a_pilot._tracked_pilot_json()),
            ]
        )
    with pytest.raises(CaptureError, match="restricted to --phase full"):
        b5_option_a_pilot.main(
            [
                "--mode",
                "dry-run",
                "--phase",
                "morning",
                "--historical-market-clock",
                "--ledger-root",
                str(ledger_root),
            ]
        )


@pytest.mark.timeout_seconds(900)
def test_b5_frozen_prefix_matches_total_return_with_split_dividend_revision_and_coverage(
    tmp_path: Path,
) -> None:
    sessions = nyse_sessions_between(date(2025, 10, 1), date(2026, 12, 9))[-274:]
    div_day = sessions[100]
    split_day = sessions[150]
    rev_day = sessions[272]
    spy_bars = [_bar(day, 500.0 + idx, 501.0 + idx) for idx, day in enumerate(sessions)]
    bil_bars = [_bar(day, 91.5, 91.51) for day in sessions]

    div_1 = {
        "id": "spy-div-1",
        "ex_dividend_date": div_day.isoformat(),
        "record_date": div_day.isoformat(),
        "pay_date": (div_day.replace(day=min(28, div_day.day + 5))).isoformat(),
        "declaration_date": "2026-01-02",
        "cash_amount": 1.85,
    }
    div_rev_v1 = {
        "id": "spy-div-rev",
        "ex_dividend_date": rev_day.isoformat(),
        "record_date": rev_day.isoformat(),
        "pay_date": (rev_day.replace(day=min(28, rev_day.day + 5))).isoformat(),
        "declaration_date": "2026-01-02",
        "cash_amount": 0.30,
    }
    spy_split = {
        "id": "spy-split-7-3",
        "execution_date": split_day.isoformat(),
        "split_from": 3,
        "split_to": 7,
    }

    wb1 = _ssga_workbook(
        (
            (div_day.strftime("%m/%d/%Y"), div_day.strftime("%m/%d/%Y"), div_1["pay_date"], 1.85),
            (
                rev_day.strftime("%m/%d/%Y"),
                rev_day.strftime("%m/%d/%Y"),
                div_rev_v1["pay_date"],
                0.30,
            ),
        )
    )
    wb_rows = [
        {
            "ticker": "SPY",
            "ex_date": div_day.isoformat(),
            "record_date": div_day.isoformat(),
            "pay_date": div_1["pay_date"],
            "dividend": 1.85,
        },
        {
            "ticker": "SPY",
            "ex_date": rev_day.isoformat(),
            "record_date": rev_day.isoformat(),
            "pay_date": div_rev_v1["pay_date"],
            "dividend": 0.30,
        },
    ]

    ledger_root = tmp_path / "prefix_ledger"
    obs_base = datetime.combine(sessions[-1], time(20, 15), EASTERN).astimezone(timezone.utc)
    # Build direct ledger records where split matches 7:3 and rev_day has a revised record
    previous = None
    for idx, day in enumerate(sessions):
        ts = datetime.combine(day, time(8, 40), EASTERN).astimezone(timezone.utc)
        price_ts = datetime.combine(day, time(20, 15), EASTERN).astimezone(timezone.utc)
        for ticker, bar in (("SPY", spy_bars[idx]), ("BIL", bil_bars[idx])):
            capture_raw(
                ledger_root,
                instrument=ticker,
                record_kind="price",
                source="massive",
                source_id=day.isoformat(),
                observed_at=price_ts,
                raw=json.dumps(
                    {**bar, "session_date": day.isoformat(), "price_basis": "raw"}
                ).encode(),
            )
            split_ev: list[str] = []
            div_ev: list[str] = []
            if ticker == "SPY" and day == split_day:
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="split",
                    source="massive",
                    source_id=spy_split["id"],
                    observed_at=ts,
                    raw=json.dumps(
                        {
                            **spy_split,
                            "ratio": 7 / 3,
                            "effective_date": day.isoformat(),
                            "event_id": spy_split["id"],
                        }
                    ).encode(),
                )
                split_ev = [spy_split["id"]]
            if ticker == "SPY" and day == div_day:
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="distribution",
                    source="massive",
                    source_id=div_1["id"],
                    observed_at=ts,
                    raw=json.dumps(
                        {
                            **div_1,
                            "amount": 1.85,
                            "tax_character": "unknown",
                            "effective_date": day.isoformat(),
                            "event_id": div_1["id"],
                        }
                    ).encode(),
                )
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="payable",
                    source="state_street",
                    source_id=div_1["id"],
                    observed_at=ts,
                    raw=json.dumps(
                        {"event_id": div_1["id"], "pay_date": div_1["pay_date"]}
                    ).encode(),
                )
                div_ev = [div_1["id"]]
            if ticker == "SPY" and day == rev_day:
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="distribution",
                    source="massive",
                    source_id=div_rev_v1["id"],
                    observed_at=ts,
                    raw=json.dumps(
                        {
                            **div_rev_v1,
                            "amount": 0.30,
                            "tax_character": "unknown",
                            "effective_date": day.isoformat(),
                            "event_id": div_rev_v1["id"],
                        }
                    ).encode(),
                )
                # Append a later revision under the SAME event_id AFTER morning coverage was pinned
                later_rev = datetime.combine(day, time(19, 0), EASTERN).astimezone(timezone.utc)
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="distribution",
                    source="massive",
                    source_id=div_rev_v1["id"],
                    observed_at=later_rev,
                    raw=json.dumps(
                        {
                            **div_rev_v1,
                            "cash_amount": 0.31,
                            "amount": 0.31,
                            "tax_character": "unknown",
                            "effective_date": day.isoformat(),
                            "event_id": div_rev_v1["id"],
                        }
                    ).encode(),
                )
                capture_raw(
                    ledger_root,
                    instrument="SPY",
                    record_kind="payable",
                    source="state_street",
                    source_id=div_rev_v1["id"],
                    observed_at=ts,
                    raw=json.dumps(
                        {"event_id": div_rev_v1["id"], "pay_date": div_rev_v1["pay_date"]}
                    ).encode(),
                )
                div_ev = [div_rev_v1["id"]]
            for stream, evs in (("split", split_ev), ("distribution", div_ev)):
                previous = capture_raw(
                    ledger_root,
                    instrument=ticker,
                    record_kind="action_coverage",
                    source="massive",
                    source_id=f"{stream}:{day.isoformat()}",
                    observed_at=ts,
                    raw=json.dumps(
                        {
                            "stream": stream,
                            "start_date": day.isoformat(),
                            "end_date": day.isoformat(),
                            "events": evs,
                            "complete": True,
                        }
                    ).encode(),
                )
    assert previous is not None
    records = _verify_ledger(ledger_root)
    pin = ledger_pin(records)

    # At freeze time (as_of=obs_base), prefix_post uses the $0.31 revision known by freeze time,
    # whereas morning bundles at 09:00 ET see $0.30; all other 271 returns match _total_return.
    prefix_post = b5_option_a_pilot.build_frozen_prefix_from_ledger(
        ledger_root, pin, as_of=obs_base, trailing=False
    )
    rev_prior_close = Decimal(str(spy_bars[271]["c"]))
    rev_close = Decimal(str(spy_bars[272]["c"]))
    assert prefix_post.returns[271] == pytest.approx(
        float((rev_close + Decimal("0.31")) / rev_prior_close - Decimal(1)), rel=0, abs=1e-15
    )

    bundles = resolve_b5_session_bundles(
        ledger_root,
        expected_pin=pin,
        instruments=("SPY", "BIL"),
        sessions=[
            (
                day,
                datetime.combine(day, time(9, 0), EASTERN),
                datetime.combine(day, time(20, 30), EASTERN),
            )
            for day in prefix_post.sessions[1:]
        ],
    )
    prior_close = b5_volatility_overlay.CloseDecision(
        prefix_post.sessions[0],
        datetime.combine(prefix_post.sessions[0], time(20, 30), EASTERN),
        (Decimal(str(spy_bars[0]["c"])), Decimal("91.51")),
        datetime.combine(prefix_post.sessions[0], time(20, 15), EASTERN),
    )
    expected_returns: list[float] = []
    for bundle in bundles:
        expected_returns.append(b5_volatility_overlay._total_return(prior_close, bundle))
        prior_close = b5_volatility_overlay.CloseDecision(
            bundle.session_date,
            bundle.close_decision_at,
            (
                Decimal(str(bundle.prices["SPY"][1])),
                Decimal(str(bundle.prices["BIL"][1])),
            ),
            bundle.close_decision_at,
        )
    for idx in range(len(expected_returns)):
        if idx != 271:
            assert prefix_post.returns[idx] == expected_returns[idx]
    assert later_rev < obs_base

    # Historical re-clocking keeps multiple price/distribution revisions strictly monotonic and
    # pushes even early revisions (e.g. 20:25 ET price or 08:50 ET action) past 20:30 / 09:00 ET.
    early_morning_rev = datetime.combine(sessions[272], time(8, 50), EASTERN).astimezone(
        timezone.utc
    )
    capture_raw(
        ledger_root,
        instrument="SPY",
        record_kind="distribution",
        source="massive",
        source_id="spy-early-rev",
        observed_at=datetime.combine(sessions[271], time(8, 40), EASTERN).astimezone(timezone.utc),
        raw=json.dumps(
            {
                "id": "spy-early-rev",
                "ex_dividend_date": sessions[272].isoformat(),
                "pay_date": "2026-12-20",
                "cash_amount": 0.40,
                "amount": 0.40,
                "tax_character": "unknown",
                "effective_date": sessions[272].isoformat(),
                "event_id": "spy-early-rev",
            }
        ).encode(),
    )
    capture_raw(
        ledger_root,
        instrument="SPY",
        record_kind="distribution",
        source="massive",
        source_id="spy-early-rev",
        observed_at=early_morning_rev,
        raw=json.dumps(
            {
                "id": "spy-early-rev",
                "ex_dividend_date": sessions[272].isoformat(),
                "pay_date": "2026-12-20",
                "cash_amount": 0.42,
                "amount": 0.42,
                "tax_character": "unknown",
                "effective_date": sessions[272].isoformat(),
                "event_id": "spy-early-rev",
            }
        ).encode(),
    )
    # Remove/replace second price test at 20:25 ET (< 20:30 ET!) while initial was 20:20 ET:
    rev_price_root = tmp_path / "reclock_2025"
    for r in _verify_ledger(ledger_root):
        if r["source_id"] != "spy-early-rev":
            obs = datetime.fromisoformat(r["observed_at_utc"])
            if (
                r["record_kind"] == "price"
                and r["instrument"] == "SPY"
                and r["source_id"] == sessions[272].isoformat()
            ):
                obs = datetime.combine(sessions[272], time(20, 20), EASTERN).astimezone(
                    timezone.utc
                )
            capture_raw(
                rev_price_root,
                instrument=r["instrument"],
                record_kind=r["record_kind"],
                source=r["source"],
                source_id=r["source_id"],
                observed_at=obs,
                raw=b5_option_a_pilot._verified_blob(ledger_root, r),
            )
    rev_price_2025 = datetime.combine(sessions[272], time(20, 25), EASTERN).astimezone(timezone.utc)
    capture_raw(
        rev_price_root,
        instrument="SPY",
        record_kind="price",
        source="massive",
        source_id=sessions[272].isoformat(),
        observed_at=rev_price_2025,
        raw=json.dumps(
            {
                **spy_bars[272],
                "c": float(spy_bars[272]["c"]) + 0.25,
                "session_date": sessions[272].isoformat(),
                "price_basis": "raw",
            }
        ).encode(),
    )
    pin_with_dup = ledger_pin(_verify_ledger(rev_price_root))
    reclock_dir = tmp_path / "reclock_dup"
    reclock_pin, rebased_count = b5_option_a_pilot._historical_market_ledger(
        rev_price_root, reclock_dir, pin_with_dup, _verify_ledger(rev_price_root)
    )
    assert rebased_count > 0
    prefix_reclocked = b5_option_a_pilot.build_frozen_prefix_from_ledger(
        reclock_dir, reclock_pin, as_of=obs_base + timedelta(hours=2), trailing=False
    )
    assert len(prefix_reclocked.returns) == 272
    reclock_bundles = resolve_b5_session_bundles(
        reclock_dir,
        expected_pin=reclock_pin,
        instruments=("SPY", "BIL"),
        sessions=[
            (
                sessions[272],
                datetime.combine(sessions[272], time(9, 0), EASTERN),
                datetime.combine(sessions[272], time(20, 30), EASTERN),
            )
        ],
    )
    # Initial 20:30 ET bundle still sees original close and $0.30 morning dividend.
    assert reclock_bundles[0].prices["SPY"][1] == spy_bars[272]["c"]
    assert reclock_bundles[0].morning_actions.distributions[0]["per_share"] == 0.30

    # Verify early-morning 08:50 ET distribution revision was also pushed past 09:00 ET
    early_act_reclock_dir = tmp_path / "reclock_early_act"
    early_pin, _ = b5_option_a_pilot._historical_market_ledger(
        ledger_root,
        early_act_reclock_dir,
        ledger_pin(_verify_ledger(ledger_root)),
        _verify_ledger(ledger_root),
    )
    early_dist_revs = [
        r
        for r in _verify_ledger(early_act_reclock_dir)
        if r["record_kind"] == "distribution" and r["source_id"] == "spy-early-rev"
    ]
    assert len(early_dist_revs) == 2
    assert datetime.fromisoformat(early_dist_revs[0]["observed_at_utc"]) <= datetime.combine(
        sessions[272], time(9, 0), EASTERN
    ).astimezone(timezone.utc)
    assert datetime.fromisoformat(early_dist_revs[1]["observed_at_utc"]) > datetime.combine(
        sessions[272], time(9, 0), EASTERN
    ).astimezone(timezone.utc)

    # Cutoff before the 273rd close fails closed instead of silently reading future prices
    early_cutoff = datetime.combine(sessions[-2], time(15, 0), EASTERN).astimezone(timezone.utc)
    with pytest.raises(CaptureError):
        b5_option_a_pilot.build_frozen_prefix_from_ledger(
            ledger_root, pin, as_of=early_cutoff, prefix_end=sessions[-2]
        )

    # Missing action_coverage fails closed on build_frozen_prefix_from_ledger
    no_cov_root = tmp_path / "no_cov_ledger"
    for idx, day in enumerate(sessions[:273]):
        price_ts = datetime.combine(day, time(20, 15), EASTERN).astimezone(timezone.utc)
        for ticker, bar in (("SPY", spy_bars[idx]), ("BIL", bil_bars[idx])):
            capture_raw(
                no_cov_root,
                instrument=ticker,
                record_kind="price",
                source="massive",
                source_id=day.isoformat(),
                observed_at=price_ts,
                raw=json.dumps(
                    {**bar, "session_date": day.isoformat(), "price_basis": "raw"}
                ).encode(),
            )
    no_cov_pin = ledger_pin(_verify_ledger(no_cov_root))
    with pytest.raises(CaptureError):
        b5_option_a_pilot.build_frozen_prefix_from_ledger(
            no_cov_root, no_cov_pin, as_of=obs_base, trailing=False
        )

    assert len(parse_ssga_distributions_xlsx(wb1, symbol="SPY")) == len(wb_rows)


def test_b5_pilot_morning_and_evening_fallback_recovery(tmp_path: Path) -> None:
    d1, d2 = date(2026, 12, 9), date(2026, 12, 10)
    wb = _ssga_workbook()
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

    # Simulate d2 evening miss recovered next morning at 08:40 ET (< 09:00 ET fallback cutoff)
    missing_bar_root = tmp_path / "fallback_test"
    for day, obs_at in (
        (d1, datetime.combine(d1, time(8, 40), EASTERN)),
        (d2, datetime.combine(d2, time(8, 40), EASTERN)),
    ):
        for ticker, price in (("SPY", 600.0), ("BIL", 91.5)):
            for stream in ("split", "distribution"):
                capture_raw(
                    missing_bar_root,
                    instrument=ticker,
                    record_kind="action_coverage",
                    source="massive",
                    source_id=f"{stream}:{day.isoformat()}",
                    observed_at=obs_at.astimezone(timezone.utc),
                    raw=json.dumps(
                        {
                            "stream": stream,
                            "start_date": day.isoformat(),
                            "end_date": day.isoformat(),
                            "events": [],
                            "complete": True,
                        }
                    ).encode(),
                )
    capture_option_a_window(
        missing_bar_root,
        start=d1,
        end=d1,
        bars_by_ticker={"SPY": [_bar(d1, 600.0, 601.0)], "BIL": [_bar(d1, 91.5, 91.5)]},
        dividends_by_ticker={"SPY": [], "BIL": []},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=datetime.combine(d1, time(20, 20), EASTERN).astimezone(timezone.utc),
        issuer_distributions={"SPY": [], "BIL": []},
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    # Delayed d1-or-d2 bar recovered at next-day 08:40 ET passes CapturePrices fallback cutoff
    d3 = date(2026, 12, 11)
    cap_fb = capture_option_a_window(
        missing_bar_root,
        start=d1,
        end=d2,
        action_end=d3,
        bars_by_ticker={
            "SPY": [_bar(d1, 600.0, 601.0), _bar(d2, 602.0, 603.0)],
            "BIL": [_bar(d1, 91.5, 91.5), _bar(d2, 91.51, 91.52)],
        },
        dividends_by_ticker={"SPY": [], "BIL": []},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=datetime.combine(d3, time(8, 40), EASTERN).astimezone(timezone.utc),
        issuer_distributions={"SPY": [], "BIL": []},
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    decision_d2 = b5_volatility_overlay.CapturePrices(
        missing_bar_root, cap_fb["ledger_pin"]
    ).decision(d2)
    assert decision_d2.cutoff == datetime.combine(d3, time(9, 0), EASTERN)
    bundles = b5_volatility_overlay.CapturePrices(missing_bar_root, cap_fb["ledger_pin"]).bundles(
        (decision_d2,)
    )
    assert bundles[0].price_decision_at == datetime.combine(d3, time(9, 0), EASTERN).astimezone(
        timezone.utc
    )

    # Late morning action capture after 09:00 ET fails closed at 09:00 ET cutoff
    late_root = tmp_path / "late_morning"
    late_cap = capture_option_a_window(
        late_root,
        start=d1,
        end=d1,
        bars_by_ticker={"SPY": [_bar(d1, 600.0, 601.0)], "BIL": [_bar(d1, 91.5, 91.5)]},
        dividends_by_ticker={"SPY": [], "BIL": []},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=datetime.combine(d1, time(9, 1), EASTERN).astimezone(timezone.utc),
        issuer_distributions={"SPY": [], "BIL": []},
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    with pytest.raises(CaptureError):
        resolve_b5_session_bundles(
            late_root,
            expected_pin=late_cap["ledger_pin"],
            instruments=("SPY", "BIL"),
            sessions=(
                (
                    d1,
                    datetime.combine(d1, time(9, 0), EASTERN),
                    datetime.combine(d1, time(20, 30), EASTERN),
                ),
            ),
        )


def test_b5_ssga_snapshot_conflict_aborts_before_append_and_pin_recovery(tmp_path: Path) -> None:
    d1 = date(2026, 12, 9)
    wb = _ssga_workbook()
    wb_sha = b5_option_a_pilot.hashlib.sha256(wb).hexdigest()
    root = tmp_path / "snap_ledger"
    cap = capture_option_a_window(
        root,
        start=d1,
        end=d1,
        bars_by_ticker={"SPY": [_bar(d1, 600.0, 601.0)], "BIL": [_bar(d1, 91.5, 91.5)]},
        dividends_by_ticker={"SPY": [], "BIL": []},
        splits_by_ticker={"SPY": [], "BIL": []},
        observed_at=datetime.combine(d1, time(20, 20), EASTERN).astimezone(timezone.utc),
        issuer_distributions={"SPY": [], "BIL": []},
        issuer_splits=(),
        issuers=_B5_ISSUERS,
    )
    obs_before = (root / "observations.jsonl").read_bytes()

    # Corrupt cached workbook on disk -> capture must abort before appending any ledger rows
    issuer_dir = root / "issuer"
    issuer_dir.mkdir(parents=True, exist_ok=True)
    (issuer_dir / f"ssga-{wb_sha[:12]}.xlsx").write_bytes(b"corrupted")

    def open_massive(request: Request, *, timeout: float = 30.0) -> io.BytesIO:
        if "/range/" in request.full_url:
            return io.BytesIO(
                json.dumps({"adjusted": False, "results": [_bar(d1, 600.0, 601.0)]}).encode()
            )
        return io.BytesIO(json.dumps({"results": []}).encode())

    client = MassiveBasicClient(
        "test-only",
        urlopen_fn=open_massive,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )
    with pytest.raises(CaptureError, match="workbook snapshot hash mismatch"):
        b5_option_a_pilot._capture_b5(
            root,
            d1,
            d1,
            client,
            cap["ledger_pin"],
            urlopen_fn=lambda *_, **__: io.BytesIO(wb),
        )
    assert (root / "observations.jsonl").read_bytes() == obs_before

    # Interrupted pin recovery accepts strictly extending head and rejects truncated prefix
    pre_pin = cap["ledger_pin"]
    capture_raw(
        root,
        instrument="SPY",
        record_kind="action_coverage",
        source="massive",
        source_id=f"distribution:{date(2026, 12, 10).isoformat()}",
        observed_at=datetime.combine(date(2026, 12, 10), time(8, 40), EASTERN).astimezone(
            timezone.utc
        ),
        raw=json.dumps(
            {
                "stream": "distribution",
                "start_date": "2026-12-10",
                "end_date": "2026-12-10",
                "events": [],
                "complete": True,
            }
        ).encode(),
    )
    recovered = b5_option_a_pilot._recover_interrupted_pin(root, pre_pin)
    assert recovered["record_count"] == pre_pin["record_count"] + 1
    with pytest.raises(CaptureError, match="not advanced beyond expected_pin"):
        b5_option_a_pilot._recover_interrupted_pin(root, recovered)
    with pytest.raises(CaptureError, match="invalid zero-record prefix digest"):
        b5_option_a_pilot._recover_interrupted_pin(
            root, {"record_count": 0, "final_record_sha256": "1" * 64}
        )
    empty_pin = b5_option_a_pilot.ledger_pin([])
    assert b5_option_a_pilot._recover_interrupted_pin(root, empty_pin) == recovered
    with pytest.raises(CaptureError, match="not a valid ledger prefix"):
        b5_option_a_pilot._recover_interrupted_pin(
            root, {"record_count": 2, "final_record_sha256": "0" * 64}
        )
    with pytest.raises(CaptureError, match="not advanced beyond expected_pin"):
        b5_option_a_pilot._recover_interrupted_pin(
            root, {"record_count": pre_pin["record_count"] + 5, "final_record_sha256": "0" * 64}
        )
