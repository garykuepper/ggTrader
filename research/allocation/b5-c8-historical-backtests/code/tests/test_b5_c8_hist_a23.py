"""Tests for the historical A23 (2007-2026) close-only B5/C8 capture builder and CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas_market_calendars as mcal
import pytest

from ggTrader.lab.etf_capture import _verified_blob, ledger_pin, verify_ledger
from ggTrader.utils.study import bootstrap

ROOT = bootstrap(__file__)

import b5_c8_hist_a23 as a23  # noqa: E402

pytestmark = pytest.mark.study


def _nyse_days(start: str, end: str) -> list[date]:
    """Return ordered NYSE trading session dates between start and end inclusive."""
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return [ts.date() for ts in schedule.index]


def _write_a23_fixture(
    a23_dir: Path,
    sessions: list[date],
    *,
    spy_divs: dict[date, float] | None = None,
    sso_divs: dict[date, float] | None = None,
    bil_divs: dict[date, float] | None = None,
    bil_start_idx: int = 0,
    sso_start_idx: int = 0,
) -> Path:
    """Create a synthetic A23 input directory with valid MANIFEST.json checksums."""
    a23_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "SPY.csv": (sessions, 85.0, 0.05, spy_divs or {}),
        "SSO.csv": (sessions[sso_start_idx:], 22.0, 0.02, sso_divs or {}),
        "BIL.csv": (sessions[bil_start_idx:], 91.50, 0.001, bil_divs or {}),
    }
    manifest: dict[str, dict[str, object]] = {}
    for filename, (sym_days, base_px, step, divs) in specs.items():
        lines = ["date,Close,Dividends"]
        for idx, day in enumerate(sym_days):
            close_px = base_px + idx * step
            div_amt = divs.get(day, 0.0)
            lines.append(f"{day.isoformat()},{close_px:.6f},{div_amt:.6f}")
        csv_path = a23_dir / filename
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest[filename] = {
            "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "rows": len(sym_days),
            "first": sym_days[0].isoformat(),
            "last": sym_days[-1].isoformat(),
        }
    (a23_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return a23_dir


def test_a23_builder_verifies_sha256_before_loading(tmp_path: Path) -> None:
    """Loader verifies MANIFEST.json SHA-256 digests and fails immediately on tampering."""
    sessions = _nyse_days("2024-01-02", "2024-01-19")
    a23_dir = _write_a23_fixture(
        tmp_path / "a23_inputs",
        sessions,
        spy_divs={sessions[2]: 1.50},
        sso_divs={sessions[3]: 0.12},
        bil_divs={sessions[4]: 0.35},
    )

    prices, dividends, metadata = a23.load_a23_verified_inputs(a23_dir)
    assert set(prices) == {"SPY", "SSO", "BIL"}
    assert len(prices["SPY"]) == len(sessions)
    assert len(dividends["SPY"]) == 1
    assert dividends["SPY"][0].pay_date == sessions[2] + timedelta(days=7)
    assert metadata["fill_convention"] == "close_to_close_split_normalized"
    assert metadata["seen_dates_diagnostic"] is True

    # Tamper with SSO.csv without updating MANIFEST.json -> must raise ValueError immediately.
    sso_csv = a23_dir / "SSO.csv"
    sso_csv.write_text(
        sso_csv.read_text(encoding="utf-8").replace("22.000000", "99.000000", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        a23.load_a23_verified_inputs(a23_dir)


def test_a23_builder_emits_no_duplicate_splits_and_tags_close_convention(
    tmp_path: Path,
) -> None:
    """A23 builder emits zero splits, open==close, 273-close prefix, and safe eval bounds."""
    # Span 2008-01-02 .. 2009-04-01 (> 300 NYSE sessions) so BIL starts after SPY warm-up
    # and exercises 2008-2009 BIL historical_unqualified_ordinary labeling + end-window trim.
    sessions = _nyse_days("2008-01-02", "2009-04-01")
    assert len(sessions) >= 300
    bil_start_idx = 280  # 281 closes ending at sessions[280], leaving 273 ending at first_prior
    sso_start_idx = 5

    late_spy_ex = sessions[-5]  # within 60 days of sessions[-1] -> must trim eval_end before it
    early_spy_ex = sessions[20]
    sso_ex = sessions[25]
    bil_2008_ex = sessions[283]

    a23_dir = _write_a23_fixture(
        tmp_path / "a23_inputs",
        sessions,
        spy_divs={early_spy_ex: 1.15, late_spy_ex: 1.89},
        sso_divs={sso_ex: 0.09},
        bil_divs={bil_2008_ex: 0.056},
        bil_start_idx=bil_start_idx,
        sso_start_idx=sso_start_idx,
    )

    prices, dividends, metadata = a23.load_a23_verified_inputs(a23_dir)
    assert metadata["fill_convention"] == "close_to_close_split_normalized"
    assert metadata["seen_dates_diagnostic"] is True
    for symbol in ("SPY", "SSO", "BIL"):
        for bar in prices[symbol]:
            assert bar.open_price == bar.close_price
            assert bar.source_tag == "close_to_close_split_normalized"

    assert len(dividends["BIL"]) == 1
    bil_div = dividends["BIL"][0]
    assert bil_div.tax_basis == "historical_unqualified_ordinary"
    assert bil_div.eligible_fraction == 0.0
    assert bil_div.ordinary == pytest.approx(bil_div.cash_amount)
    assert bil_div.pay_date == bil_2008_ex + timedelta(days=7)

    work_dir = tmp_path / "work"
    spec = a23.prepare_a23_ledgers(a23_dir, work_dir)
    assert spec.metadata["fill_convention"] == "close_to_close_split_normalized"
    assert spec.metadata["seen_dates_diagnostic"] is True
    assert spec.b5_eval_start == sessions[bil_start_idx + 1]
    assert spec.b5_eval_end < late_spy_ex
    assert spec.c8_eval_end < late_spy_ex

    # Verify B5 flat pin and zero synthetic splits in both B5 and C8 ledgers.
    b5_flat_pin = json.loads(spec.b5_flat_pin_file.read_text(encoding="utf-8"))
    b5_records = verify_ledger(spec.b5_ledger_root, expected_pin=b5_flat_pin)
    assert b5_flat_pin == ledger_pin(b5_records)
    assert not any(rec["record_kind"] == "split" for rec in b5_records)

    c8_sidecar = json.loads(spec.c8_pin_file.read_text(encoding="utf-8"))
    c8_records = verify_ledger(spec.c8_ledger_root, expected_pin=c8_sidecar["ledger_pin"])
    assert not any(rec["record_kind"] == "split" for rec in c8_records)

    for root_dir, records in ((spec.b5_ledger_root, b5_records), (spec.c8_ledger_root, c8_records)):
        price_records = [rec for rec in records if rec["record_kind"] == "price"]
        assert price_records
        for rec in price_records[:10]:
            payload = json.loads(_verified_blob(root_dir, rec))
            assert payload["o"] == payload["c"]
            assert payload["source_tag"] == "close_to_close_split_normalized"

    # Verify 273-close SPY calibration prefix ends strictly before b5_eval_start.
    prefix_payload = json.loads(spec.b5_prefix_file.read_text(encoding="utf-8"))
    assert len(prefix_payload["sessions"]) == 273
    assert len(prefix_payload["returns"]) == 272
    assert date.fromisoformat(prefix_payload["sessions"][-1]) < spec.b5_eval_start
    assert date.fromisoformat(prefix_payload["sessions"][-1]) == sessions[bil_start_idx]

    # Live prospective Option A paths must be rejected.
    with pytest.raises(ValueError, match="prospective"):
        a23.prepare_a23_ledgers(a23_dir, tmp_path / "data" / "b5_option_a" / "bad")


def test_cli_help() -> None:
    """Running b5_c8_hist_a23.py --help succeeds cleanly without touching data or network."""
    script = (
        ROOT
        / "research"
        / "allocation"
        / "b5-c8-historical-backtests"
        / "code"
        / "b5_c8_hist_a23.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--a23-dir" in proc.stdout
    assert "--work-dir" in proc.stdout
    assert "--out" in proc.stdout
