"""Check the audit driver's JSON output."""

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from ggTrader.utils.study import bootstrap, load_driver, study_dir

bootstrap(__file__)

import osap_overlap as oo  # noqa: E402
import probe_leads as pl  # noqa: E402

pytestmark = pytest.mark.study


def test_main_writes_summary_json_with_mocked_probes(tmp_path: Path) -> None:
    """Write both probe results to the requested directory."""
    audit_run = load_driver(study_dir(__file__) / "code" / "run.py")
    fake_lead = pl.LeadProbeResult(
        lead_id="vix3m",
        family="macro",
        downloadable=True,
        status="HTTP 200",
        columns=["DATE", "CLOSE"],
        sample_rows=5,
        date_span="2007-2026",
        size_info="100 KB",
        verdict="Downloadable + Has Needed Fields",
    )
    fake_overlap = oo.OverlapSummary(
        10, 10, 2, 2, 2, 10, 10, 10, 100.0, 100.0, 0, 0, 202412, 5, ["BM"]
    )
    with (
        patch.object(audit_run, "probe_all_leads", return_value=[fake_lead]),
        patch.object(audit_run, "compute_osap_crsp_overlap", return_value=fake_overlap),
    ):
        rc = audit_run.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    payload = json.loads((tmp_path / "_summary.json").read_text(encoding="utf-8"))
    assert payload["leads"][0]["lead_id"] == "vix3m"
    assert payload["osap_overlap"]["matched_sec_months"] == 10


@pytest.mark.parametrize("error", [OSError("cannot read input"), KeyError("permno")])
def test_main_preserves_remote_evidence_on_overlap_error(tmp_path: Path, error: Exception) -> None:
    """Save the remote probe evidence and report local failures with exit code 1."""
    audit_run = load_driver(study_dir(__file__) / "code" / "run.py")
    fake_lead = pl.LeadProbeResult(
        lead_id="vix3m",
        family="macro",
        downloadable=True,
        status="HTTP 200",
        columns=["DATE", "CLOSE"],
        sample_rows=5,
        date_span="2007-2026",
        size_info="100 KB",
        verdict="Downloadable + Has Needed Fields",
    )
    with (
        patch.object(audit_run, "probe_all_leads", return_value=[fake_lead]),
        patch.object(audit_run, "compute_osap_crsp_overlap", side_effect=error),
    ):
        rc = audit_run.main(["--out-dir", str(tmp_path)])

    assert rc == 1
    payload = json.loads((tmp_path / "_summary.json").read_text(encoding="utf-8"))
    assert payload["osap_overlap"] is None
    assert payload["osap_overlap_error"] == f"{type(error).__name__}: {error}"
    assert payload["leads"] == [asdict(fake_lead)]


def test_main_skips_probes_with_missing_paths(tmp_path: Path) -> None:
    """Write a skipped summary without requiring either input file."""
    audit_run = load_driver(study_dir(__file__) / "code" / "run.py")
    with patch.object(audit_run, "probe_all_leads", side_effect=AssertionError("remote probe")):
        rc = audit_run.main(
            [
                "--skip-remote",
                "--skip-osap",
                "--osap-path",
                str(tmp_path / "missing-osap.parquet"),
                "--crsp-path",
                str(tmp_path / "missing-crsp.parquet"),
                "--out-dir",
                str(tmp_path),
            ]
        )

    assert rc == 0
    payload = json.loads((tmp_path / "_summary.json").read_text(encoding="utf-8"))
    assert payload["leads"] == []
    assert payload["osap_overlap"] is None
    assert payload["remote_skipped"] is True
    assert payload["osap_skipped"] is True


def test_cli_help() -> None:
    """Show usage when the driver is run as a script."""
    driver = study_dir(__file__) / "code" / "run.py"
    result = subprocess.run(
        [sys.executable, str(driver), "--help"], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_import_and_skip_osap_leave_overlap_dependencies_unloaded(tmp_path: Path) -> None:
    """Check import and skip behavior in a fresh Python process."""
    driver = study_dir(__file__) / "code" / "run.py"
    probe = """
import sys
from unittest.mock import patch

from ggTrader.utils.study import load_driver

overlap_modules = {"osap_overlap", "pyarrow"}
driver = load_driver(sys.argv[1])
assert overlap_modules.isdisjoint(sys.modules), overlap_modules.intersection(sys.modules)
with patch.object(driver, "probe_all_leads", side_effect=AssertionError("remote probe")):
    rc = driver.main(["--skip-remote", "--skip-osap", "--out-dir", sys.argv[2]])
assert rc == 0
assert overlap_modules.isdisjoint(sys.modules), overlap_modules.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(driver), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
