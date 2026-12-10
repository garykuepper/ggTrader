"""Check the audit driver's JSON output."""

import json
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
