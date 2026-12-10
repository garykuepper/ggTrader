"""Tests for native-catalog data-discovery calibration probes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import scripts.calibrate_data_discovery as cal


def test_evaluate_blind_kaggle_hit_matches_crsp_fields() -> None:
    hits = [{"ref": "user/us-stocks-crsp", "title": "CRSP US Daily 1968-2024"}]
    files = ["CRSP.parquet", "DSENAMES.csv"]
    assert cal.evaluate_blind_kaggle_hit(hits, files) is True


def test_evaluate_blind_kaggle_hit_rejects_unrelated_hits() -> None:
    hits = [{"ref": "user/sp500-news", "title": "S&P 500 Headlines"}]
    files = ["news.csv"]
    assert cal.evaluate_blind_kaggle_hit(hits, files) is False


def test_probe_kaggle_datasets_parses_csv_and_never_downloads() -> None:
    csv_out = "ref,title,size,lastUpdated,downloadCount,voteCount,usabilityRating\n"
    csv_out += "owner/crsp-data,CRSP Daily,1GB,2025-01-01,100,10,1.0\n"
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = cal.probe_kaggle_datasets("PERMNO DLRET")
    cmd = mock_run.call_args.args[0]
    assert "download" not in cmd
    assert res.ok is True
    assert res.hits[0]["ref"] == "owner/crsp-data"


def test_probe_kaggle_files_strips_next_page_token_preamble() -> None:
    csv_out = (
        "Next Page Token = abc123\nname,size,creationDate\ndaily_crsp.parquet,1024,2025-05-31\n"
    )
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = cal.probe_kaggle_files("meliodaz/daily-crsp-df")
    assert res.ok is True
    assert res.hits[0]["name"] == "daily_crsp.parquet"


def test_probe_kaggle_handles_missing_cli() -> None:
    with patch("scripts.calibrate_data_discovery.subprocess.run", side_effect=FileNotFoundError):
        res = cal.probe_kaggle_datasets("CRSP.parquet")
    assert res.ok is False
    assert res.error is not None


def test_probe_kaggle_handles_nonzero_exit() -> None:
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 1
        mock_run.return_value.stdout = ""
        mock_run.return_value.stderr = "401 Unauthorized"
        res = cal.probe_kaggle_datasets("PERMNO DLRET")
    assert res.ok is False
    assert "401" in (res.error or "")


def test_probe_datacite_handles_malformed_json() -> None:
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.read.return_value = b"{not-json"
    with patch("scripts.calibrate_data_discovery.urllib.request.urlopen", return_value=resp):
        res = cal.probe_datacite("Anomaly-Driven Demand replication")
    assert res.ok is False
    assert res.error is not None


def test_probe_http_endpoint_handles_network_error(tmp_path: Path) -> None:
    with patch(
        "scripts.calibrate_data_discovery.urllib.request.urlopen",
        side_effect=OSError("down"),
    ):
        res = cal.probe_http_endpoint("eia-wti", "https://example.invalid")
    assert res.ok is False
    assert "down" in (res.error or "")
    assert tmp_path.exists()
