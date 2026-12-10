"""Tests for native-catalog data-discovery calibration probes."""

from __future__ import annotations

import http.client
from pathlib import Path
from unittest.mock import MagicMock, patch

import scripts.calibrate_data_discovery as cal


def test_evaluate_blind_kaggle_hit_matches_crsp_fields() -> None:
    hits = [{"ref": "user/us-stocks-crsp", "title": "CRSP US Daily 1968-2024"}]
    files_by_ref = {"user/us-stocks-crsp": ["CRSP.parquet", "DSENAMES.csv"]}
    assert cal.evaluate_blind_kaggle_hit(hits, files_by_ref) is True


def test_evaluate_blind_kaggle_hit_rejects_unrelated_hits() -> None:
    hits = [{"ref": "user/sp500-news", "title": "S&P 500 Headlines"}]
    files_by_ref = {"user/sp500-news": ["news.csv"]}
    assert cal.evaluate_blind_kaggle_hit(hits, files_by_ref) is False


def test_evaluate_blind_kaggle_hit_rejects_crispr_therapeutics() -> None:
    hits = [
        {
            "ref": "nitirajkulkarni/crsp-stock-performance",
            "title": "Dataset: CRISPR Therapeutics AG (CRSP) Stock Performance",
        }
    ]
    files_by_ref = {"nitirajkulkarni/crsp-stock-performance": ["CRSP_stock_data.csv"]}
    assert cal.evaluate_blind_kaggle_hit(hits, files_by_ref) is False


def test_evaluate_blind_kaggle_hit_does_not_pool_files_across_refs() -> None:
    hits = [
        {"ref": "nitirajkulkarni/crsp-stock-performance", "title": "CRISPR Therapeutics (CRSP)"},
        {"ref": "other/unrelated", "title": "CRSP Daily Stock Returns"},
    ]
    files_by_ref = {
        "nitirajkulkarni/crsp-stock-performance": ["CRSP_stock_data.csv"],
        "other/unrelated": ["readme.txt"],
    }
    assert cal.evaluate_blind_kaggle_hit(hits, files_by_ref) is False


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


def test_probe_kaggle_files_follows_pagination_and_marks_partial() -> None:
    page1 = "Next Page Token = tok1\nname,size,creationDate\nfile1.csv,100,2025-01-01\n"
    page2 = "Next Page Token = tok2\nname,size,creationDate\ncrsp_daily.parquet,2048,2025-01-01\n"
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=page1, stderr=""),
            MagicMock(returncode=0, stdout=page2, stderr=""),
        ]
        res = cal.probe_kaggle_files("meliodaz/daily-crsp-df", max_pages=2)
    assert res.ok is True
    assert [h["name"] for h in res.hits] == ["file1.csv", "crsp_daily.parquet"]
    assert "partial" in res.summary.lower()
    second_cmd = mock_run.call_args_list[1].args[0]
    assert "--page-token" in second_cmd
    assert "tok1" in second_cmd


def test_probe_kaggle_files_rejects_api_error_line_on_zero_exit() -> None:
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "403 Forbidden - dataset not found\n"
        mock_run.return_value.stderr = ""
        res = cal.probe_kaggle_files("missing/dataset")
    assert res.ok is False
    assert res.error is not None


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


def test_probe_datacite_handles_non_dict_attributes() -> None:
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.read.return_value = b'{"data": [{"id": "10.1/x", "attributes": "unavailable"}]}'
    with patch("scripts.calibrate_data_discovery.urllib.request.urlopen", return_value=resp):
        res = cal.probe_datacite("CRSP")
    assert res.ok is True
    assert res.hits == []


def test_probe_http_endpoint_handles_incomplete_read() -> None:
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.read.side_effect = http.client.IncompleteRead(b"partial")
    with patch("scripts.calibrate_data_discovery.urllib.request.urlopen", return_value=resp):
        res = cal.probe_http_endpoint("sec-nport", "https://example.invalid")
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


def test_openicpsr_is_configured_for_calibration() -> None:
    channels = {ch for ch, _ in cal.HTTP_ENDPOINTS}
    assert "openicpsr-aea" in channels
    assert any("10.3886" in q for q in cal.DATACITE_QUERIES)
