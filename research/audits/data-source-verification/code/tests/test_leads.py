"""Test partial-lead coverage and the audit's download failure path."""

import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import pytest
from leads import SKIPPED, LeadPlan, _vix_checks, lead_plans, run_lead

pytestmark = pytest.mark.study


def test_lead_plans_cover_phase3_ids() -> None:
    """Keep every partial lead in the run exactly once."""
    plans = lead_plans()
    assert {plan.lead_id for plan in plans} == {
        "cboe-vix3m",
        "chicagofed-nfci",
        "wikimedia-pageviews",
        "equitai-pit-scores",
        "finzdata-2008-delisted",
        "meliodaz-daily-crsp",
        "dolthub-options",
        "options-dataset-hist",
        "gdelt-v2",
        "brauer-fx-etf-pdf",
        "peru-gdp-zenodo",
    }
    assert len(plans) == 11
    assert all(plan.questions for plan in plans)


def test_skipped_records_reason() -> None:
    """Keep the previously held CRSP dump out of the download targets."""
    reason = SKIPPED["meliodaz-crsp-68-24"]
    assert "held" in reason
    assert "crsp_data_dump_daily.csv" in reason
    assert not any("crsp_data_dump_daily.csv" in plan.targets for plan in lead_plans())


@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_run_lead_respects_access_status(tmp_path: Path, status: int) -> None:
    """Stop the lead on access refusal and continue past a missing file."""
    targets = ("https://example.org/blocked.csv", "https://example.org/available.csv")
    content = b"date,symbol,close\n2020-01-01,A,1\n2020-01-03,A,2\n2020-01-03,A,3\n"
    calls = []

    def opener(request: Request, timeout: float) -> BytesIO:
        assert timeout > 0
        assert request.get_header("User-agent") == "ggTrader-data-audit/1.0"
        calls.append(request.full_url)
        blocked = request.full_url == targets[0]
        stream = BytesIO(b"" if blocked else content)
        stream.status = status if blocked else 200
        stream.headers = {"Content-Type": "text/csv"}
        return stream

    result = run_lead(
        LeadPlan("test", "http", targets, "csv", ("coverage",)), tmp_path, opener=opener
    )
    missing = result["downloads"][0]
    assert missing["http_status"] == status
    assert missing["sha256"] == ""
    assert not Path(missing["path"]).exists()
    if status != 404:
        assert calls == [targets[0]]
        assert missing["error"] == f"blocked:HTTP {status}"
        assert "remaining_targets" in result["not_downloaded"]
        return
    assert calls == list(targets)
    assert result["downloads"][1]["complete"]
    profile = result["profiles"]["available.csv"]
    assert profile["rows"] == 3
    assert profile["duplicate_keys"] == 1
    assert profile["distinct_symbols"] == 1
    assert profile["date_max"] == "2020-01-03"


def test_yahoo_monthly_bars_do_not_enter_daily_comparison(tmp_path: Path) -> None:
    """Yahoo may silently respond with a different frequency than requested."""
    cboe = tmp_path / "VIX3M_History.csv"
    cboe.write_text("DATE,CLOSE\n2020-01-02,14.5\n", encoding="utf-8")
    yahoo = tmp_path / "yahoo-vix3m.json"
    yahoo.write_text(
        json.dumps(
            {
                "chart": {
                    "result": [
                        {
                            "meta": {"dataGranularity": "1mo"},
                            "timestamp": [1577961000],
                            "indicators": {"quote": [{"close": [15.5]}]},
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    checks = _vix_checks({cboe.name: cboe, yahoo.name: yahoo})
    assert "close_comparison" not in checks
    assert checks["yahoo_comparison_unavailable"] == "Expected 1d observations, got 1mo."
