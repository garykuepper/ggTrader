"""Check the non-consuming screen smoke harness."""

import json

import cm_run
import cm_smoke
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.study


def test_smoke_runs_real_six_cell_simulation(tmp_path, monkeypatch):
    """Exercise the ledger and JSON output with a small synthetic tape."""
    dates = pd.to_datetime(["2001-01-31", "2001-02-01", "2023-11-30", "2023-12-01", "2023-12-29"])
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0, 14.0]}, index=dates)
    inputs = {
        "close": close,
        "frame": pd.DataFrame(
            {
                "date": [dates[0]],
                "permno": [1],
                "shrcd": [10],
                "exchcd": [1],
                "prc": [10.0],
                "ret_12_1": [1.0],
            }
        ),
        "release": pd.DataFrame(
            {
                "permno": [1],
                "symbol": ["A"],
                "kind": ["spell"],
                "first_date": [dates[0]],
                "last_date": [dates[-1]],
            }
        ),
        "spans": pd.DataFrame(),
        "spy": pd.Series([11.0, 12.0, 13.0, 14.0], index=dates[1:]),
        "provenance": {"stamp": pd.Timestamp("2020-01-01", tz="UTC"), "count": np.int64(2)},
        "spy_provenance": {},
    }
    monkeypatch.setattr(cm_run, "screen_inputs", lambda: inputs)
    monkeypatch.setattr(cm_run, "validate_calendar", lambda *args: None)
    path = cm_smoke.run_smoke(tmp_path, {"ret_12_1": True})
    data = json.loads(path.read_text())
    assert len(data["result"]["cells"]) == 6
    assert data["result"]["provenance"]["data_release"]["count"] == 2
    assert data["result"]["provenance"]["data_release"]["stamp"].endswith("+00:00")
    assert "trades" not in data["result"]["cells"][0]
    assert "trades" in data["details"][0]["cells"][0]
    assert not list(tmp_path.glob("_screen*"))


def test_spy_validation_rejects_missing_dates():
    """The shared comparison rejects an incomplete SPY window."""
    with pytest.raises(ValueError, match="SPY does not cover"):
        cm_run.screen_comparison({"spy": pd.Series([1.0], index=pd.to_datetime([cm_run.START]))})


def test_invalid_cells_rejected():
    """Missing or non-finite cells cannot pass the smoke check."""
    with pytest.raises(ValueError, match="missing or duplicate"):
        cm_smoke.check_cells("ret_12_1", [])
