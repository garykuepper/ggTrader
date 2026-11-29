"""Check the non-consuming screen smoke harness."""

import json
from pathlib import Path

import cm_run
import cm_smoke
import numpy as np
import pandas as pd
import pandas_market_calendars as market_calendars
import pytest

pytestmark = pytest.mark.study


def test_smoke_runs_real_six_cell_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the ledger and JSON output with a small synthetic tape."""
    dates = (
        market_calendars.get_calendar("NYSE")
        .valid_days("2001-01-31", "2023-12-29")
        .tz_localize(None)
    )
    close = pd.DataFrame({"A": np.linspace(10.0, 14.0, len(dates))}, index=dates)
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
        "spy": pd.Series(np.linspace(11.0, 14.0, len(dates) - 1), index=dates[1:]),
        "provenance": {"stamp": pd.Timestamp("2020-01-01", tz="UTC"), "count": np.int64(2)},
        "spy_provenance": {},
    }
    monkeypatch.setattr(cm_run, "screen_inputs", lambda: inputs)
    path = cm_smoke.run_smoke(tmp_path, {"ret_12_1": True})
    data = json.loads(path.read_text())
    assert len(data["cells"]) == 6
    assert data["provenance"]["data_release"]["count"] == 2
    assert data["provenance"]["data_release"]["stamp"].endswith("+00:00")
    assert "trades" not in data["cells"][0]
    detail = json.loads(next(tmp_path.glob("cm-smoke-*-ret_12_1.json")).read_text())
    assert "trades" in detail["cells"][0]
    assert not list(tmp_path.glob("_screen*"))


def test_spy_validation_rejects_missing_dates() -> None:
    """The shared comparison rejects an incomplete SPY window."""
    with pytest.raises(ValueError, match="SPY does not cover"):
        cm_run.screen_comparison({"spy": pd.Series([1.0], index=pd.to_datetime([cm_run.START]))})


def test_invalid_cells_rejected() -> None:
    """Missing or non-finite cells cannot pass the smoke check."""
    with pytest.raises(ValueError, match="missing or duplicate"):
        cm_smoke.check_cells("ret_12_1", [])


def test_nonfinite_headline_rejected() -> None:
    cells = [
        dict(
            measure="x",
            cost=cost,
            dead_stock_loss=loss,
            **{key: float("nan") for key in cm_smoke.HEADLINE},
        )
        for cost in cm_run.COSTS
        for loss in cm_run.LOSSES
    ]
    with pytest.raises(ValueError, match="non-finite"):
        cm_smoke.check_cells("x", cells)
