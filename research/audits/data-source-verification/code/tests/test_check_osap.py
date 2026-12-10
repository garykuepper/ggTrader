"""Check OSAP coverage, lag handling and comparison with small local inputs."""

import math
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.study


@pytest.fixture
def predictors_file(tmp_path: Path) -> Path:
    """Write historical, future and missing predictor values."""
    path = tmp_path / "predictors.parquet"
    pd.DataFrame(
        {
            "permno": [1, 1, 2, 1, 2],
            "yyyymm": [202411, 202501, 202501, 202502, 202502],
            "BM": [0.5, 0.7, float("nan"), 0.7, 1.2],
            "Empty": [float("nan")] * 5,
        }
    ).to_parquet(path, row_group_size=2)
    return path


def test_predictor_coverage_first_last_and_share(predictors_file: Path) -> None:
    from check_osap import coverage_by_year, predictor_coverage

    coverage = predictor_coverage(predictors_file, 202501).set_index("predictor")
    bm = coverage.loc["BM"]
    assert (bm.first_yyyymm, bm.last_yyyymm, bm.nonnull_rows) == (202411, 202501, 2)
    assert bm.nonnull_share == pytest.approx(2 / 3)
    assert pd.isna(coverage.loc["Empty", "first_yyyymm"])
    assert coverage.loc["Empty", "nonnull_rows"] == 0
    years = coverage_by_year(predictors_file, ["BM"], as_of_yyyymm=202501).set_index("year")
    assert years["nonnull_rows"].to_dict() == {2024: 1, 2025: 1}
    assert years["nonnull_share"].to_dict() == {2024: 1.0, 2025: 0.5}


def test_future_rows_reported_separately(predictors_file: Path) -> None:
    from check_osap import future_rows_summary, predictor_coverage, scan_predictors

    bm = predictor_coverage(predictors_file, 202501).set_index("predictor").loc["BM"]
    assert bm.future_nonnull_rows == 2
    assert bm.nonnull_share == pytest.approx(2 / 3)
    summary = future_rows_summary(predictors_file, 202501)
    assert summary["future_rows"] == 2
    assert summary["future_rows_by_month"] == {202502: 2}
    assert summary["last_yyyymm"] == 202502
    scan = scan_predictors(predictors_file, 202501)
    assert scan.future_values["same_as_last_historical_month"] == 1
    assert scan.future_values["different_from_last_historical_month"] == 0
    assert scan.future_values["no_value_in_last_historical_month"] == 1


def test_future_values_different_from_the_last_historical_month(
    tmp_path: Path, predictors_file: Path
) -> None:
    """Count a changed future value against the same stock's last historical value."""
    from check_osap import scan_predictors

    path = tmp_path / "changed.parquet"
    frame = pd.read_parquet(predictors_file)
    frame.loc[frame["permno"].eq(1) & frame["yyyymm"].eq(202502), "BM"] = 0.8
    frame.to_parquet(path)

    scan = scan_predictors(path, 202501)

    assert scan.future_values["different_from_last_historical_month"] == 1
    assert scan.future_values["same_as_last_historical_month"] == 0


def test_future_values_without_any_historical_month(predictors_file: Path) -> None:
    """Count every filled future value even when the comparison month does not exist."""
    from check_osap import scan_predictors

    scan = scan_predictors(predictors_file, 202410)

    assert scan.future_values == {
        "same_as_last_historical_month": 0,
        "different_from_last_historical_month": 0,
        "no_value_in_last_historical_month": 4,
    }
    assert scan.annual.empty
    assert scan.coverage["first_yyyymm"].isna().all()


def test_earliest_usable_adds_lag_across_year_end() -> None:
    from check_osap import earliest_usable_yyyymm

    assert earliest_usable_yyyymm(202411, 3) == 202502
    assert earliest_usable_yyyymm(202411, 0) == 202411
    with pytest.raises(ValueError, match="month"):
        earliest_usable_yyyymm(202413, 3)


def test_lag_table_covers_every_predictor_column(predictors_file: Path, tmp_path: Path) -> None:
    from check_osap import (
        load_lag_table,
        predictor_coverage,
        predictor_names,
        summarize_lags,
        validate_lag_coverage,
    )

    path = tmp_path / "lag.csv"
    path.write_text(
        "predictor,documented_lag_months,source_locator,lag_class\n"
        "BM,6,Example page 2,documented\n"
        "Empty,,,undocumented\n",
        encoding="utf-8",
    )
    table = load_lag_table(path)
    validate_lag_coverage(table, predictor_names(predictors_file))
    assert table["predictor"].tolist() == ["BM", "Empty"]
    assert table.loc[0, "documented_lag_months"] == 6
    assert pd.isna(table.loc[1, "documented_lag_months"])
    summary = summarize_lags(table, predictor_coverage(predictors_file, 202501))
    annual = summary["classes"]["documented"]
    assert annual["documented_lags_months"] == [6]
    assert annual["first_labeled_yyyymm"] == 202411
    assert annual["earliest_verified_usable_yyyymm"] is None
    with pytest.raises(ValueError, match="Empty"):
        validate_lag_coverage(table.iloc[:1], predictor_names(predictors_file))


@pytest.mark.parametrize(
    ("lag_class", "locator", "error"),
    [
        ("ownership_input_lag", "Example page 2", "lag_class"),
        ("assumed", "Example page 2", "assumed"),
    ],
)
def test_lag_table_rejects_invalid_class_or_unmarked_assumption(
    tmp_path: Path, lag_class: str, locator: str, error: str
) -> None:
    """Enforce the classification both when loading and when validating a DataFrame."""
    from check_osap import load_lag_table, validate_lag_coverage

    path = tmp_path / "lag.csv"
    path.write_text(
        f"predictor,documented_lag_months,source_locator,lag_class\nBM,6,{locator},{lag_class}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=error):
        load_lag_table(path)
    with pytest.raises(ValueError, match=error):
        validate_lag_coverage(pd.read_csv(path), ["BM"])


def test_compare_with_mcgill_reports_correlation() -> None:
    from check_osap import choose_comparison_pairs, compare_with_mcgill

    pairs, overlap = choose_comparison_pairs(
        ["OScore", "BMdec", "BM"], ["be_me", "o_score", "market_equity"]
    )
    assert overlap == {"OScore": "o_score"}
    assert pairs == {"BM": "be_me", "BMdec": "be_me", "OScore": "o_score"}
    osap = pd.DataFrame(
        {
            "permno": [1, 1, 2, 3],
            "yyyymm": [202411, 202501, 202501, 202501],
            "BM": [1.0, 2.0, 99.0, 100.0],
            "OScore": [float("nan"), 3.0, 1.0, 2.0],
        }
    )
    mcgill = pd.DataFrame(
        {
            "permno": [2, 1, 1, 4],
            "yyyymm": [202501, 202501, 202411, 202501],
            "be_me": [float("nan"), 4.0, 2.0, 1.0],
            "o_score": [2.0, float("inf"), 1.0, 3.0],
        }
    )
    result = compare_with_mcgill(osap, mcgill, {"BM": "be_me", "OScore": "o_score"})
    by_predictor = result.set_index("osap_predictor")
    assert by_predictor.loc["BM", "shared_rows"] == 2
    assert by_predictor.loc["BM", "correlation"] == pytest.approx(1.0)
    assert by_predictor.loc["OScore", "shared_rows"] == 1
    assert math.isnan(by_predictor.loc["OScore", "correlation"])


def test_audit_captures_provenance_before_writing_outputs(
    tmp_path: Path, predictors_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit's generated files must not affect its recorded Git state."""
    import json
    from typing import Any

    import check_osap
    import runmeta

    from ggTrader.utils.manifest import sha256_file

    (tmp_path / "MANIFEST.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "name": predictors_file.name,
                        "url": "https://example.invalid/resolve/"
                        + "a" * 40
                        + "/predictors.parquet",
                        "sha256": sha256_file(predictors_file),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "osap_lag_table.csv").write_text(
        "predictor,documented_lag_months,source_locator,lag_class\n"
        "BM,,,undocumented\n"
        "Empty,,,undocumented\n",
        encoding="utf-8",
    )

    def binding(root: Path) -> dict[str, Any]:
        return {"git_dirty": any(tmp_path.glob("osap_coverage_*.csv"))}

    def comparisons(path: Path, names: list[str], count: int) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(check_osap, "OSAP_PATH", predictors_file)
    monkeypatch.setattr(check_osap, "_read_comparisons", comparisons)
    monkeypatch.setattr(runmeta, "binding", binding)

    check_osap.run_osap(tmp_path)

    results = json.loads((tmp_path / "_osap_check.json").read_text(encoding="utf-8"))
    assert results["provenance"]["git_dirty"] is False
    assert (tmp_path / "osap_coverage_by_predictor.csv").is_file()
    assert (tmp_path / "osap_coverage_by_year.csv").is_file()
