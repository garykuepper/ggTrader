"""Check the screen's safety gates before any data access."""

import argparse
from pathlib import Path

import pandas as pd
import pytest
from cm_run import claim_screen, naive_dates, validate_screen

pytestmark = pytest.mark.study


def args(path: Path) -> argparse.Namespace:
    return argparse.Namespace(eval_start="2001-02-01", eval_end="2023-12-29", out=path)


def test_claim_blocks_second_run(tmp_path: Path) -> None:
    claim = tmp_path / "screen.claim"
    claim_screen(claim)
    with pytest.raises(SystemExit, match="claimed"):
        claim_screen(claim)


def test_refuses_dirty_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cm_run.git_dirty", lambda: True)
    with pytest.raises(SystemExit, match="dirty"):
        validate_screen(args(tmp_path / "out.json"))


def test_refuses_dates_not_equal_to_registration(tmp_path: Path) -> None:
    request = args(tmp_path / "out.json")
    request.eval_end = "2023-12-28"
    with pytest.raises(SystemExit, match="dates"):
        validate_screen(request)


def test_screen_refuses_without_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cm_run import require_proof

    monkeypatch.setattr("cm_run.git_dirty", lambda: False)
    with pytest.raises(SystemExit, match="proof"):
        require_proof(None, "abc", "hash")


def test_every_registered_measure_has_six_cells() -> None:
    from cm_run import COSTS, LOSSES, MEASURES, cell_grid

    grid = cell_grid()
    assert len(grid) == 66
    assert all(sum(item[0] == measure for item in grid) == 6 for measure in MEASURES)
    assert len(COSTS) == 2 and len(LOSSES) == 3


def test_synthetic_selection_and_stale_stock_never_bought() -> None:
    import pandas as pd
    from cm_run import plan_measure

    dates = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"])
    close = pd.DataFrame(10.0, index=dates, columns=["a", "b", "c"])
    spans = pd.DataFrame(
        {
            "symbol": ["a", "b", "c"],
            "permno": [1, 2, 3],
            "kind": ["placeholder"] * 3,
            "first_date": pd.to_datetime(["2019-01-01"] * 3),
            "last_date": pd.to_datetime(["2021-01-01"] * 3),
        }
    )
    rows = pd.DataFrame(
        {
            "permno": [1, 2, 3, 1, 2],
            "date": pd.to_datetime(
                ["2020-01-31", "2020-01-31", "2019-12-01", "2020-02-28", "2020-02-28"]
            ),
            "shrcd": [10] * 5,
            "exchcd": [1] * 5,
            "prc": [10] * 5,
            "x": [1, 2, 100, 4, 3],
        }
    )
    steps, coverage = plan_measure(
        rows,
        "x",
        True,
        close,
        spans,
        top_n=1,
        first_decision="2020-01-31",
        last_decision="2020-02-28",
    )
    assert [step.targets for step in steps] == [{"b": 1.0}, {"a": 1.0}]
    assert [step.date for step in steps] == [dates[1], dates[3]]
    assert all("c" not in step.targets for step in steps)
    assert coverage[0]["ranked"] == 2


def test_synthetic_selection_executes_through_tax_ledger() -> None:
    import pandas as pd
    from cm_ledger_run import TaxParams, run_book
    from cm_run import plan_measure

    dates = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02", "2020-03-31"])
    close = pd.DataFrame(10.0, index=dates, columns=["a", "b", "c"])
    spans = pd.DataFrame(
        {
            "symbol": ["a", "b", "c"],
            "permno": [1, 2, 3],
            "kind": ["placeholder"] * 3,
            "first_date": pd.to_datetime(["2019-01-01"] * 3),
            "last_date": pd.to_datetime(["2021-01-01"] * 3),
        }
    )
    rows = pd.DataFrame(
        {
            "permno": [1, 2, 3, 1, 2],
            "date": pd.to_datetime(
                ["2020-01-31", "2020-01-31", "2019-12-01", "2020-02-28", "2020-02-28"]
            ),
            "shrcd": [10] * 5,
            "exchcd": [1] * 5,
            "prc": [10] * 5,
            "x": [1, 2, 100, 4, 3],
        }
    )
    steps, _ = plan_measure(
        rows,
        "x",
        True,
        close,
        spans,
        top_n=1,
        first_decision="2020-01-31",
        last_decision="2020-02-28",
    )
    ends = pd.Series([], dtype="datetime64[ns]", index=pd.Index([], dtype=object))
    book = run_book(
        close,
        steps,
        ends,
        close,
        params=TaxParams(0.24, 0.15),
        one_way_cost=0,
        start="2020-02-03",
        end="2020-03-31",
        successors=frozenset(),
    )
    buys = [(t.date, t.symbol) for t in book.trades if t.qty > 0]
    assert buys == [(dates[1], "b"), (dates[3], "a")]


def test_screen_writes_six_results_for_every_measure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace

    import cm_run
    import pandas as pd

    from ggTrader.data import bars

    monkeypatch.setattr(cm_run, "git_dirty", lambda: False)
    monkeypatch.setattr(cm_run, "git_sha", lambda root: "commit")
    monkeypatch.setattr(cm_run, "rule_hash", lambda: "hash")
    monkeypatch.setattr(cm_run, "require_proof", lambda *a: None)
    monkeypatch.setattr(cm_run, "study_dir", lambda _: tmp_path)
    monkeypatch.setattr(bars, "connect_readonly", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cm_run.cm_inputs.bars_reader, "read_linked_drift", lambda *a: [])
    days = pd.to_datetime(["2001-02-01", "2023-12-29"])
    spy = pd.Series([10.0, 20.0], index=days)
    monkeypatch.setattr(
        cm_run,
        "screen_inputs",
        lambda: {
            "spy": spy,
            "close": pd.DataFrame(index=days),
            "provenance": {},
            "spy_provenance": {},
        },
    )
    monkeypatch.setattr(cm_run, "validate_calendar", lambda *a: None)
    monkeypatch.setattr(cm_run, "run_spy", lambda *a, **k: object())
    monkeypatch.setattr(cm_run.study, "_cell", lambda _: {})
    monkeypatch.setattr(
        cm_run,
        "simulate_measure",
        lambda inputs, measure, high: (
            [
                {
                    "measure": measure,
                    "cost": c,
                    "dead_stock_loss": loss,
                    "trades": [{"symbol": "a"}],
                    "account_value_daily": [["2001-02-01", 100]],
                    "after_tax_final": 100,
                }
                for c in cm_run.COSTS
                for loss in cm_run.LOSSES
            ],
            [],
        ),
    )
    request = args(tmp_path / "screen.json")
    request.regression_proof = tmp_path / "proof.json"
    cm_run.run_screen(request)
    result = json.loads(request.out.read_text())
    assert result["status"] == "complete"
    assert len(result["cells"]) == 66
    assert all(sum(c["measure"] == m for c in result["cells"]) == 6 for m in cm_run.MEASURES)

    assert all("trades" not in c and "account_value_daily" not in c for c in result["cells"])
    for measure in cm_run.MEASURES:
        detail = json.loads((tmp_path / f"_screen_detail_{measure}.json").read_text())
        assert detail["measure"] == measure
        assert len(detail["cells"]) == 6
        assert all(c["trades"] and c["account_value_daily"] for c in detail["cells"])
        assert all(c["after_tax_final"] == 100 for c in detail["cells"])


def test_refuses_existing_detail_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cm_run

    monkeypatch.setattr(cm_run, "git_dirty", lambda: False)
    (tmp_path / "_screen_detail_ret_12_1.json").write_text("existing")
    with pytest.raises(SystemExit, match="detail"):
        cm_run.validate_screen(args(tmp_path / "screen.json"))


def test_naive_dates_makes_utc_spy_comparable_to_registration() -> None:
    """A UTC-stamped SPY series must pass the registered start and end date checks."""
    index = pd.DatetimeIndex(["2001-02-01", "2001-02-02"], tz="UTC")
    series = pd.Series([1.0, 2.0], index=index)
    assert series.index[0] != pd.Timestamp("2001-02-01")
    fixed = naive_dates(series)
    assert fixed.index.tz is None
    assert fixed.index[0] == pd.Timestamp("2001-02-01")
    assert fixed.index.equals(pd.DatetimeIndex(["2001-02-01", "2001-02-02"]))


def test_tied_scores_choose_lowest_permno_independent_of_row_order() -> None:
    from cm_run import plan_measure

    dates = pd.to_datetime(["2020-01-31", "2020-02-03"])
    close = pd.DataFrame(10.0, index=dates, columns=["a", "b"])
    spans = pd.DataFrame(
        {
            "symbol": ["a", "b"],
            "permno": [1, 2],
            "kind": ["spell"] * 2,
            "first_date": [dates[0]] * 2,
            "last_date": [dates[1]] * 2,
        }
    )
    rows = pd.DataFrame(
        {
            "permno": [2, 1],
            "date": [dates[0]] * 2,
            "shrcd": [10] * 2,
            "exchcd": [1] * 2,
            "prc": [10] * 2,
            "x": [1.0] * 2,
        }
    )

    def pick(frame: pd.DataFrame) -> dict:
        steps, _ = plan_measure(
            frame,
            "x",
            True,
            close,
            spans,
            top_n=1,
            first_decision="2020-01-31",
            last_decision="2020-01-31",
        )
        return steps[0].targets

    assert pick(rows) == pick(rows.iloc[::-1]) == {"a": 1.0}


def test_plan_accepts_utc_stock_index() -> None:
    from cm_run import plan_measure

    dates = pd.to_datetime(["2020-01-31", "2020-02-03"], utc=True)
    close = pd.DataFrame({"a": [10.0, 11.0]}, index=dates)
    rows = pd.DataFrame(
        {
            "permno": [1],
            "date": [pd.Timestamp("2020-01-31")],
            "shrcd": [10],
            "exchcd": [1],
            "prc": [10.0],
            "x": [1.0],
        }
    )
    spans = pd.DataFrame(
        {
            "permno": [1],
            "symbol": ["a"],
            "kind": ["spell"],
            "first_date": [pd.Timestamp("2020-01-01")],
            "last_date": [pd.Timestamp("2020-12-31")],
        }
    )
    steps, _ = plan_measure(
        rows, "x", True, close, spans, first_decision="2020-01-31", last_decision="2020-01-31"
    )
    assert steps[0].targets == {"a": 1.0}


def test_rank_scores_excludes_infinity() -> None:
    from cm_signals import rank_scores

    frame = pd.DataFrame(
        {
            "permno": [1, 2, 3],
            "date": [pd.Timestamp("2020-01-31")] * 3,
            "x": [float("inf"), float("-inf"), 1.0],
        }
    )
    assert rank_scores(frame, "x", True, pd.Timestamp("2020-01-31")).to_dict() == {3: 1.0}


def test_screen_inputs_normalizes_utc_loader_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import cm_run

    from ggTrader.data import bars

    utc = pd.Timestamp("2001-01-31", tz="UTC")
    frame = pd.DataFrame({"date": [utc], "permno": [1]})
    release = pd.DataFrame(
        {"permno": [1], "symbol": ["a"], "first_date": [utc], "last_date": [utc]}
    )
    close = pd.DataFrame({"a": [10.0]}, index=pd.DatetimeIndex([utc]))
    spans = pd.DataFrame({"last_date": [utc]})
    monkeypatch.setattr(cm_run, "load_mcgill_frame", lambda *args: frame.copy())
    monkeypatch.setattr(bars, "connect_readonly", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        cm_run.cm_inputs.bars_reader, "read_release_spans", lambda *args: release.copy()
    )
    monkeypatch.setattr(
        cm_run.cm_inputs.bars_reader,
        "read_close_batched",
        lambda *args, **kwargs: (close.copy(), spans.copy()),
    )
    monkeypatch.setattr(
        bars,
        "load_bars",
        lambda *args, **kwargs: SimpleNamespace(
            close=close.rename(columns={"a": "SPY"}), provenance={}
        ),
    )
    inputs = cm_run.screen_inputs()
    assert inputs["close"].index.tz is None
    for key, column in [
        ("frame", "date"),
        ("release", "first_date"),
        ("release", "last_date"),
        ("spans", "last_date"),
    ]:
        assert inputs[key][column].dt.tz is None
