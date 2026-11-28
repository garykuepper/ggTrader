"""Check the screen's safety gates before any data access."""

import argparse
from pathlib import Path

import pytest
from cm_run import claim_screen, validate_screen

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
