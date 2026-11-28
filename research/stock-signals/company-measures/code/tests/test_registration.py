"""Verify the registered family and evaluation window."""

import re

import pytest

from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


def test_registration_family_size_matches_measures() -> None:
    text = (study_dir(__file__) / "2026-11-28-company-measures-brief.md").read_text()
    section = text.split("## 1. Question and measures")[1].split("## 2.")[0]
    names = re.findall(r"`([^`]+)`", section.split("`ret_60_12`")[0])
    assert len(names) == 11
    assert len(set(names)) == 11
    assert f"family_size: {len(names) * 2 * 3}" in text
    assert "eval_start: 2001-02-01" in text
    assert "eval_end: 2023-12-29" in text
