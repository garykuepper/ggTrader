"""Tests for the free-data-lead-audit study: write the failing test first."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.study

MODULE = importlib.import_module("free_data_lead_audit")


def test_run_study_is_defined() -> None:
    assert callable(MODULE.run_study)
