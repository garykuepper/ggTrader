"""Check that the audit refuses an unregistered synthetic date window."""

from pathlib import Path

import pytest
from b5_c8_accounting import run_study

from ggTrader.utils.study import load_driver

pytestmark = pytest.mark.study


def test_rejects_a_different_date_window() -> None:
    """A changed example window must not be mislabeled as the frozen audit."""
    with pytest.raises(ValueError, match="dates are fixed"):
        run_study("2023-01-01", "2026-01-01")


def test_rejects_altered_examples(tmp_path, monkeypatch) -> None:
    """An altered fixture must not run under the original audit pin."""
    import b5_c8_accounting

    altered = tmp_path / "examples.py"
    altered.write_bytes(b5_c8_accounting.EXAMPLES.read_bytes() + b"\n# altered\n")
    monkeypatch.setattr(b5_c8_accounting, "EXAMPLES", altered)
    with pytest.raises(ValueError, match="examples hash differs"):
        run_study("2023-01-01", "2025-12-31")


def test_rejects_original_evidence_output() -> None:
    """Reproduction cannot overwrite the historical JSON."""
    main = load_driver(Path(__file__).resolve().parents[1] / "run.py").main

    with pytest.raises(ValueError, match="scratch path"):
        main(["--out", "research/audits/b5-c8-accounting/_b5_c8_accounting_results.json"])
