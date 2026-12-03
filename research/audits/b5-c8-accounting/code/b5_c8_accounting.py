"""Run the tax-lot study's isolated synthetic examples in a separate process."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from typing import Any

from ggTrader.utils.study import bootstrap

ROOT = bootstrap(__file__)
SOURCE = ROOT / "research/paper-system/tax-lots/code/tax_lots.py"
EXAMPLES = ROOT / "research/paper-system/tax-lots/code/b5_c8_examples.py"
EXPECTED_EXAMPLES_SHA256 = "b83bc343cf70116d157084638fc9f76c258afdf7acfb684b0ebf93d2233b006c"
EXPECTED_SHA256 = "e881458bf2dfee671dff202127c54fa2867ff5ce4d43a337d881f8fce52826d3"


def run_study(eval_start: str, eval_end: str) -> dict[str, Any]:
    """Execute the six frozen examples only against their pinned source."""
    if (eval_start, eval_end) != ("2023-01-01", "2025-12-31"):
        raise ValueError("Synthetic example dates are fixed at 2023-01-01 to 2025-12-31")
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Tax-lot source hash differs from the audit pin: {digest}")
    examples_digest = hashlib.sha256(EXAMPLES.read_bytes()).hexdigest()
    if examples_digest != EXPECTED_EXAMPLES_SHA256:
        raise ValueError(f"examples hash differs from the audit pin: {examples_digest}")
    result = subprocess.run(
        [sys.executable, str(EXAMPLES)], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return {
        "tax_lots_sha256": digest,
        "examples_sha256": examples_digest,
        "cases": json.loads(result.stdout),
    }
