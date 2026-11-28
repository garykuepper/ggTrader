"""Verify frozen copies against early-decades sources."""

import hashlib
import json
import re

import pytest

from ggTrader.utils.study import repo_root, study_dir

pytestmark = pytest.mark.study


def test_cm_copies_match_sources_by_hash() -> None:
    study = study_dir(__file__)
    code = study / "code"
    record = json.loads((code / "frozen_copies.json").read_text())
    assert len(record) == 10
    for name, entry in record.items():
        if name == "tax_lots.py":
            source = (repo_root(__file__) / entry["source"]).read_bytes()
            assert hashlib.sha256(source).hexdigest() == entry["source_sha256"]
            assert (code / entry["copy"]).read_bytes() == source
            continue
        source = (study.parent / "early-decades" / "code" / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == entry["source_sha256"]
        text = re.sub(r"\bed_", "cm_", source.decode())
        if entry.get("local_tax_copy"):
            text = text.replace(
                "from ggTrader.utils.study import repo_root",
                "from ggTrader.utils.study import study_dir",
            )
            text = text.replace(
                'TAX_LOTS_PATH = Path("research/paper-system/tax-lots/code/tax_lots.py")',
                'TAX_LOTS_PATH = Path("code/cm_tax_lots.py")',
            )
            text = text.replace(
                "path = repo_root(__file__) / TAX_LOTS_PATH",
                "path = study_dir(__file__) / TAX_LOTS_PATH",
            )
            start = text.index("``TaxLotBook`` is loaded by file path")
            end = text.index("\n\nOrder of events", start)
            text = (
                text[:start]
                + (
                    "``TaxLotBook`` is loaded from this study's frozen copy and "
                    "registered for dataclasses."
                )
                + text[end:]
            )

        copy = (code / entry["copy"]).read_bytes()
        assert copy == text.encode()
        assert hashlib.sha256(copy).hexdigest() == entry["copy_sha256"]
