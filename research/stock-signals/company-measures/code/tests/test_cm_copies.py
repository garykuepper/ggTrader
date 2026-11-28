"""Verify frozen copies against early-decades sources."""

import hashlib
import json
import re

import pytest

from ggTrader.utils.study import study_dir

pytestmark = pytest.mark.study


def test_cm_copies_match_sources_by_hash() -> None:
    study = study_dir(__file__)
    code = study / "code"
    record = json.loads((code / "frozen_copies.json").read_text())
    assert len(record) == 9
    for name, entry in record.items():
        source = (study.parent / "early-decades" / "code" / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == entry["source_sha256"]
        text = re.sub(r"\bed_", "cm_", source.decode())
        copy = (code / entry["copy"]).read_bytes()
        assert copy == text.encode()
        assert hashlib.sha256(copy).hexdigest() == entry["copy_sha256"]
