"""Check that audit metadata includes measurements and the code revision."""

from datetime import datetime, timedelta

import pytest
from runmeta import RunMeta

from ggTrader.utils.binding import git_sha

pytestmark = pytest.mark.study


def test_runmeta_records_elapsed_and_peak() -> None:
    with RunMeta() as meta:
        pass

    result = meta.as_dict()

    assert result["elapsed_s"] >= 0
    assert result["peak_rss_kib"] > 0
    assert datetime.fromisoformat(result["started_utc"]).utcoffset() == timedelta(0)
    assert result["git_sha"] == git_sha()
    assert isinstance(result["git_dirty"], bool)
