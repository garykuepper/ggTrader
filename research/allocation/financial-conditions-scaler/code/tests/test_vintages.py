"""Check that NFCI decisions only use released observations."""

from pathlib import Path

import pandas as pd
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from audit import measure  # noqa: E402
from vintages import api_vintage_table, value_known_on, weekly_vintage_table  # noqa: E402

pytestmark = pytest.mark.study
FIXTURES = Path(__file__).parent / "fixtures"


def test_fred_recording_uses_vintages_and_excludes_cutoff_snapshot() -> None:
    """Recorded releases preserve revisions and omit an artificial end date."""
    table = api_vintage_table(FIXTURES / "observations.json", FIXTURES / "vintage_dates.json")
    assert table["release_date"].max() == pd.Timestamp("2011-06-08")
    assert value_known_on(table, pd.Timestamp("2011-05-25")) == -0.60
    assert value_known_on(table, pd.Timestamp("2011-06-08")) == -0.55
    assert not table.duplicated(["release_date", "observation_week"]).any()


def test_fred_recording_rejects_incomplete_pages(tmp_path: Path) -> None:
    """A truncated response must never be treated as the full archive."""
    import json

    raw = json.loads((FIXTURES / "observations.json").read_text())
    raw["count"] += 1
    path = tmp_path / "truncated.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="complete"):
        api_vintage_table(path, FIXTURES / "vintage_dates.json")


def test_coverage_does_not_treat_old_release_as_fresh() -> None:
    """Recorded readings stay available but fail when the next release is missing."""
    table = api_vintage_table(FIXTURES / "observations.json", FIXTURES / "vintage_dates.json")
    result = measure(table)
    assert result["decisions_with_latest_reading"] == 808
    assert result["decisions_meeting_registered_input_checks"] == 1
    assert result["failed_decisions"][0] == [
        "2011-06-16",
        "no new release since prior Thursday",
    ]


@pytest.fixture
def archive_dir(tmp_path: Path) -> Path:
    """Write small ALFRED snapshots with a revision and a missing observation."""
    (tmp_path / "alfred-nfci-2011-05-25.csv").write_text(
        "observation_date,NFCI_20110525\n2011-05-13,-0.56\n2011-05-20,-0.60\n2011-05-27,.\n",
        encoding="utf-8",
    )
    (tmp_path / "alfred-nfci-2011-06-01.csv").write_text(
        "observation_date,NFCI_20110601\n2011-05-13,-0.58\n2011-05-20,-0.61\n",
        encoding="utf-8",
    )
    (tmp_path / "alfred-nfci-2011-06-08.csv").write_text(
        "observation_date,NFCI_20110608\n2011-05-20,-0.62\n2011-06-03,-0.55\n",
        encoding="utf-8",
    )
    return tmp_path


def test_value_known_on_ignores_later_releases(archive_dir: Path) -> None:
    """A later observation and later revision cannot affect an earlier decision."""
    table = weekly_vintage_table(archive_dir).iloc[::-1]
    assert value_known_on(table, pd.Timestamp("2011-06-07")) == -0.61
    assert value_known_on(table, pd.Timestamp("2011-06-08")) == -0.55


def test_value_known_on_returns_none_before_first_release(archive_dir: Path) -> None:
    """Old observations become usable only when the archive first releases them."""
    table = weekly_vintage_table(archive_dir)
    assert value_known_on(table, pd.Timestamp("2011-05-24")) is None


def test_revised_week_uses_release_in_force_on_decision_date(archive_dir: Path) -> None:
    """Use the changed reading on the new release date for the same week."""
    table = weekly_vintage_table(archive_dir)
    assert value_known_on(table, pd.Timestamp("2011-05-25")) == -0.60
    assert value_known_on(table, pd.Timestamp("2011-06-01")) == -0.61


def test_table_has_one_row_per_release_and_week(archive_dir: Path) -> None:
    """Keep each numeric reading once for its release date and observation week."""
    actual = weekly_vintage_table(archive_dir)
    expected = pd.DataFrame(
        {
            "release_date": pd.to_datetime(
                ["2011-05-25", "2011-05-25", "2011-06-01", "2011-06-01", "2011-06-08", "2011-06-08"]
            ),
            "observation_week": pd.to_datetime(
                ["2011-05-13", "2011-05-20", "2011-05-13", "2011-05-20", "2011-05-20", "2011-06-03"]
            ),
            "nfci": [-0.56, -0.60, -0.58, -0.61, -0.62, -0.55],
        }
    )
    pd.testing.assert_frame_equal(actual, expected)
