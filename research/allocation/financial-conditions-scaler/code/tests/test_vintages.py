"""Check that NFCI decisions only use released observations."""

from pathlib import Path

import pandas as pd
import pytest

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from vintages import value_known_on, weekly_vintage_table  # noqa: E402

pytestmark = pytest.mark.study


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
