"""Spread import tests against a scratch database."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import psycopg2
import pytest
from psycopg2.extensions import connection

from ggTrader.data.gap_import import spread
from ggTrader.data.kaggle_import.ddl import apply_ddl
from ggTrader.data.kaggle_import.loadlog import AlreadyLoaded, LoadFailed
from tests.data.scratch_db import scratch_database

pytestmark = [pytest.mark.integration, pytest.mark.db]


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Iterator[connection]:
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: True)
    with scratch_database() as url, psycopg2.connect(url) as db:
        apply_ddl(db)
        with db.cursor() as cur:
            cur.execute(Path("sql/gap_data_schema.sql").read_text())
        db.commit()
        yield db


def make_file(tmp_path: Path, header: list[str] = spread.HEADER) -> tuple[Path, Path]:
    path = tmp_path / "sample.csv"
    path.write_text(",".join(header) + "\n" + "f" * 32 + ",202002,1,,2,3,4,5,6,7\n")
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    return path, sums


def test_permno_key_map_uses_discovered_encoding() -> None:
    assert spread.permno_key_map([10001, 10002]) == {
        hashlib.md5(str(n).encode()).hexdigest(): n for n in (10001, 10002)
    }


def test_duplicate_mapping_fails() -> None:
    with patch.object(spread.hashlib, "md5") as md5:
        md5.return_value.hexdigest.return_value = "same"
        with pytest.raises(LoadFailed, match="collision"):
            spread.permno_key_map([10001, 10002])


def test_unmatched_key_loads_with_null_permno(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    load = spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT permno, edgems, month_end FROM market.spread_monthly")
        from datetime import date

        assert cur.fetchone() == (None, None, date(2020, 2, 29))
        cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s", (load,))
        checks = cur.fetchone()[0]
        assert checks["unmatched_rows"] == checks["distinct_unmatched_keys"] == 1
    with pytest.raises(AlreadyLoaded):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_rejects_bad_header(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path, ["wrong"])
    with pytest.raises(LoadFailed, match="header"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_spread_help() -> None:
    """The spread importer is discoverable through the CLI."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "ggt.py", "db", "import", "spread", "--help"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


def test_resume_after_interrupt(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Committed chunks are not duplicated when a load resumes."""
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text() + "e" * 32 + ",202003,1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    original = spread.commit_chunk

    def interrupted(*args: Any, **kwargs: Any) -> bool:
        if args[2] == "batch-001":
            raise RuntimeError("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(spread, "commit_chunk", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    monkeypatch.setattr(spread, "commit_chunk", original)
    load = spread.load_spread(
        conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
    )
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM market.spread_monthly WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == 2
        cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0]["unmatched_rows"] == 2
