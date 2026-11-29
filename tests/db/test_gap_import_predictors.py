"""Predictor import tests using disposable databases."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import psycopg2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg2.extensions import connection

from ggTrader.data.gap_import import predictors
from ggTrader.data.kaggle_import.ddl import apply_ddl
from ggTrader.data.kaggle_import.loadlog import AlreadyLoaded, LoadFailed
from ggTrader.data.sec_import.ddl import apply_ddl as apply_consolidation
from tests.data.scratch_db import scratch_database

pytestmark = [pytest.mark.integration, pytest.mark.db]


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Iterator[connection]:
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: True)
    with scratch_database() as url, psycopg2.connect(url) as db:
        apply_ddl(db)
        apply_consolidation(db)
        yield db


def make_file(tmp_path: Path) -> tuple[Path, Path]:
    path = tmp_path / "sample.parquet"
    pq.write_table(
        pa.table(
            {
                "permno": [10001, 10002],
                "yyyymm": [199302, 200002],
                "AM": [float("nan"), float("inf")],
                "AOP": [1.0, None],
            }
        ),
        path,
    )
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    return path, sums


def test_predictor_columns() -> None:
    schema = pa.schema([(x, pa.float64()) for x in ["permno", "yyyymm", "AM", "AOP"]])
    assert predictors.predictor_columns(schema) == ["permno", "yyyymm", "am", "aop"]
    with pytest.raises(LoadFailed, match="AM.*am"):
        predictors.predictor_columns(pa.schema([("AM", pa.float64()), ("am", pa.float64())]))


def test_load_nulls_dates_and_coverage(conn: connection, tmp_path: Path) -> None:
    from datetime import date

    path, sums = make_file(tmp_path)
    load = predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT month_end,am FROM kaggle_chars.oap_predictors ORDER BY permno")
        assert cur.fetchall() == [(date(1993, 2, 28), None), (date(2000, 2, 29), None)]
        cur.execute("SELECT status,checks FROM ref.loads WHERE load_id=%s", (load,))
        status, checks = cur.fetchone()
        assert status == "complete" and checks["nulled_values"] == 2
        cur.execute("SELECT coverage FROM ref.load_coverage WHERE load_id=%s", (load,))
        assert cur.fetchone() is not None
    with pytest.raises(AlreadyLoaded):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_resume_after_space_shortage(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    calls = iter([True, True, False])
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: next(calls))
    with pytest.raises(LoadFailed, match="space"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    with conn.cursor() as cur:
        cur.execute("SELECT load_id,status FROM ref.loads WHERE dataset='oap-predictors'")
        load_id, status = cur.fetchone()
        assert status == "running"
        cur.execute("SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s", (load_id,))
        assert cur.fetchall() == [("batch-000",)]
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: True)
    assert (
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
        == load_id
    )
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM kaggle_chars.oap_predictors WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == 2
