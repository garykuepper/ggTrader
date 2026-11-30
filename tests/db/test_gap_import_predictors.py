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
                "AOP": [1.0, float("-inf")],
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
        assert status == "complete" and checks["nulled_values"] == 3
        cur.execute("SELECT coverage FROM ref.load_coverage WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "unaudited_sample"
        cur.execute("SELECT aop FROM kaggle_chars.oap_predictors ORDER BY permno")
        assert cur.fetchall() == [(1.0,), (None,)]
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
        cur.execute("SELECT status,checks FROM ref.loads WHERE load_id=%s", (load_id,))
        status, checks = cur.fetchone()
        assert status == "complete" and checks["nulled_values"] == 3
        cur.execute(
            "SELECT permno,yyyymm,month_end,am,aop FROM kaggle_chars.oap_predictors "
            "WHERE load_id=%s ORDER BY permno",
            (load_id,),
        )
        resumed = cur.fetchall()
    clean = tmp_path / "clean.parquet"
    pq.write_table(pq.read_table(path), clean, compression="gzip")
    clean_sums = tmp_path / "clean.sums"
    clean_sums.write_text(f"{hashlib.sha256(clean.read_bytes()).hexdigest()}  {clean.name}\n")
    clean_id = predictors.load_predictors(
        conn, clean, clean_sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT permno,yyyymm,month_end,am,aop FROM kaggle_chars.oap_predictors "
            "WHERE load_id=%s ORDER BY permno",
            (clean_id,),
        )
        assert cur.fetchall() == resumed


def test_resume_rejects_changed_layout_and_schema(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    calls = iter([True, True, False])
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: next(calls))
    with pytest.raises(LoadFailed, match="space"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: True)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id,checks FROM ref.loads WHERE dataset='oap-predictors'")
        load_id, checks = cur.fetchone()
    with pytest.raises(LoadFailed, match="batch size"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=2
        )
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE ref.loads SET checks=jsonb_set(checks, '{schema_sha256}', "
            "'\"changed\"') WHERE load_id=%s",
            (load_id,),
        )
    conn.commit()
    with pytest.raises(LoadFailed, match="fingerprint changed"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE ref.loads SET checks=checks - 'schema_sha256' WHERE load_id=%s", (load_id,)
        )
    conn.commit()
    with pytest.raises(LoadFailed, match="no schema fingerprint"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == "running"
        cur.execute(
            "UPDATE ref.loads SET checks=%s WHERE load_id=%s",
            (psycopg2.extras.Json(checks), load_id),
        )
    conn.commit()
    assert (
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
        == load_id
    )


def test_finalize_without_space(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = predictors.complete_load

    def interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(predictors, "complete_load", interrupt)
    with pytest.raises(KeyboardInterrupt):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    monkeypatch.setattr(predictors, "complete_load", original)
    monkeypatch.setattr(predictors, "free_space_ok", lambda *a, **k: False)
    predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with pytest.raises(AlreadyLoaded):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


@pytest.mark.parametrize(
    "action",
    [
        "UPDATE kaggle_chars.oap_predictors SET am=1",
        "DELETE FROM kaggle_chars.oap_predictors",
        "TRUNCATE kaggle_chars.oap_predictors",
    ],
)
def test_append_only(conn: connection, tmp_path: Path, action: str) -> None:
    path, sums = make_file(tmp_path)
    predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with pytest.raises(psycopg2.Error), conn.cursor() as cur:
        cur.execute(action)
    conn.rollback()


def test_copy_count_failure_is_terminal(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    with conn.cursor() as cur:
        cur.execute(
            "CREATE FUNCTION kaggle_chars.skip_oap() RETURNS trigger LANGUAGE plpgsql "
            "AS $$ BEGIN RETURN NULL; END $$"
        )
        cur.execute(
            "CREATE TRIGGER skip_oap BEFORE INSERT ON kaggle_chars.oap_predictors "
            "FOR EACH ROW EXECUTE FUNCTION kaggle_chars.skip_oap()"
        )
    conn.commit()
    with pytest.raises(LoadFailed, match="unexpected row count"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


def test_concurrency_and_lock_release(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    path, sums = make_file(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = int.from_bytes(
        hashlib.sha256(f"oap-predictors:{digest}".encode()).digest()[:8], "big", signed=True
    )
    original = pq.ParquetFile
    attempted = False

    def intercept(*args: object, **kwargs: object) -> pq.ParquetFile:
        nonlocal attempted
        if not attempted:
            attempted = True
            with psycopg2.connect(url) as other:
                with other.cursor() as cur:
                    cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
                    assert cur.fetchone()[0] is False
                with pytest.raises(LoadFailed, match="another predictor load"):
                    predictors.load_predictors(
                        other, path, sums, backup_dir=None, db_free_path=tmp_path
                    )
        return original(*args, **kwargs)

    monkeypatch.setattr(predictors.pq, "ParquetFile", intercept)
    predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    assert attempted
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"permno": [1], "yyyymm": [202013], "AM": [1.0]}), bad)
    bad_sums = tmp_path / "bad.sums"
    bad_sums.write_text(f"{hashlib.sha256(bad.read_bytes()).hexdigest()}  {bad.name}\n")
    with pytest.raises(LoadFailed):
        predictors.load_predictors(conn, bad, bad_sums, backup_dir=None, db_free_path=tmp_path)
    digest = hashlib.sha256(bad.read_bytes()).hexdigest()
    lock = int.from_bytes(
        hashlib.sha256(f"oap-predictors:{digest}".encode()).digest()[:8], "big", signed=True
    )
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_table_and_indexes_created(conn: connection) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('kaggle_chars.oap_predictors') IS NOT NULL")
        assert cur.fetchone()[0]
        cur.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname='kaggle_chars' "
            "AND indexname='oap_predictors_load_permno_date_idx'"
        )
        assert "(load_id, permno, month_end)" in cur.fetchone()[0]


def test_collision_in_file_fails_load(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "collision.parquet"
    table = pa.Table.from_arrays(
        [pa.array([1]), pa.array([202001]), pa.array([1.0]), pa.array([2.0])],
        names=["permno", "yyyymm", "AM", "am"],
    )
    pq.write_table(table, path)
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="AM.*am"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


def test_unreadable_row_group_fails_load(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = pq.ParquetFile

    class Broken:
        def __init__(self, path: Path, **kwargs: object) -> None:
            self.inner = original(path, **kwargs)
            self.schema_arrow = self.inner.schema_arrow
            self.metadata = self.inner.metadata

        def iter_batches(self, **kwargs: object) -> Iterator[pa.RecordBatch]:
            raise pa.ArrowInvalid("broken row group")
            yield

    monkeypatch.setattr(predictors.pq, "ParquetFile", Broken)
    with pytest.raises(LoadFailed, match="Unreadable parquet"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


def test_copy_column_names_and_reported_rowcount(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any
    from unittest.mock import Mock

    path, sums = make_file(tmp_path)
    cur = Mock()
    cur.rowcount = 0

    def capture(*args: Any, **kwargs: Any) -> bool:
        assert args[4](cur) == 0
        sql = cur.copy_expert.call_args.args[0]
        assert '("load_id", "permno", "yyyymm", "month_end", "am", "aop")' in sql
        raise RuntimeError("captured")

    monkeypatch.setattr(predictors, "commit_chunk", capture)
    with pytest.raises(RuntimeError, match="captured"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_non_numeric_schema_fails_load(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "bad_type.parquet"
    pq.write_table(pa.table({"permno": [1], "yyyymm": [202001], "AM": ["bad"]}), path)
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="numeric"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


def test_unreconciled_count_fails_load(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    path, sums = make_file(tmp_path)
    original = predictors.commit_chunk

    def extra(*args: Any, **kwargs: Any) -> bool:
        result = original(*args, **kwargs)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO kaggle_chars.oap_predictors (load_id,permno,yyyymm,month_end) "
                "VALUES (%s,99999,200001,'2000-01-31')",
                (args[1],),
            )
        conn.commit()
        return result

    monkeypatch.setattr(predictors, "commit_chunk", extra)
    with pytest.raises(LoadFailed, match="row count"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


@pytest.mark.parametrize("name", ["load_id", "MONTH_END"])
def test_reserved_generated_column_refused(name: str) -> None:
    with pytest.raises(LoadFailed, match="reserved"):
        predictors.predictor_columns(pa.schema([(name, pa.float64())]))


def test_unknown_column_fails_load(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "unknown.parquet"
    pq.write_table(pa.table({"permno": [1], "yyyymm": [202001], "UNKNOWN": [1.0]}), path)
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="unknown"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        row = cur.fetchone()
        assert row is None or row[0] == "failed"


def test_parquet_open_disables_prebuffer(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = pq.ParquetFile
    seen = []

    def intercept(*args: object, **kwargs: object) -> pq.ParquetFile:
        seen.append(kwargs.get("pre_buffer"))
        return original(*args, **kwargs)

    monkeypatch.setattr(predictors.pq, "ParquetFile", intercept)
    predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    assert seen and all(value is False for value in seen)


def test_eio_after_chunk_remains_resumable(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    path, sums = make_file(tmp_path)
    calls = iter([True, True, False])

    def space(*args: object, **kwargs: object) -> bool:
        if not next(calls):
            raise OSError(errno.EIO, "I/O failure")
        return True

    monkeypatch.setattr(predictors, "free_space_ok", space)
    with pytest.raises(OSError) as exc:
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    assert exc.value.errno == errno.EIO
    with conn.cursor() as cur:
        cur.execute("SELECT load_id,status FROM ref.loads WHERE dataset='oap-predictors'")
        load_id, status = cur.fetchone()
        assert status == "running"
        cur.execute("SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s", (load_id,))
        assert cur.fetchall() == [("batch-000",)]
    estimates: list[int] = []

    def record_space(path: Path, needed_bytes: int) -> bool:
        estimates.append(needed_bytes)
        return True

    monkeypatch.setattr(predictors, "free_space_ok", record_space)
    assert (
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
        == load_id
    )
    assert estimates == [4096, 4096]
    with conn.cursor() as cur:
        cur.execute(
            "SELECT permno,yyyymm,am,aop FROM kaggle_chars.oap_predictors "
            "WHERE load_id=%s ORDER BY permno",
            (load_id,),
        )
        resumed = cur.fetchall()
        assert resumed == [(10001, 199302, None, 1), (10002, 200002, None, None)]
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == "complete"
    clean = tmp_path / "clean.parquet"
    pq.write_table(pq.read_table(path), clean, compression="gzip")
    clean_sums = tmp_path / "clean.sums"
    clean_sums.write_text(f"{hashlib.sha256(clean.read_bytes()).hexdigest()}  {clean.name}\n")
    clean_id = predictors.load_predictors(
        conn, clean, clean_sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT permno,yyyymm,am,aop FROM kaggle_chars.oap_predictors "
            "WHERE load_id=%s ORDER BY permno",
            (clean_id,),
        )
        assert cur.fetchall() == resumed


def test_initial_interrupt_recovers_same_load(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = predictors.begin_load

    def interrupted(*args: object, **kwargs: object) -> int:
        original(*args, **kwargs)
        raise KeyboardInterrupt()

    monkeypatch.setattr(predictors, "begin_load", interrupted)
    with pytest.raises(KeyboardInterrupt):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id FROM ref.loads WHERE dataset='oap-predictors'")
        load_id = cur.fetchone()[0]
    monkeypatch.setattr(predictors, "begin_load", original)
    assert (
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
        == load_id
    )


def test_lock_released_when_first_commit_fails(conn: connection, tmp_path: Path) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    path, sums = make_file(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = int.from_bytes(
        hashlib.sha256(f"oap-predictors:{digest}".encode()).digest()[:8], "big", signed=True
    )
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))

    class CommitFailure:
        def __init__(self, db: connection) -> None:
            self.db = db
            self.first = True

        def __getattr__(self, name: str) -> object:
            return getattr(self.db, name)

        def commit(self) -> None:
            if self.first:
                self.first = False
                raise psycopg2.OperationalError("commit failure")
            self.db.commit()

    with pytest.raises(psycopg2.OperationalError, match="commit failure"):
        predictors.load_predictors(
            CommitFailure(conn), path, sums, backup_dir=None, db_free_path=tmp_path
        )
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_duplicate_identifiers_fail(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "duplicate.parquet"
    pq.write_table(pa.table({"permno": [1, 1], "yyyymm": [202001, 202001], "AM": [1.0, 2.0]}), path)
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="COPY failed"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == "failed"


def test_oap_help() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "ggt.py", "db", "import", "oap", "--help"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


def test_schema_matches_fixture(conn: connection) -> None:
    import json

    fixture = json.loads(Path(__file__).with_name("oap_schema.json").read_text())
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema='kaggle_chars' AND table_name='oap_predictors' "
            "ORDER BY ordinal_position"
        )
        actual = cur.fetchall()
    expected = [
        ("load_id", "bigint"),
        ("permno", "bigint"),
        ("yyyymm", "integer"),
        ("month_end", "date"),
    ] + [(f["name"].lower(), f["database_type"]) for f in fixture[2:]]
    assert len(fixture) == 211
    assert [(f["name"], f["database_type"]) for f in fixture[:2]] == [
        ("permno", "bigint"),
        ("yyyymm", "integer"),
    ]
    assert actual == expected


def test_optional_real_schema_matches_fixture() -> None:
    import json

    path = Path("/media/thesix/ggTrader-data/open-source-asset-pricing/Predictors.parquet")
    if not path.exists():
        pytest.skip("real predictor parquet is unavailable on this host")
    fixture = json.loads(Path(__file__).with_name("oap_schema.json").read_text())
    assert [(f.name, str(f.type)) for f in pq.read_schema(path)] == [
        (f["name"], f["parquet_type"]) for f in fixture
    ]


def test_closed_connection_does_not_mask_error(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    path, sums = make_file(tmp_path)
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = [True]
    conn.closed = False
    rollback_count = []

    def fail() -> None:
        if conn.rollback.call_count == 3:
            rollback_count.append(conn.rollback.call_count)
            conn.closed = True
            raise psycopg2.OperationalError("original")

    conn.rollback.side_effect = fail
    with pytest.raises(psycopg2.OperationalError, match="original"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    assert conn.rollback.call_count == rollback_count[0]


def test_reserved_file_refused_before_begin(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "reserved.parquet"
    pq.write_table(pa.table({"permno": [1], "yyyymm": [202001], "load_id": [9]}), path)
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="reserved"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == 0


def test_corrupt_footer_on_resume_marks_failed(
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
        cur.execute("SELECT load_id FROM ref.loads WHERE dataset='oap-predictors'")
        load_id = cur.fetchone()[0]

    def corrupt(*args: object, **kwargs: object) -> object:
        raise pa.ArrowInvalid("corrupt footer")

    monkeypatch.setattr(predictors.pq, "ParquetFile", corrupt)
    with pytest.raises(LoadFailed, match="footer"):
        predictors.load_predictors(
            conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == "failed"


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize(
    "module,earlier", [(predictors, False), (predictors, True), ("spread", False), ("spread", True)]
)
def test_unlock_failure_closes_session(
    conn: connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    earlier: bool,
    cancelled: bool,
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    from ggTrader.data.gap_import import spread

    module = spread if module == "spread" else module
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    path, sums = make_file(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = "spread-monthly" if module is spread else "oap-predictors"
    lock = int.from_bytes(
        hashlib.sha256(f"{dataset}:{digest}".encode()).digest()[:8], "big", signed=True
    )
    real = psycopg2.connect(url)

    class CursorProxy:
        def __init__(self, cur: object) -> None:
            self.cur = cur

        def __enter__(self) -> object:
            self.cur.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self.cur.__exit__(*args)

        def execute(self, sql: str, params: object = None) -> None:
            if "pg_advisory_unlock" in sql:
                if cancelled:
                    raise KeyboardInterrupt("unlock failure")
                raise psycopg2.OperationalError("unlock failure")
            self.cur.execute(sql, params)

        def __getattr__(self, name: str) -> object:
            return getattr(self.cur, name)

    class Proxy:
        def __getattr__(self, name: str) -> object:
            return getattr(real, name)

        def cursor(self) -> CursorProxy:
            return CursorProxy(real.cursor())

    def load(*args: object, **kwargs: object) -> int:
        if earlier:
            raise ValueError("original failure")
        return 1

    monkeypatch.setattr(module, "_load_spread_locked" if module is spread else "_load_locked", load)
    with pytest.raises(
        ValueError if earlier else KeyboardInterrupt if cancelled else psycopg2.OperationalError,
        match="original failure" if earlier else "unlock failure",
    ):
        (module.load_spread if module is spread else module.load_predictors)(
            Proxy(), path, sums, backup_dir=None, db_free_path=tmp_path
        )
    assert real.closed
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_multiple_row_groups_record_all_chunks(conn: connection, tmp_path: Path) -> None:
    path = tmp_path / "groups.parquet"
    pq.write_table(
        pa.table({"permno": list(range(8)), "yyyymm": [202001] * 8, "AM": [1.0] * 8}),
        path,
        row_group_size=4,
    )
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    load = predictors.load_predictors(
        conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=3
    )
    with conn.cursor() as cur:
        cur.execute("SELECT checks->'expected_chunks' FROM ref.loads WHERE load_id=%s", (load,))
        expected = cur.fetchone()[0]
        cur.execute(
            "SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s ORDER BY chunk_key", (load,)
        )
        actual = [row[0] for row in cur.fetchall()]
    assert expected == actual == ["batch-000", "batch-001", "batch-002", "batch-003"]


def test_deep_verification_checks_source(conn: connection, tmp_path: Path) -> None:
    from ggTrader.data.sec_import.verify import run_checks

    path, sums = make_file(tmp_path)
    predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    report = run_checks(conn, deep=True)
    assert report["ok"], report
    assert "1 file records" in report["checks"]["load_files_rehash"]["detail"]
    assert "1 recorded files" in report["checks"]["load_files_exist_with_recorded_size"]["detail"]
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE ref.load_files DISABLE TRIGGER frozen")
        cur.execute("UPDATE ref.load_files SET sha256=%s", ("0" * 64,))
        cur.execute("ALTER TABLE ref.load_files ENABLE ALWAYS TRIGGER frozen")
    conn.commit()
    assert not run_checks(conn, deep=True)["checks"]["load_files_rehash"]["ok"]


def test_missing_destination_is_precondition(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    with conn.cursor() as cur:
        cur.execute("DROP TABLE kaggle_chars.oap_predictors")
    conn.commit()
    with pytest.raises(LoadFailed, match="destination table missing, run apply-ddl"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM ref.loads WHERE dataset='oap-predictors'")
        assert cur.fetchone()[0] == 0


def test_backup_opt_out_refused_for_ggtrader(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    path, sums = make_file(tmp_path)
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("ggtrader",)
    with pytest.raises(LoadFailed, match="Backup check cannot be disabled"):
        predictors.load_predictors(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_parser_version_distinguishes_row_group_layout() -> None:
    assert predictors.PARSER_VERSION == "oap-v2"


@pytest.mark.parametrize("which", ["spread", "predictors"])
def test_unknown_file_lock_result_closes_session(
    conn: connection, tmp_path: Path, which: str
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    from ggTrader.data.gap_import import spread

    path, sums = make_file(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = "spread-monthly" if which == "spread" else "oap-predictors"
    lock = int.from_bytes(
        hashlib.sha256(f"{dataset}:{digest}".encode()).digest()[:8], "big", signed=True
    )
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    real = psycopg2.connect(url)

    class CursorProxy:
        def __init__(self) -> None:
            self.inner = real.cursor()
            self.lock_query = False

        def __enter__(self) -> "CursorProxy":
            self.inner.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self.inner.__exit__(*args)

        def execute(self, sql: str, params: object = None) -> None:
            self.inner.execute(sql, params)
            self.lock_query = "pg_try_advisory_lock" in sql

        def fetchone(self) -> object:
            if self.lock_query:
                raise psycopg2.OperationalError("lost lock result")
            return self.inner.fetchone()

    class Proxy:
        def __getattr__(self, name: str) -> object:
            return getattr(real, name)

        def cursor(self) -> CursorProxy:
            return CursorProxy()

    loader = spread.load_spread if which == "spread" else predictors.load_predictors
    with pytest.raises(psycopg2.OperationalError, match="lost lock result"):
        loader(Proxy(), path, sums, backup_dir=None, db_free_path=tmp_path)
    assert real.closed
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))
