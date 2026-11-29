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
from ggTrader.data.sec_import.ddl import apply_ddl as apply_consolidation
from tests.data.scratch_db import scratch_database

pytestmark = [pytest.mark.integration, pytest.mark.db]


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Iterator[connection]:
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: True)
    with scratch_database() as url, psycopg2.connect(url) as db:
        apply_ddl(db)
        apply_consolidation(db)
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


def test_second_load_raises_already_loaded(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with pytest.raises(AlreadyLoaded):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_blank_numeric_is_null(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT edgems FROM market.spread_monthly")
        assert cur.fetchone()[0] is None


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
            raise KeyboardInterrupt("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(spread, "commit_chunk", interrupted)
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id FROM ref.loads WHERE dataset='spread-monthly'")
        initial = cur.fetchone()[0]
        cur.execute("SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s", (initial,))
        assert cur.fetchall() == [("batch-000",)]
    monkeypatch.setattr(spread, "commit_chunk", original)
    load = spread.load_spread(
        conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
    )
    assert load == initial
    with conn.cursor() as cur:
        cur.execute(
            "SELECT md5_key, yyyymm FROM market.spread_monthly WHERE load_id=%s ORDER BY yyyymm",
            (load,),
        )
        assert cur.fetchall() == [("f" * 32, 202002), ("e" * 32, 202003)]
        cur.execute("SELECT status, checks FROM ref.loads WHERE load_id=%s", (load,))
        status, checks = cur.fetchone()
        assert status == "complete" and checks["unmatched_rows"] == 2
        cur.execute(
            "SELECT md5_key, permno, yyyymm, month_end, spread, edgems, edges, edge, "
            "chl, hj, qm, qw FROM market.spread_monthly WHERE load_id=%s ORDER BY yyyymm",
            (load,),
        )
        resumed = cur.fetchall()
    clean = tmp_path / "clean.csv"
    clean.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    clean_sums = tmp_path / "clean.sums"
    clean_sums.write_text(f"{hashlib.sha256(clean.read_bytes()).hexdigest()}  {clean.name}\n")
    clean_id = spread.load_spread(
        conn, clean, clean_sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT md5_key, permno, yyyymm, month_end, spread, edgems, edges, edge, "
            "chl, hj, qm, qw FROM market.spread_monthly WHERE load_id=%s ORDER BY yyyymm",
            (clean_id,),
        )
        assert cur.fetchall() == resumed


def seed_crsp(conn: connection, permno: int, status: str = "complete") -> int:
    """Add one CRSP source observation in the scratch database."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO ref.loads(dataset,status,checks) "
            "VALUES ('crsp',%s,'{}') RETURNING load_id",
            (status,),
        )
        load_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO kaggle_crsp.daily(load_id,permno,date,year,month) "
            "VALUES (%s,%s,'2000-01-03',2000,1)",
            (load_id, permno),
        )
    conn.commit()
    return load_id


def test_changed_crsp_map_refuses_resume(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_crsp(conn, 10001)
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text() + "e" * 32 + ",202003,1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    original = spread.commit_chunk

    def interrupt(*args: Any, **kwargs: Any) -> bool:
        if args[2] == "batch-001":
            raise KeyboardInterrupt("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(spread, "commit_chunk", interrupt)
    with pytest.raises(KeyboardInterrupt):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO kaggle_crsp.daily(load_id,permno,date,year,month) "
            "SELECT load_id,10002,'2000-01-03',2000,1 FROM ref.loads WHERE dataset='crsp'"
        )
    conn.commit()
    monkeypatch.setattr(spread, "commit_chunk", original)
    with pytest.raises(LoadFailed, match="CRSP"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    assert conn.info.transaction_status == psycopg2.extensions.TRANSACTION_STATUS_IDLE
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='spread-monthly'")
        assert cur.fetchone()[0] == "running"


def test_already_loaded_precedes_space_check(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: False)
    with pytest.raises(AlreadyLoaded):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


def test_copy_names_columns_and_uses_database_rowcount(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    path, sums = make_file(tmp_path)
    cur = Mock()
    cur.rowcount = 0

    def capture(*args: Any, **kwargs: Any) -> bool:
        assert args[4](cur) == 0
        assert "(load_id, md5_key, permno, yyyymm, month_end," in cur.copy_expert.call_args.args[0]
        raise RuntimeError("captured")

    monkeypatch.setattr(spread, "commit_chunk", capture)
    with pytest.raises(RuntimeError, match="captured"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)


@pytest.mark.parametrize(
    "key,ym",
    [("F" * 32, "202001"), ("f" * 31, "202001"), ("f" * 32, "20201"), ("f" * 32, "202013")],
)
def test_invalid_row_fails_load(conn: connection, tmp_path: Path, key: str, ym: str) -> None:
    path, sums = make_file(tmp_path)
    path.write_text(",".join(spread.HEADER) + f"\n{key},{ym},1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="row 2"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='spread-monthly'")
        assert cur.fetchone()[0] == "failed"


def test_nonfinite_values_are_counted(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text().replace(",1,,2,", ",NaN,inf,2,"))
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    load = spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT spread,edgems FROM market.spread_monthly")
        assert cur.fetchone() == (None, None)
        cur.execute("SELECT checks->>'nulled_values' FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "2"


def test_duplicate_observation_fails_copy(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text() + "f" * 32 + ",202002,1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises(LoadFailed, match="COPY failed"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='spread-monthly'")
        assert cur.fetchone()[0] == "failed"


def test_matched_complete_crsp_and_ignores_running(conn: connection, tmp_path: Path) -> None:
    load_id = seed_crsp(conn, 10001)
    seed_crsp(conn, 10002, "running")
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text().replace("f" * 32, hashlib.md5(b"10001").hexdigest()))
    with path.open("a") as source:
        source.write(hashlib.md5(b"10002").hexdigest() + ",202003,1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    load = spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT permno FROM market.spread_monthly WHERE load_id=%s ORDER BY yyyymm", (load,)
        )
        assert cur.fetchall() == [(10001,), (None,)]
        cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0]["crsp_load_ids"] == [load_id]


@pytest.mark.parametrize(
    "action",
    [
        "UPDATE market.spread_monthly SET permno=1",
        "DELETE FROM market.spread_monthly",
        "TRUNCATE market.spread_monthly",
    ],
)
def test_append_only(conn: connection, tmp_path: Path, action: str) -> None:
    path, sums = make_file(tmp_path)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with pytest.raises(psycopg2.Error), conn.cursor() as cur:
        cur.execute(action)
    conn.rollback()


def test_copy_rowcount_mismatch_fails_load(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    with conn.cursor() as cur:
        cur.execute(
            "CREATE FUNCTION market.skip_row() RETURNS trigger LANGUAGE plpgsql "
            "AS $$ BEGIN RETURN NULL; END $$"
        )
        cur.execute(
            "CREATE TRIGGER skip_row BEFORE INSERT ON market.spread_monthly "
            "FOR EACH ROW EXECUTE FUNCTION market.skip_row()"
        )
    conn.commit()
    with pytest.raises(LoadFailed, match="unexpected row count"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='spread-monthly'")
        assert cur.fetchone()[0] == "failed"


@pytest.mark.parametrize("bad", [b"\xff", b"x" * 140000])
def test_unreadable_csv_never_strands_load(conn: connection, tmp_path: Path, bad: bytes) -> None:
    path, sums = make_file(tmp_path)
    path.write_bytes(path.read_bytes() + bad + b"\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    with pytest.raises((UnicodeDecodeError, __import__("csv").Error)):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='spread-monthly'")
        row = cur.fetchone()
        assert row is None or row[0] == "failed"


def test_resume_without_fingerprint_refused(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    path.write_text(path.read_text() + "e" * 32 + ",202003,1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    checks = iter([True, True, False])
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: next(checks))
    with pytest.raises(LoadFailed, match="space"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id FROM ref.loads WHERE dataset='spread-monthly'")
        load_id = cur.fetchone()[0]
        cur.execute("SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s", (load_id,))
        assert cur.fetchall() == [("batch-000",)]
        cur.execute(
            "UPDATE ref.loads SET checks=checks - 'crsp_permno_sha256' WHERE load_id=%s", (load_id,)
        )
    conn.commit()
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: True)
    with pytest.raises(LoadFailed, match="fingerprint"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=1)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == "running"


def test_lookup_index_exists(conn: connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname='market' "
            "AND indexname='spread_monthly_load_permno_month_idx'"
        )
        assert "(load_id, permno, month_end)" in cur.fetchone()[0]


def test_finalize_without_free_space(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = spread.complete_load

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(spread, "complete_load", interrupt)
    with pytest.raises(KeyboardInterrupt):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    monkeypatch.setattr(spread, "complete_load", original)
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: False)
    load = spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "complete"


def test_space_checks_use_actual_batch_size(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    with path.open("a") as source:
        for month in range(3, 7):
            source.write("e" * 32 + f",2020{month:02d},1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    seen: list[int] = []

    def check(path: Path, needed_bytes: int) -> bool:
        seen.append(needed_bytes)
        return True

    monkeypatch.setattr(spread, "free_space_ok", check)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=3)
    assert seen == [5 * spread.BYTES_PER_ROW, 3 * spread.BYTES_PER_ROW, 2 * spread.BYTES_PER_ROW]


@pytest.mark.parametrize("wrong_batch", [False, True])
def test_precondition_retry_preserves_committed_chunks(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_batch: bool
) -> None:
    path, sums = make_file(tmp_path)
    with path.open("a") as source:
        for month in range(3, 7):
            source.write("e" * 32 + f",2020{month:02d},1,,2,3,4,5,6,7\n")
    sums.write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    checks = iter([True, True, False])
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: next(checks))
    with pytest.raises(LoadFailed, match="space"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=3)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id, status FROM ref.loads WHERE dataset='spread-monthly'")
        load_id, status = cur.fetchone()
        assert status == "running"
        cur.execute("SELECT chunk_key, rows FROM ref.load_chunks WHERE load_id=%s", (load_id,))
        assert cur.fetchall() == [("batch-000", 3)]
    monkeypatch.setattr(spread, "free_space_ok", lambda *a, **k: True)
    if wrong_batch:
        with pytest.raises(LoadFailed, match="batch size"):
            spread.load_spread(
                conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=4
            )
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
            assert cur.fetchone()[0] == "running"
    result = spread.load_spread(
        conn, path, sums, backup_dir=None, db_free_path=tmp_path, batch_rows=3
    )
    assert result == load_id
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*), count(DISTINCT (md5_key,yyyymm)) "
            "FROM market.spread_monthly WHERE load_id=%s",
            (load_id,),
        )
        assert cur.fetchone() == (5, 5)
        cur.execute(
            "SELECT chunk_key, rows FROM ref.load_chunks WHERE load_id=%s ORDER BY chunk_key",
            (load_id,),
        )
        assert cur.fetchall() == [("batch-000", 3), ("batch-001", 2)]
        cur.execute(
            "SELECT md5_key, permno, yyyymm, month_end, spread, edgems, edges, "
            "edge, chl, hj, qm, qw FROM market.spread_monthly "
            "WHERE load_id=%s ORDER BY yyyymm",
            (load_id,),
        )
        resumed = cur.fetchall()
    clean = tmp_path / "clean.csv"
    clean.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    clean_sums = tmp_path / "clean.sums"
    clean_sums.write_text(f"{hashlib.sha256(clean.read_bytes()).hexdigest()}  {clean.name}\n")
    clean_id = spread.load_spread(
        conn, clean, clean_sums, backup_dir=None, db_free_path=tmp_path, batch_rows=3
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT md5_key, permno, yyyymm, month_end, spread, edgems, edges, "
            "edge, chl, hj, qm, qw FROM market.spread_monthly "
            "WHERE load_id=%s ORDER BY yyyymm",
            (clean_id,),
        )
        assert cur.fetchall() == resumed


def test_same_file_concurrent_load_is_refused(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    import os
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    scratch_url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    original = Path.open
    attempted = False

    def intercept(self: Path, *args: Any, **kwargs: Any) -> Any:
        nonlocal attempted
        if self == path and kwargs.get("encoding") == "utf-8" and not attempted:
            attempted = True
            with psycopg2.connect(scratch_url) as other:
                with pytest.raises(LoadFailed, match="another spread load of this file is running"):
                    spread.load_spread(other, path, sums, backup_dir=None, db_free_path=tmp_path)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", intercept)
    load_id = spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    assert attempted
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == "complete"
        cur.execute("SELECT count(*) FROM ref.loads WHERE status='failed'")
        assert cur.fetchone()[0] == 0


def test_initial_interrupt_recovers_same_load(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sums = make_file(tmp_path)
    original = spread.begin_load

    def interrupted(*args: Any, **kwargs: Any) -> int:
        original(*args, **kwargs)
        raise KeyboardInterrupt()

    monkeypatch.setattr(spread, "begin_load", interrupted)
    with pytest.raises(KeyboardInterrupt):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT load_id FROM ref.loads WHERE dataset='spread-monthly'")
        load_id = cur.fetchone()[0]
    monkeypatch.setattr(spread, "begin_load", original)
    assert spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path) == load_id


def test_deep_verification_checks_source(conn: connection, tmp_path: Path) -> None:
    from ggTrader.data.sec_import.verify import run_checks

    path, sums = make_file(tmp_path)
    spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    report = run_checks(conn, deep=True)
    assert report["ok"], report
    assert "1 file records" in report["checks"]["load_files_rehash"]["detail"]
    assert "1 recorded files" in report["checks"]["load_files_exist_with_recorded_size"]["detail"]


def test_missing_destination_is_precondition(conn: connection, tmp_path: Path) -> None:
    path, sums = make_file(tmp_path)
    with conn.cursor() as cur:
        cur.execute("DROP TABLE market.spread_monthly")
    conn.commit()
    with pytest.raises(LoadFailed, match="destination table missing, run apply-ddl"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM ref.loads WHERE dataset='spread-monthly'")
        assert cur.fetchone()[0] == 0


def test_backup_opt_out_refused_for_ggtrader(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    path, sums = make_file(tmp_path)
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("ggtrader",)
    with pytest.raises(LoadFailed, match="Backup check cannot be disabled"):
        spread.load_spread(conn, path, sums, backup_dir=None, db_free_path=tmp_path)
