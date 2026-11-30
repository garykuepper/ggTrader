"""Tests for the downloaded SEC quarterly index adapter."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

import psycopg2
import pytest
from psycopg2.extensions import connection

from ggTrader.data.gap_import import sec_zips
from ggTrader.data.kaggle_import.ddl import apply_ddl
from ggTrader.data.kaggle_import.loadlog import AlreadyLoaded, LoadFailed
from ggTrader.data.sec_import import index
from ggTrader.data.sec_import.ddl import apply_ddl as apply_consolidation
from tests.data.scratch_db import scratch_database

pytestmark = [pytest.mark.integration, pytest.mark.db]


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Iterator[connection]:
    monkeypatch.setattr(index, "backup_fresh", lambda *a: None)
    monkeypatch.setattr(index, "free_space_ok", lambda *a, **k: True)
    with scratch_database() as url, psycopg2.connect(url) as db:
        apply_ddl(db)
        apply_consolidation(db)
        yield db


def create_files(folder: Path) -> None:
    entries = []
    for year in range(1994, 1999):
        for quarter in range(1, 5):
            if year == 1994 and quarter < 3:
                continue
            name = f"{year}-Q{quarter}-master.zip"
            path = folder / name
            with ZipFile(path, "w") as archive:
                archive.writestr(
                    "master.idx", f"header\n-----\n1|Co|10-K|{year}-{quarter * 3 - 2:02d}-01|file\n"
                )
            entries.append(
                {
                    "name": name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "date_read": "2026-11-29T10:00:00+00:00",
                }
            )
    (folder / "MANIFEST.json").write_text(json.dumps({"files": entries}))


def test_entries_cover_18_quarters_and_hashes(tmp_path: Path) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    assert [index.quarter_of(e.url) for e in entries] == sec_zips.QUARTERS
    assert all(
        e.content_sha256 == hashlib.sha256(e.body_path.read_bytes()).hexdigest() for e in entries
    )


@pytest.mark.parametrize(
    "case", ["missing", "hash", "unlisted", "extra", "uppercase_extra", "unsafe"]
)
def test_rejects_bad_sources(tmp_path: Path, case: str) -> None:
    create_files(tmp_path)
    path = tmp_path / "1994-Q3-master.zip"
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    if case == "missing":
        path.unlink()
    elif case == "hash":
        path.write_bytes(path.read_bytes() + b"x")
    elif case == "unlisted":
        manifest["files"] = manifest["files"][1:]
    elif case == "extra":
        (tmp_path / "1999-Q1-master.zip").write_bytes(b"extra")
    elif case == "uppercase_extra":
        (tmp_path / "1999-Q1-master.ZIP").write_bytes(b"extra")
    else:
        with ZipFile(path, "w") as archive:
            archive.writestr("master.idx", "header\n---\n")
            archive.writestr("../unsafe", "x")
        manifest["files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(LoadFailed):
        sec_zips.entries_from_zips(tmp_path)


def test_second_load_raises_already_loaded(conn: connection, tmp_path: Path) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    load = index.load_index(
        conn, entries, backup_dir=tmp_path, db_free_path=tmp_path, only_quarters=sec_zips.QUARTERS
    )
    with pytest.raises(AlreadyLoaded):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM sec.index_entries WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == 18


def test_bad_index_marks_load_failed(conn: connection, tmp_path: Path) -> None:
    create_files(tmp_path)
    path = tmp_path / "1994-Q3-master.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("master.idx", "missing separator")
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    entries = sec_zips.entries_from_zips(tmp_path)
    with pytest.raises(LoadFailed):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='sec-index'")
        assert cur.fetchone()[0] == "failed"


def test_space_failure_resumes(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    checks = iter([True, True, False])
    monkeypatch.setattr(index, "free_space_ok", lambda *a, **k: next(checks))
    with pytest.raises(LoadFailed, match="space"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT load_id,status FROM ref.loads WHERE dataset='sec-index'")
        load_id, status = cur.fetchone()
        assert status == "running"
        cur.execute("SELECT chunk_key FROM ref.load_chunks WHERE load_id=%s", (load_id,))
        assert cur.fetchall() == [("1994Q3",)]
    monkeypatch.setattr(index, "free_space_ok", lambda *a, **k: True)
    assert (
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
        == load_id
    )
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM sec.index_entries WHERE load_id=%s", (load_id,))
        assert cur.fetchone()[0] == 18


def test_cli_help() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "ggt.py", "db", "import", "sec-gap-index", "--help"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


def test_copy_data_error_marks_failed(conn: connection, tmp_path: Path) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    with conn.cursor() as cur:
        cur.execute(
            "CREATE FUNCTION sec.reject_gap() RETURNS trigger LANGUAGE plpgsql "
            "AS $$ BEGIN RAISE EXCEPTION 'bad data' USING ERRCODE='23514'; END $$"
        )
        cur.execute(
            "CREATE TRIGGER reject_gap BEFORE INSERT ON sec.index_entries "
            "FOR EACH ROW EXECUTE FUNCTION sec.reject_gap()"
        )
    conn.commit()
    with pytest.raises(LoadFailed):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='sec-index'")
        assert cur.fetchone()[0] == "failed"


def test_rejects_symlink_zip_member(tmp_path: Path) -> None:
    from zipfile import ZipInfo

    create_files(tmp_path)
    path = tmp_path / "1994-Q3-master.zip"
    member = ZipInfo("master.idx")
    member.create_system = 3
    member.external_attr = 0o120777 << 16
    with ZipFile(path, "w") as archive:
        archive.writestr(member, "target")
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(LoadFailed, match="Unsafe"):
        sec_zips.entries_from_zips(tmp_path)


def test_scratch_import_can_skip_backup_check(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("backup check should be skipped for scratch")

    monkeypatch.setattr(index, "backup_fresh", unexpected)
    load = index.load_index(
        conn, entries, backup_dir=None, db_free_path=tmp_path, only_quarters=sec_zips.QUARTERS
    )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "complete"


def test_copy_rowcount_mismatch_marks_failed(conn: connection, tmp_path: Path) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    with conn.cursor() as cur:
        cur.execute(
            "CREATE FUNCTION sec.skip_gap() RETURNS trigger LANGUAGE plpgsql "
            "AS $$ BEGIN RETURN NULL; END $$"
        )
        cur.execute(
            "CREATE TRIGGER skip_gap BEFORE INSERT ON sec.index_entries "
            "FOR EACH ROW EXECUTE FUNCTION sec.skip_gap()"
        )
    conn.commit()
    with pytest.raises(LoadFailed, match="unexpected row count"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='sec-index'")
        assert cur.fetchone()[0] == "failed"


def test_backup_bypass_refused_for_ggtrader() -> None:
    from unittest.mock import MagicMock

    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("ggtrader",)
    with pytest.raises(LoadFailed, match="cannot be disabled"):
        index.load_index(conn, [], backup_dir=None, db_free_path=Path("/"))


def test_corrupt_compressed_data_marks_failed(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zlib

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)

    def broken(path: Path) -> str:
        raise zlib.error("corrupt compressed stream")

    monkeypatch.setattr(index, "read_master_zip", broken)
    with pytest.raises(LoadFailed, match="Invalid SEC index"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE dataset='sec-index'")
        assert cur.fetchone()[0] == "failed"


def test_gap_dataset_overlap_and_later_ordinary_load(conn: connection, tmp_path: Path) -> None:
    from datetime import datetime, timezone

    from ggTrader.data.sec_import.cache import CacheEntry
    from ggTrader.data.sec_import.verify import run_checks

    ordinary_folder = tmp_path / "ordinary"
    ordinary_folder.mkdir()

    def ordinary_entry(quarter: int) -> CacheEntry:
        path = ordinary_folder / f"ordinary-{quarter}.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("master.idx", f"header\n---\n5|Later|10-K|1999-0{quarter}-04|later\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return CacheEntry(
            f"ordinary-{quarter}",
            f"https://x/full-index/1999/QTR{quarter}/master.zip",
            digest,
            datetime.now(timezone.utc),
            200,
            path.stat().st_size,
            path,
            "quarterly_index",
        )

    first = ordinary_entry(1)
    first_id = index.load_index(conn, [first], backup_dir=tmp_path, db_free_path=tmp_path)
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    load = index.load_index(
        conn,
        entries,
        backup_dir=tmp_path,
        db_free_path=tmp_path,
        only_quarters=sec_zips.QUARTERS,
        dataset="sec-index-1994-98",
    )
    second = ordinary_entry(2)
    ordinary = index.load_index(conn, [second], backup_dir=tmp_path, db_free_path=tmp_path)
    with conn.cursor() as cur:
        cur.execute("SELECT quarter FROM sec.index_entries_complete ORDER BY quarter")
        assert len(cur.fetchall()) == 20
        cur.execute("SELECT count(*) FROM sec.index_entries_of(%s)", (load,))
        assert cur.fetchone()[0] == 18
        cur.execute("SELECT count(*) FROM sec.index_entries_of(%s)", (first_id,))
        assert cur.fetchone()[0] == 1
    with pytest.raises(LoadFailed, match="overlap"):
        index.load_index(
            conn, [second], backup_dir=tmp_path, db_free_path=tmp_path, dataset="sec-index-1994-98"
        )
    report = run_checks(conn, deep=True)
    assert report["ok"], report
    assert "20 file records" in report["checks"]["load_files_rehash"]["detail"]
    with conn.cursor() as cur:
        cur.execute(
            "SELECT dataset FROM ref.loads WHERE load_id IN (%s,%s,%s) ORDER BY load_id",
            (first_id, load, ordinary),
        )
        assert cur.fetchall() == [("sec-index",), ("sec-index-1994-98",), ("sec-index",)]


def test_external_fail_propagates_without_double_wrap(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    from ggTrader.data.kaggle_import.loadlog import fail_load

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    calls = 0

    def space(*args: object, **kwargs: object) -> bool:
        nonlocal calls
        calls += 1
        if calls == 3:
            with conn.cursor() as cur:
                cur.execute("SELECT load_id FROM ref.loads WHERE dataset='sec-index'")
                load_id = cur.fetchone()[0]
            conn.rollback()
            with psycopg2.connect(url) as other:
                fail_load(other, load_id, "external failure")
        return True

    monkeypatch.setattr(index, "free_space_ok", space)

    def should_not_fail(*args: object, **kwargs: object) -> None:
        pytest.fail("operational failure must not be marked failed again")

    monkeypatch.setattr(index, "fail_load", should_not_fail)
    with pytest.raises(LoadFailed, match=r"^Load [0-9]+ is not running$"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )


def test_gap_import_uses_verified_bytes(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    original = index._check_overlap

    def replace_after_hash(*args: object, **kwargs: object) -> None:
        original(*args, **kwargs)
        with ZipFile(entries[0].body_path, "w") as archive:
            archive.writestr("master.idx", "header\n---\n9|Altered|10-K|1994-07-01|changed\n")

    monkeypatch.setattr(index, "_check_overlap", replace_after_hash)
    load = index.load_index(
        conn,
        entries,
        backup_dir=tmp_path,
        db_free_path=tmp_path,
        only_quarters=sec_zips.QUARTERS,
        dataset="sec-index-1994-98",
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT cik FROM sec.index_entries WHERE load_id=%s AND quarter='1994Q3'", (load,)
        )
        assert cur.fetchone()[0] == 1


def test_gap_refuses_running_overlap_without_writing(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    checks = iter([True, True, False])
    monkeypatch.setattr(index, "free_space_ok", lambda *a, **k: next(checks))
    with pytest.raises(LoadFailed, match="space"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
        )
    monkeypatch.setattr(index, "free_space_ok", lambda *a, **k: True)
    with pytest.raises(LoadFailed, match="overlap"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
            dataset="sec-index-1994-98",
        )
    with conn.cursor() as cur:
        cur.execute("SELECT dataset,status FROM ref.loads")
        assert cur.fetchall() == [("sec-index", "running")]


def test_ordinary_index_can_reload_old_quarter_with_new(conn: connection, tmp_path: Path) -> None:
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    first = index.load_index(conn, entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
    second = index.load_index(conn, entries[:2], backup_dir=tmp_path, db_free_path=tmp_path)
    assert first != second
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM sec.index_entries WHERE load_id=%s", (second,))
        assert cur.fetchone()[0] == 2


def test_sec_import_paths_share_session_lock(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    original = index.read_master_zip
    attempted = False

    def intercept(path: Path | bytes) -> str:
        nonlocal attempted
        if not attempted:
            attempted = True
            with psycopg2.connect(url) as other:
                with pytest.raises(LoadFailed, match="another SEC index import"):
                    index.load_index(
                        other,
                        entries,
                        backup_dir=tmp_path,
                        db_free_path=tmp_path,
                        only_quarters=sec_zips.QUARTERS,
                        dataset="sec-index-1994-98",
                    )
        return original(path)

    monkeypatch.setattr(index, "read_master_zip", intercept)
    load = index.load_index(conn, entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
    assert attempted
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "complete"


def test_archive_size_comes_from_verified_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    create_files(tmp_path)
    target = tmp_path / "1994-Q3-master.zip"
    actual_size = len(target.read_bytes())
    original = Path.stat

    def altered(self: Path, *args: object, **kwargs: object) -> object:
        if self == target:
            return SimpleNamespace(st_size=actual_size + 1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", altered)
    entries = sec_zips.entries_from_zips(tmp_path)
    assert entries[0].bytes == actual_size


def test_gap_refuses_quarters_reserved_by_running_load(conn: connection, tmp_path: Path) -> None:
    from ggTrader.data.kaggle_import.loadlog import begin_load

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    begin_load(
        conn,
        dataset="sec-index",
        kaggle_slug="sec-index",
        file_path=Path("existing"),
        file_sha256="another-hash",
        parser_version="sec-index-1",
        content_sha256="another-hash",
        expected_chunks=["1994Q3"],
    )
    with pytest.raises(LoadFailed, match="overlap"):
        index.load_index(
            conn,
            entries,
            backup_dir=tmp_path,
            db_free_path=tmp_path,
            only_quarters=sec_zips.QUARTERS,
            dataset="sec-index-1994-98",
        )


def test_refused_import_does_not_commit_callers_pending_insert(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    lock = int.from_bytes(hashlib.sha256(b"sec-index-import").digest()[:8], "big", signed=True)
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE caller_pending (value integer)")
    conn.commit()
    with psycopg2.connect(url) as holder, holder.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s)", (lock,))
        with conn.cursor() as caller:
            caller.execute("INSERT INTO caller_pending VALUES (1)")
        with pytest.raises(LoadFailed, match="another SEC index import is running"):
            index.load_index(conn, entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
        with conn.cursor() as caller:
            caller.execute("SELECT count(*) FROM caller_pending")
            assert caller.fetchone()[0] == 0
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_completed_import_releases_lock_for_another_connection(
    conn: connection, tmp_path: Path
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    lock = int.from_bytes(hashlib.sha256(b"sec-index-import").digest()[:8], "big", signed=True)
    index.load_index(conn, entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_unknown_lock_result_closes_session(conn: connection, tmp_path: Path) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    lock = int.from_bytes(hashlib.sha256(b"sec-index-import").digest()[:8], "big", signed=True)
    real = psycopg2.connect(url)

    class CursorProxy:
        def __init__(self) -> None:
            self.inner = real.cursor()

        def __enter__(self) -> "CursorProxy":
            self.inner.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self.inner.__exit__(*args)

        def execute(self, sql: str, params: object = None) -> None:
            self.inner.execute(sql, params)

        def fetchone(self) -> object:
            raise psycopg2.OperationalError("lock result lost")

    class Proxy:
        def __getattr__(self, name: str) -> object:
            return getattr(real, name)

        def cursor(self) -> CursorProxy:
            return CursorProxy()

    with pytest.raises(psycopg2.OperationalError, match="lock result lost"):
        index.load_index(Proxy(), entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
    assert real.closed
    with psycopg2.connect(url) as other, other.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock,))
        assert cur.fetchone()[0] is True
        cur.execute("SELECT pg_advisory_unlock(%s)", (lock,))


def test_unlock_error_not_suppressed_in_callers_except(
    conn: connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(os.environ["GGT_TEST_DB_URL"])
    url = urlunsplit((parts.scheme, parts.netloc, f"/{conn.info.dbname}", parts.query, ""))
    real = psycopg2.connect(url)
    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)

    class CursorProxy:
        def __init__(self) -> None:
            self.inner = real.cursor()

        def __enter__(self) -> "CursorProxy":
            self.inner.__enter__()
            return self

        def __exit__(self, *args: object) -> object:
            return self.inner.__exit__(*args)

        def execute(self, sql: str, params: object = None) -> None:
            if "pg_advisory_unlock" in sql:
                raise psycopg2.OperationalError("unlock failed")
            self.inner.execute(sql, params)

        def __getattr__(self, name: str) -> object:
            return getattr(self.inner, name)

    class Proxy:
        def __getattr__(self, name: str) -> object:
            return getattr(real, name)

        def cursor(self) -> CursorProxy:
            return CursorProxy()

    monkeypatch.setattr(index, "_load_selected", lambda *a, **kw: 123)
    try:
        raise ValueError("caller error")
    except ValueError:
        with pytest.raises(psycopg2.OperationalError, match="unlock failed"):
            index.load_index(Proxy(), entries[:1], backup_dir=tmp_path, db_free_path=tmp_path)
    assert real.closed


def test_overlap_ignores_json_null_expected_chunks(conn: connection, tmp_path: Path) -> None:
    from ggTrader.data.kaggle_import.loadlog import begin_load

    create_files(tmp_path)
    entries = sec_zips.entries_from_zips(tmp_path)
    old = begin_load(
        conn,
        dataset="sec-index",
        kaggle_slug="sec-index",
        file_path=Path("prior"),
        file_sha256="prior",
        parser_version="sec-index-1",
        content_sha256="prior",
    )
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE ref.loads SET checks=jsonb_set(checks, '{expected_chunks}', "
            "'null'::jsonb) WHERE load_id=%s",
            (old,),
        )
    conn.commit()
    load = index.load_index(
        conn,
        entries,
        backup_dir=tmp_path,
        db_free_path=tmp_path,
        only_quarters=sec_zips.QUARTERS,
        dataset="sec-index-1994-98",
    )
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM ref.loads WHERE load_id=%s", (load,))
        assert cur.fetchone()[0] == "complete"
