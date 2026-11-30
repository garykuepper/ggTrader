"""Import monthly spread observations in resumable batches."""

import calendar
import csv
import hashlib
import io
import math
import re
import uuid
from collections.abc import Sequence
from contextlib import suppress
from datetime import date
from pathlib import Path

import psycopg2
from psycopg2.extensions import connection, cursor

from ggTrader.data.kaggle_import.guards import backup_fresh, free_space_ok, verify_sha256
from ggTrader.data.kaggle_import.loadlog import (
    LoadFailed,
    begin_load,
    commit_chunk,
    complete_load,
    fail_load,
    record_files,
)

PARSER_VERSION = "spread-v1"
HEADER = ["MD5KYPERMNO", "YYYYMM", "SPREAD", "EDGEMS", "EDGES", "EDGE", "CHL", "HJ", "QM", "QW"]
BYTES_PER_ROW = 256
SPREAD_COVERAGE = ("unaudited_sample", "Monthly spread file; stock coverage not audited")


class _DataFailure(LoadFailed):
    """A data error makes the current load terminal."""


def permno_key_map(permnos: Sequence[int]) -> dict[str, int]:
    """Map decimal permnos to their spread keys, rejecting collisions."""
    result = {}
    for permno in permnos:
        # Plain decimal MD5 matches 70.016% of distinct spread keys in the observed CRSP tape.
        key = hashlib.md5(str(permno).encode()).hexdigest()
        if key in result and result[key] != permno:
            raise LoadFailed(f"permno hash collision: {result[key]} and {permno}")
        result[key] = permno
    return result


def load_spread(  # noqa: PLR0915
    conn: connection,
    csv_path: Path,
    sums_file: Path,
    *,
    backup_dir: Path | None,
    db_free_path: Path,
    batch_rows: int = 200_000,
) -> int:
    """Verify and import spread rows, keeping unknown keys."""
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    if backup_dir is not None:
        backup_fresh(backup_dir)
    else:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            database = cur.fetchone()[0]
        conn.rollback()
        if database == "ggtrader":
            raise LoadFailed("Backup check cannot be disabled for ggtrader")
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", ("market.spread_monthly",))
        exists = cur.fetchone()[0] is not None
    conn.rollback()
    if not exists:
        raise LoadFailed("destination table missing, run apply-ddl")
    digest = verify_sha256(csv_path, sums_file)
    lock_key = int.from_bytes(
        hashlib.sha256(f"spread-monthly:{digest}".encode()).digest()[:8], "big", signed=True
    )
    acquired = False
    failed = True
    attempted = False
    lock_known = False
    try:
        attempted = True
        with conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", (lock_key,))
            acquired = cur.fetchone()[0]
            lock_known = True
        conn.rollback()
        if not acquired:
            raise LoadFailed("another spread load of this file is running")
        result = _load_spread_locked(conn, csv_path, digest, db_free_path, batch_rows)
        failed = False
        return result
    finally:
        if not conn.closed:
            try:
                if attempted and not lock_known:
                    raise RuntimeError("lock acquisition result unknown")
                conn.rollback()
                if acquired:
                    with conn.cursor() as cur:
                        cur.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))
                    conn.commit()
            except BaseException:
                with suppress(BaseException):
                    conn.close()
                if not failed:
                    raise


def _load_spread_locked(  # noqa: C901, PLR0912, PLR0915
    conn: connection, csv_path: Path, digest: str, db_free_path: Path, batch_rows: int
) -> int:
    """Load under a session lock shared across all chunk transactions."""
    initial_marker = f"initial-{uuid.uuid4().hex}"
    load_id = begin_load(
        conn,
        dataset="spread-monthly",
        kaggle_slug="spread-monthly",
        file_path=csv_path,
        file_sha256=digest,
        parser_version=PARSER_VERSION,
        content_sha256=digest,
        expected_chunks=[initial_marker],
    )
    record_files(conn, load_id, [(str(csv_path.resolve()), digest, csv_path.stat().st_size)])
    try:
        with csv_path.open(newline="", encoding="utf-8") as source:
            reader = csv.reader(source)
            if next(reader, []) != HEADER:
                raise _DataFailure("Invalid spread header")
            count = sum(1 for _ in reader)
        if not count:
            raise _DataFailure("Spread file has no data rows")
        expected = [f"batch-{i:03d}" for i in range((count + batch_rows - 1) // batch_rows)]
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s FOR UPDATE", (load_id,))
                stored = cur.fetchone()[0]
                is_new = stored.get("expected_chunks") == [initial_marker]
                if not is_new and (
                    "crsp_load_ids" not in stored or "crsp_permno_sha256" not in stored
                ):
                    cur.execute(
                        "SELECT 1 FROM ref.load_chunks WHERE load_id=%s LIMIT 1", (load_id,)
                    )
                    if cur.fetchone():
                        raise LoadFailed("Running load has no CRSP fingerprint")
                    is_new = True
                    stored.pop("crsp_load_ids", None)
                    stored.pop("crsp_permno_sha256", None)
                load_ids = stored.get("crsp_load_ids")
                if load_ids is None:
                    cur.execute(
                        "SELECT DISTINCT d.load_id FROM kaggle_crsp.daily d "
                        "JOIN ref.loads l ON l.load_id=d.load_id WHERE l.status='complete' "
                        "ORDER BY d.load_id"
                    )
                    load_ids = [row[0] for row in cur.fetchall()]
                cur.execute(
                    "SELECT DISTINCT d.permno FROM kaggle_crsp.daily d "
                    "JOIN ref.loads l ON l.load_id=d.load_id "
                    "WHERE d.load_id=ANY(%s) AND l.status='complete' AND d.permno IS NOT NULL "
                    "ORDER BY d.permno",
                    (load_ids,),
                )
                permnos = [row[0] for row in cur.fetchall()]
                fingerprint = hashlib.sha256(
                    "".join(f"{permno}\n" for permno in permnos).encode()
                ).hexdigest()
                if stored.get("crsp_permno_sha256", fingerprint) != fingerprint:
                    raise LoadFailed("CRSP permno set changed since load began")
                keys = permno_key_map(permnos)
                from psycopg2.extras import Json

                stored.update(crsp_load_ids=load_ids, crsp_permno_sha256=fingerprint)
                if is_new:
                    stored.update(expected_chunks=expected, batch_rows=batch_rows)
                cur.execute(
                    "UPDATE ref.loads SET checks=%s WHERE load_id=%s", (Json(stored), load_id)
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        with conn.cursor() as cur:
            cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s FOR UPDATE", (load_id,))
            checks = cur.fetchone()[0]
            if (
                checks.get("expected_chunks") not in ([initial_marker], expected)
                or checks.get("batch_rows", batch_rows) != batch_rows
            ):
                conn.rollback()
                raise LoadFailed("batch size or file changed since the load began")
            from psycopg2.extras import Json

            checks.update(batch_rows=batch_rows, expected_chunks=expected)
            cur.execute("UPDATE ref.loads SET checks=%s WHERE load_id=%s", (Json(checks), load_id))
            cur.execute("SELECT chunk_key, rows FROM ref.load_chunks WHERE load_id=%s", (load_id,))
            committed = dict(cur.fetchall())
        conn.commit()
        remaining = count - sum(committed.values())
        if remaining > 0 and not free_space_ok(db_free_path, remaining * BYTES_PER_ROW):
            raise LoadFailed("Insufficient free space for load")
        with csv_path.open(newline="", encoding="utf-8") as source:
            reader = csv.reader(source)
            next(reader)
            for index, chunk in enumerate(expected):
                if chunk not in committed and not free_space_ok(
                    db_free_path, min(batch_rows, count - index * batch_rows) * BYTES_PER_ROW
                ):
                    raise LoadFailed("Insufficient free space for batch")
                buffer = io.StringIO(newline="")
                writer = csv.writer(buffer)
                rows = 0
                nulled = 0
                try:
                    for _ in range(batch_rows):
                        row = next(reader, None)
                        if row is None:
                            break
                        if len(row) != len(HEADER):
                            raise ValueError("invalid column count")
                        key, ym = row[:2]
                        if not re.fullmatch(r"[0-9a-f]{32}", key):
                            raise ValueError("invalid md5_key")
                        if not re.fullmatch(r"[0-9]{6}", ym) or not 1 <= int(ym[4:]) <= 12:
                            raise ValueError("invalid YYYYMM")
                        year, month = divmod(int(ym), 100)
                        end = date(year, month, calendar.monthrange(year, month)[1])
                        values = [float(x) if x else None for x in row[2:]]
                        nulled += sum(x is not None and not math.isfinite(x) for x in values)
                        values = [x if x is not None and math.isfinite(x) else None for x in values]
                        writer.writerow([load_id, key, keys.get(key), int(ym), end, *values])
                        rows += 1
                except (ValueError, OverflowError) as exc:
                    reason = f"Invalid spread row {index * batch_rows + rows + 2}: {exc}"
                    raise _DataFailure(reason) from exc
                buffer.seek(0)

                def write(cur: cursor, buffer: io.StringIO = buffer, nulled: int = nulled) -> int:
                    cur.copy_expert(
                        "COPY market.spread_monthly "
                        "(load_id, md5_key, permno, yyyymm, month_end, spread, edgems, edges, "
                        "edge, chl, hj, qm, qw) FROM STDIN WITH (FORMAT CSV, NULL '')",
                        buffer,
                    )
                    copied = cur.rowcount
                    cur.execute(
                        "UPDATE ref.loads SET checks=jsonb_set(checks, '{nulled_values}', "
                        "to_jsonb(COALESCE((checks->>'nulled_values')::bigint,0)+%s)) "
                        "WHERE load_id=%s",
                        (nulled, load_id),
                    )
                    return copied

                try:
                    commit_chunk(conn, load_id, chunk, rows, write)
                except (psycopg2.DataError, psycopg2.IntegrityError) as exc:
                    raise _DataFailure(f"COPY failed: {type(exc).__name__}") from exc
                except LoadFailed as exc:
                    raise _DataFailure(str(exc)) from exc
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*), count(*) FILTER (WHERE permno IS NULL), "
                "count(DISTINCT md5_key) FILTER (WHERE permno IS NULL) "
                "FROM market.spread_monthly WHERE load_id=%s",
                (load_id,),
            )
            actual, unmatched, distinct = cur.fetchone()
        if actual != count:
            raise _DataFailure("Parsed row count differs from counting pass")
        complete_load(
            conn,
            load_id,
            {"unmatched_rows": unmatched, "distinct_unmatched_keys": distinct},
            expected_chunks=expected,
            coverage=SPREAD_COVERAGE,
        )
    except (_DataFailure, UnicodeDecodeError, csv.Error) as exc:
        conn.rollback()
        fail_load(conn, load_id, f"{type(exc).__name__}: {exc}")
        raise
    except Exception:
        conn.rollback()
        raise
    return load_id
