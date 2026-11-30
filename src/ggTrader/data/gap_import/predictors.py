"""Import Open Source Asset Pricing predictors in resumable batches."""

import calendar
import hashlib
import io
import json
import re
import uuid
from collections.abc import Iterator
from contextlib import suppress
from datetime import date
from pathlib import Path

import psycopg2
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq
from psycopg2.extensions import connection, cursor
from psycopg2.extras import Json

from ggTrader.data.kaggle_import.guards import backup_fresh, free_space_ok, verify_sha256
from ggTrader.data.kaggle_import.loadlog import (
    LoadFailed,
    begin_load,
    commit_chunk,
    complete_load,
    fail_load,
    record_files,
)

PARSER_VERSION = "oap-v2"
OAP_COVERAGE = ("unaudited_sample", "Open Source Asset Pricing predictors; coverage not audited")


class _DataFailure(LoadFailed):
    """A data error makes the current load terminal."""


def predictor_columns(schema: pa.Schema) -> list[str]:
    """Normalize column names and reject ambiguous identifiers."""
    seen: dict[str, str] = {}
    for field in schema:
        name = field.name.lower()
        if name in {"load_id", "month_end"}:
            raise LoadFailed(f"reserved predictor column: {field.name}")
        if name in seen:
            raise LoadFailed(f"Column collision: {seen[name]} and {field.name}")
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
            raise LoadFailed(f"Invalid predictor column: {field.name}")
        seen[name] = field.name
    return list(seen)


def load_predictors(  # noqa: PLR0915
    conn: connection,
    parquet_path: Path,
    sums_file: Path,
    *,
    backup_dir: Path | None,
    db_free_path: Path,
    batch_rows: int = 50_000,
) -> int:
    """Verify and import predictor data under a per-file session lock."""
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
        cur.execute("SELECT to_regclass(%s)", ("kaggle_chars.oap_predictors",))
        exists = cur.fetchone()[0] is not None
    conn.rollback()
    if not exists:
        raise LoadFailed("destination table missing, run apply-ddl")
    digest = verify_sha256(parquet_path, sums_file)
    lock_key = int.from_bytes(
        hashlib.sha256(f"oap-predictors:{digest}".encode()).digest()[:8], "big", signed=True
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
            raise LoadFailed("another predictor load of this file is running")
        result = _load_locked(conn, parquet_path, digest, db_free_path, batch_rows)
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


def _batches(parquet: pq.ParquetFile, batch_rows: int) -> Iterator[pa.RecordBatch]:
    """Classify only errors raised while reading parquet data."""
    try:
        for group in range(parquet.metadata.num_row_groups):
            yield from parquet.iter_batches(batch_size=batch_rows, row_groups=[group])
    except OSError as exc:
        if exc.errno is not None:
            raise
        raise _DataFailure(f"Unreadable parquet batch: {exc}") from exc
    except pa.ArrowException as exc:
        raise _DataFailure(f"Unreadable parquet batch: {exc}") from exc


def _prepare(batch: pa.RecordBatch, names: list[str], load_id: int) -> tuple[pa.Table, int]:
    """Convert a batch to COPY values and count non-finite measures."""
    table = pa.Table.from_batches([batch]).rename_columns(names)
    try:
        permnos = pc.cast(table["permno"], pa.int64(), safe=True)
        months = pc.cast(table["yyyymm"], pa.int32(), safe=True)
        if permnos.null_count or months.null_count:
            raise ValueError("missing identifier")
        ends = []
        for ym in months.to_pylist():
            year, month = divmod(ym, 100)
            if not 100000 <= ym <= 999999 or not 1 <= month <= 12:
                raise ValueError(f"invalid yyyymm {ym}")
            ends.append(date(year, month, calendar.monthrange(year, month)[1]))
        columns = {
            "load_id": pa.repeat(load_id, batch.num_rows),
            "permno": permnos,
            "yyyymm": months,
            "month_end": pa.array(ends, type=pa.date32()),
        }
        nulled = 0
        for name in names:
            if name in ("permno", "yyyymm"):
                continue
            values = pc.cast(table[name], pa.float64(), safe=True)
            invalid = pc.fill_null(
                pc.and_(pc.is_valid(values), pc.invert(pc.is_finite(values))), False
            )
            nulled += pc.sum(pc.cast(invalid, pa.int64())).as_py() or 0
            columns[name] = pc.if_else(invalid, pa.scalar(None, type=pa.float64()), values)
        return pa.table(columns), nulled
    except (ValueError, OverflowError, pa.ArrowException) as exc:
        raise _DataFailure(f"Invalid predictor value: {exc}") from exc


def _load_locked(  # noqa: C901, PLR0912, PLR0915
    conn: connection, path: Path, digest: str, db_free_path: Path, batch_rows: int
) -> int:
    """Load chunks while distinguishing data errors from resumable conditions."""
    try:
        parquet = pq.ParquetFile(path, pre_buffer=False)
        source_names = parquet.schema_arrow.names
    except (pa.ArrowException, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT load_id FROM ref.loads WHERE file_sha256=%s AND parser_version=%s "
                "AND dataset='oap-predictors' AND status='running'",
                (digest, PARSER_VERSION),
            )
            row = cur.fetchone()
        conn.rollback()
        if row:
            fail_load(conn, row[0], f"Unreadable parquet footer: {exc}")
        raise LoadFailed(f"Unreadable parquet footer: {exc}") from exc
    for name in source_names:
        if name.lower() in {"load_id", "month_end"}:
            raise LoadFailed(f"reserved predictor column: {name}")
    marker = f"initial-{uuid.uuid4().hex}"
    load_id = begin_load(
        conn,
        dataset="oap-predictors",
        kaggle_slug="oap-predictors",
        file_path=path,
        file_sha256=digest,
        parser_version=PARSER_VERSION,
        content_sha256=digest,
        expected_chunks=[marker],
    )
    record_files(conn, load_id, [(str(path.resolve()), digest, path.stat().st_size)])
    try:
        try:
            schema = parquet.schema_arrow
            names = predictor_columns(schema)
            if "permno" not in names or "yyyymm" not in names:
                raise LoadFailed("Missing permno or yyyymm")
            if any(
                not (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) for f in schema
            ):
                raise LoadFailed("Predictor columns must be numeric")
            fingerprint = hashlib.sha256(
                json.dumps([(f.name, str(f.type)) for f in schema], separators=(",", ":")).encode()
            ).hexdigest()
            count = parquet.metadata.num_rows
            if not count:
                raise LoadFailed("Predictor file has no data rows")
        except OSError as exc:
            if exc.errno is not None:
                raise
            raise _DataFailure(str(exc)) from exc
        except (LoadFailed, pa.ArrowException) as exc:
            raise _DataFailure(str(exc)) from exc
        chunk_count = sum(
            (parquet.metadata.row_group(group).num_rows + batch_rows - 1) // batch_rows
            for group in range(parquet.metadata.num_row_groups)
        )
        expected = [f"batch-{i:03d}" for i in range(chunk_count)]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='kaggle_chars' AND table_name='oap_predictors'"
            )
            destination = {row[0] for row in cur.fetchall()}
            unknown = set(names) - destination
            if unknown:
                raise _DataFailure(f"Unknown predictor columns: {', '.join(sorted(unknown))}")
            cur.execute("SELECT checks FROM ref.loads WHERE load_id=%s FOR UPDATE", (load_id,))
            checks = cur.fetchone()[0]
            is_new = checks.get("expected_chunks") == [marker]
            if not is_new and "schema_sha256" not in checks:
                cur.execute("SELECT 1 FROM ref.load_chunks WHERE load_id=%s LIMIT 1", (load_id,))
                if cur.fetchone():
                    raise LoadFailed("Running load has no schema fingerprint")
                is_new = True
            if not is_new and checks["schema_sha256"] != fingerprint:
                raise LoadFailed("Predictor schema fingerprint changed")
            if not is_new and (
                checks.get("batch_rows") != batch_rows or checks.get("expected_chunks") != expected
            ):
                raise LoadFailed("batch size or file changed since the load began")
            checks.update(
                schema_sha256=fingerprint, expected_chunks=expected, batch_rows=batch_rows
            )
            cur.execute("UPDATE ref.loads SET checks=%s WHERE load_id=%s", (Json(checks), load_id))
            cur.execute("SELECT chunk_key, rows FROM ref.load_chunks WHERE load_id=%s", (load_id,))
            committed = dict(cur.fetchall())
        conn.commit()
        row_bytes = 4096
        remaining = count - sum(committed.values())
        if remaining > 0 and not free_space_ok(db_free_path, remaining * row_bytes):
            raise LoadFailed("Insufficient free space for load")
        for index, batch in enumerate(_batches(parquet, batch_rows)):
            chunk = f"batch-{index:03d}"
            if chunk in committed:
                continue
            if not free_space_ok(db_free_path, batch.num_rows * row_bytes):
                raise LoadFailed("Insufficient free space for batch")
            output, nulled = _prepare(batch, names, load_id)
            buffer = io.BytesIO()
            arrow_csv.write_csv(
                output, buffer, write_options=arrow_csv.WriteOptions(include_header=False)
            )
            buffer.seek(0)

            columns = ", ".join(f'"{name}"' for name in output.column_names)

            def write(
                cur: cursor,
                buffer: io.BytesIO = buffer,
                nulled: int = nulled,
                columns: str = columns,
            ) -> int:
                cur.copy_expert(
                    f"COPY kaggle_chars.oap_predictors ({columns}) "
                    "FROM STDIN WITH (FORMAT CSV, NULL '')",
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
                commit_chunk(conn, load_id, chunk, batch.num_rows, write)
            except (
                psycopg2.DataError,
                psycopg2.IntegrityError,
                psycopg2.errors.UndefinedColumn,
                LoadFailed,
            ) as exc:
                raise _DataFailure(f"COPY failed: {exc}") from exc
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM kaggle_chars.oap_predictors WHERE load_id=%s", (load_id,)
            )
            actual = cur.fetchone()[0]
        if actual != count:
            raise _DataFailure("Parsed row count differs from parquet metadata")
        complete_load(conn, load_id, {}, expected_chunks=expected, coverage=OAP_COVERAGE)
    except (_DataFailure, pa.ArrowException) as exc:
        conn.rollback()
        fail_load(conn, load_id, f"{type(exc).__name__}: {exc}")
        raise
    except Exception:
        conn.rollback()
        raise
    return load_id
