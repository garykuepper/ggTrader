"""Import cached SEC quarterly filing indexes."""

import hashlib
import io
import re
import zlib
from collections.abc import Sequence
from contextlib import suppress
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from psycopg2 import DataError, IntegrityError
from psycopg2.extensions import connection, cursor

from ggTrader.data.kaggle_import.guards import backup_fresh, free_space_ok
from ggTrader.data.kaggle_import.loadlog import (
    AlreadyLoaded,
    LoadFailed,
    begin_load,
    commit_chunk,
    complete_load,
    fail_load,
    record_files,
)
from ggTrader.data.sec_import.cache import CacheEntry, manifest_sha256

EXPANSION = 20  # table plus indexes, as a multiple of the compressed index file


class _IndexDataFailure(LoadFailed):
    """SEC COPY rejected input or returned an unexpected row count."""


def quarter_of(url: str) -> str:
    """Extract a quarter from a quarterly master index URL."""
    match = re.search(r"/full-index/(\d{4})/QTR([1-4])/master\.zip$", urlsplit(url).path)
    if not match:
        raise ValueError(f"Invalid quarterly index URL: {url}")
    return f"{match[1]}Q{match[2]}"


def read_master_zip(path: Path | bytes) -> str:
    """Read the Latin-1 master index inside a cache body."""
    with ZipFile(io.BytesIO(path) if isinstance(path, bytes) else path) as archive:
        return archive.read("master.idx").decode("latin-1")


def parse_master_idx(text: str, quarter: str) -> tuple[list[tuple], list[tuple[str, dict, str]]]:
    """Parse rows after the separator and retain invalid lines for quarantine."""
    # Split on newlines only: str.splitlines() also breaks on characters that latin-1 text can
    # contain inside a company name (such as U+0085), which would split one row into two.
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    separator = next(
        (i for i, line in enumerate(lines) if re.fullmatch(r"-{3,}", line.strip())), None
    )
    if separator is None:
        raise ValueError(f"Missing index separator for {quarter}")
    rows: list[tuple] = []
    bad: list[tuple[str, dict, str]] = []
    for number, line in enumerate(lines[separator + 1 :], start=separator + 2):
        fields = line.split("|")
        try:
            if "\x00" in line:
                raise ValueError("NUL character in line")
            if len(fields) != 5:
                raise ValueError("expected five fields")
            cik, company, form, filed, filename = fields
            # A blank company name is a real value in the index (seen once in 2016Q1).
            if any(not field.strip() for field in (cik, form, filed, filename)):
                raise ValueError("empty CIK, form, date or filename")
            if not cik.isascii() or not cik.isdigit():
                raise ValueError("invalid CIK")
            cik_value = int(cik)
            if cik_value > 9223372036854775807:
                raise ValueError("CIK exceeds bigint")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", filed):
                raise ValueError("invalid date")
            rows.append((quarter, cik_value, company, form, date.fromisoformat(filed), filename))
        except ValueError as exc:
            # PostgreSQL text and jsonb cannot hold NUL, so keep it visible but escaped.
            bad.append((str(number), {"line": line.replace("\x00", "\\x00")}, str(exc)))
    return rows, bad


def _copy_escape(value: str) -> str:
    """Escape a value for PostgreSQL COPY text format."""
    return (
        value.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")
    )


def _check_overlap(conn: connection, quarters: list[str], dataset: str, digest: str) -> None:
    """Reject quarters owned by another complete or running index load."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT l.dataset,l.file_sha256,l.status, "
            "ARRAY(SELECT chunk_key FROM ref.load_chunks c WHERE c.load_id=l.load_id) "
            "|| ARRAY(SELECT jsonb_array_elements_text(CASE "
            "WHEN jsonb_typeof(l.checks->'expected_chunks')='array' "
            "THEN l.checks->'expected_chunks' ELSE '[]'::jsonb END)) AS quarters FROM ref.loads l "
            "WHERE l.dataset IN ('sec-index','sec-index-1994-98') "
            "AND l.status IN ('complete','running')"
        )
        wanted = set(quarters)
        for owner_dataset, owner_digest, status, owned in cur.fetchall():
            overlap = sorted(wanted.intersection(owned))
            if not overlap:
                continue
            if owner_dataset == dataset and owner_digest == digest:
                if status == "complete":
                    raise AlreadyLoaded(f"SEC index file already loaded: {overlap[0]}")
                continue
            raise LoadFailed(f"SEC index quarter overlap: {overlap[0]}")


def load_index(  # noqa: C901, PLR0912, PLR0915
    conn: connection,
    entries: Sequence[CacheEntry],
    *,
    backup_dir: Path | None,
    db_free_path: Path,
    only_quarters: Sequence[str] | None = None,
    margin_bytes: int | None = None,
    dataset: str = "sec-index",
) -> int:
    """Load selected verified quarterly indexes in resumable transactions."""
    if backup_dir is None:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            database = cur.fetchone()[0]
        conn.rollback()
        if database == "ggtrader":
            raise LoadFailed("Backup check cannot be disabled for ggtrader")
    else:
        backup_fresh(backup_dir)
    selected: dict[str, CacheEntry] = {}
    for entry in entries:
        if entry.kind != "quarterly_index":
            continue
        quarter = quarter_of(entry.url)
        if only_quarters is not None and quarter not in only_quarters:
            continue
        if entry.status != 200:
            raise LoadFailed(f"Cached response for {quarter} has status {entry.status}")
        if quarter in selected:
            raise LoadFailed(f"Duplicate quarter: {quarter}")
        selected[quarter] = entry
    missing = sorted(set(only_quarters or ()) - set(selected))
    if missing:
        raise LoadFailed(f"Requested quarters not in the cache: {', '.join(missing)}")
    if not selected:
        raise LoadFailed("No quarterly index entries found; check the --folder paths")
    selected = dict(sorted(selected.items()))
    verified_bodies: dict[str, bytes] = {}
    for quarter, entry in selected.items():
        body = entry.body_path.read_bytes()
        if hashlib.sha256(body).hexdigest() != entry.content_sha256:
            raise LoadFailed(f"Hash mismatch: {entry.body_path}")
        if dataset == "sec-index-1994-98":
            verified_bodies[quarter] = body
    options = {} if margin_bytes is None else {"margin_bytes": margin_bytes}
    # The rows plus their two lookup indexes take roughly 15 times the zip's size (the pilot of
    # 2005Q2 on a copy of the real layout measured about 12 times); 20 leaves room.
    if not free_space_ok(
        db_free_path, EXPANSION * sum(e.bytes for e in selected.values()), **options
    ):
        raise LoadFailed("Insufficient free space on database drive")
    lock_key = int.from_bytes(hashlib.sha256(b"sec-index-import").digest()[:8], "big", signed=True)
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
        # Rollback, not commit: a session lock survives it, and the caller's own pending
        # writes must not become durable just because the import was refused.
        conn.rollback()
        if not acquired:
            raise LoadFailed("another SEC index import is running")
        result = _load_selected(conn, selected, verified_bodies, dataset, db_free_path, options)
        failed = False
        return result
    finally:
        if not conn.closed:
            try:
                if attempted and not lock_known:
                    # A lost lock result may hide an acquired session lock.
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


def _load_selected(
    conn: connection,
    selected: dict[str, CacheEntry],
    verified_bodies: dict[str, bytes],
    dataset: str,
    db_free_path: Path,
    options: dict,
) -> int:
    """Load selected quarters while the shared SEC import lock is held."""
    digest = manifest_sha256(list(selected.values()))
    keys = list(selected)
    if dataset == "sec-index-1994-98":
        try:
            _check_overlap(conn, keys, dataset, digest)
        finally:
            conn.rollback()
    load_id = begin_load(
        conn,
        dataset=dataset,
        kaggle_slug="sec-index",
        file_path=Path("sec-index"),
        file_sha256=digest,
        parser_version="sec-index-1",
        content_sha256=digest,
        expected_chunks=keys,
        derivation_identity={"quarters": keys},
    )
    record_files(
        conn, load_id, [(str(e.body_path), e.content_sha256, e.bytes) for e in selected.values()]
    )
    for quarter, entry in selected.items():
        # Checked before every quarter, as the design asks, with that quarter's own estimate.
        if not free_space_ok(db_free_path, EXPANSION * entry.bytes, **options):
            raise LoadFailed(f"Insufficient free space on database drive before {quarter}")
        try:
            source = verified_bodies[quarter] if quarter in verified_bodies else entry.body_path
            rows, bad = parse_master_idx(read_master_zip(source), quarter)
        except (ValueError, KeyError, BadZipFile, EOFError, zlib.error) as exc:
            conn.rollback()
            fail_load(conn, load_id, f"Invalid SEC index {quarter}: {exc}")
            raise LoadFailed(f"Invalid SEC index {quarter}: {exc}") from exc

        def write(cur: cursor, batch: list[tuple] = rows) -> int:
            buffer = io.StringIO()
            for row in batch:
                buffer.write(
                    "\t".join(_copy_escape(str(value)) for value in (load_id, *row)) + "\n"
                )
            buffer.seek(0)
            try:
                cur.copy_expert(
                    "COPY sec.index_entries (load_id, quarter, cik, company_name, "
                    "form_type, date_filed, filename) FROM STDIN",
                    buffer,
                )
            except (DataError, IntegrityError) as exc:
                raise _IndexDataFailure(str(exc)) from exc
            if cur.rowcount != len(batch):
                raise _IndexDataFailure("unexpected row count")
            return cur.rowcount

        try:
            commit_chunk(conn, load_id, quarter, len(rows), write, quarantine=bad)
        except _IndexDataFailure as exc:
            conn.rollback()
            fail_load(conn, load_id, f"Invalid SEC index data {quarter}: {exc}")
            raise LoadFailed(f"Invalid SEC index data {quarter}: {exc}") from exc
    complete_load(
        conn,
        load_id,
        {},
        expected_chunks=keys,
        coverage=("not_a_stock_source", "SEC quarterly filing index"),
    )
    return load_id
