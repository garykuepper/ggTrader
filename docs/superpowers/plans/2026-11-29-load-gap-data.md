# Load the Downloaded Gap Data into the Database Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put the three files downloaded on 2026-11-29 into the live `ggtrader` database as versioned, hash-recorded tables: the bid-ask spread file, the Open Source Asset Pricing predictors, and the 1994-Q3 to 1998-Q4 SEC quarterly indexes.

**Architecture:** Copy the existing Kaggle and SEC loaders. Each file becomes one `ref.loads` row (file hash, parser version, loader commit, counts) plus batched `COPY` chunks committed through `ref.load_chunks`, so an interrupted load resumes and a failed one leaves nothing marked complete. New tables are append-only and carry `load_id`. The SEC task reuses `load_index` unchanged and only adds an adapter from the downloaded zips to the loader's cache entries.

**Tech Stack:** Python 3.12 (`.venv`), psycopg2, pyarrow, PostgreSQL with TimescaleDB, pytest through `scripts/run_tests.sh`.

**Spec:** Owner message 2026-11-29: "Let's ignore the backup step and focus on having data in the database", plus the earlier answer table in this session (spread → table, predictors → table, SEC zips → parsed filings table). Existing patterns: `src/ggTrader/data/kaggle_import/mcgill.py`, `src/ggTrader/data/sec_import/index.py`, [Kaggle import runbook](../../kaggle_import_runbook.md).

## Global Constraints

- Source files live in `/media/thesix/ggTrader-data/{spread,open-source-asset-pricing,sec-index}` and are never modified. Each folder's `MANIFEST.json` holds the file's SHA-256. Expected sizes: `data.csv` 575,232,124 bytes; `Predictors.parquet` 1,934,347,395 bytes; 18 SEC zips named `1994-Q3-master.zip` to `1998-Q4-master.zip`.
- Owner decision 2026-11-29: skip the extra backup step. The existing loaders still call `backup_fresh(backup_dir)`, which needs a dump of at least 1 MiB made within seven days. Pass `--backup-dir /media/thesix/ggTrader-data/db-dumps`; `ggtrader_20261129.dump` (12,019,610,762 bytes, 2026-11-29 04:52) satisfies it. Do not add or use a bypass flag against `ggtrader`.
- State in the hand-off that the live volume is treated as unbacked-up beyond that dump.
- Inspect the live schema read-only before any write. Filter and key rules from CLAUDE.md apply; write timestamps as naive UTC.
- New tables are append-only (same trigger approach as `kaggle_chars.mcgill`) and each import records one `ref.loads` row with source, hash, parser version, counts, loader Git SHA, actor and time.
- Tests run only through `scripts/run_tests.sh` with targeted paths, one run at a time. Real loads run through `scripts/run_capped.sh`.
- Types on every argument and return, Ruff clean, lines ≤ 100, one-line module docstring.
- Builders: Codex Terra. Reviewers: Codex Sol plus one other vendor (Gemini or Claude Opus). Nothing is merged, pushed or loaded into `ggtrader` without the owner's yes.

## Review Focus

- Spread key that matches no CRSP stock: the row must load with `permno` NULL and be counted, never dropped or guessed.
- Spread key that matches more than one permno (hash collision or duplicate permno strings): the loader must fail, not pick one.
- Predictors column names that collide after lowercasing (for example `AM` and `am`): the loader must fail naming the pair.
- Predictors values of NaN or infinity: store NULL and count them, as `mcgill._prepare` does.
- Loading the same file twice: the second run must stop with `AlreadyLoaded`, not duplicate rows.
- A load interrupted halfway: a rerun must resume from the committed chunks and finish with the same row count as a clean load.
- SEC zips already loaded for a quarter: the second load must not duplicate `sec.index_entries` rows.

---

## File Structure

- Create `sql/gap_data_schema.sql`: DDL that creates `market.spread_monthly` and `kaggle_chars.oap_predictors` with append-only triggers.
- Create `src/ggTrader/data/gap_import/__init__.py`: empty package marker with docstring.
- Create `src/ggTrader/data/gap_import/spread.py`: spread parser, key mapping and loader.
- Create `src/ggTrader/data/gap_import/predictors.py`: predictors parquet reader and loader.
- Create `src/ggTrader/data/gap_import/sec_zips.py`: adapter from downloaded SEC zips to `CacheEntry`.
- Modify `src/ggTrader/cli/cmd_db.py`: add `spread`, `oap` and `sec-gap-index` subcommands next to `mcgill` (line 44 `BACKUP_CHECKED`, line 81 `mcgill` parser, line 251 dispatch).
- Create `tests/db/test_gap_import_spread.py`, `tests/db/test_gap_import_predictors.py`, `tests/db/test_gap_import_sec_zips.py`.
- Modify `docs/kaggle_import_runbook.md`, `docs/cli_reference.md`, `docs/changelog.md`.

Tests use a scratch database (`--db-url-env NAME`) like the existing import tests; look at `tests/db/` for the fixture and copy it.

---

### Task 1: Spread file loader

**Files:**
- Create: `sql/gap_data_schema.sql` (spread table part), `src/ggTrader/data/gap_import/__init__.py`, `src/ggTrader/data/gap_import/spread.py`
- Modify: `src/ggTrader/cli/cmd_db.py`
- Test: `tests/db/test_gap_import_spread.py`

**Interfaces:**
- Consumes: `begin_load`, `commit_chunk`, `complete_load`, `fail_load`, `LoadFailed`, `AlreadyLoaded` from `ggTrader.data.kaggle_import.loadlog`; `verify_sha256`, `backup_fresh`, `free_space_ok` from `...kaggle_import.guards`; `kaggle_crsp.daily` for CRSP permnos.
- Produces: table `market.spread_monthly(load_id bigint, md5_key text, permno bigint NULL, yyyymm int, month_end date, spread, edgems, edges, edge, chl, hj, qm, qw double precision)`; `def permno_key_map(permnos: Sequence[int]) -> dict[str, int]`; `def load_spread(conn: connection, csv_path: Path, sums_file: Path, *, backup_dir: Path | None, db_free_path: Path, batch_rows: int = 200_000) -> int` returning the load id; CLI `ggt db import spread`.

- [ ] **Step 1: Discover the key scheme (read-only, no database write).** In a scratch script outside the repo, take 1,000 distinct `MD5KYPERMNO` values from `data.csv` and test the hash of `str(permno)` (and `f"{permno}"` zero-padded variants) for every distinct CRSP permno from `kaggle_crsp.daily`. Record which encoding matches and the match rate for the full distinct-key set. If no encoding matches any key, stop and report to the owner; do not guess.
- [ ] **Step 2: Write the failing tests.**
  - `test_permno_key_map_uses_discovered_encoding`: a two-permno list returns a dict keyed by the 32-hex hash with the permno as value.
  - `test_unmatched_key_loads_with_null_permno`: fixture CSV with one unknown key loads, `permno IS NULL`, and `ref.loads.checks->>'unmatched_rows'` equals 1.
  - `test_duplicate_mapping_fails`: two permnos hashing to the same key raises `LoadFailed`.
  - `test_rejects_bad_header`: header other than `MD5KYPERMNO,YYYYMM,SPREAD,EDGEMS,EDGES,EDGE,CHL,HJ,QM,QW` raises `LoadFailed`.
  - `test_second_load_of_same_file_raises_already_loaded`.
  - `test_empty_numeric_cells_are_null`: blank `EDGEMS` loads as NULL, not 0.
- [ ] **Step 3: Run the tests.** `scripts/run_tests.sh tests/db/test_gap_import_spread.py` — expect FAIL (module missing).
- [ ] **Step 4: Implement** the DDL, `permno_key_map` and `load_spread` in `spread.py`, following `load_mcgill`: verify hash, check header, count rows, check free space, `begin_load(dataset="spread-monthly", ...)`, stream batches of `batch_rows`, convert `yyyymm` to `month_end` (last day of the month), set non-finite floats to NULL, `COPY` each batch, commit each chunk. Record `unmatched_rows` and `distinct_unmatched_keys` in the load's `checks`. Add `PARSER_VERSION = "spread-v1"`.
- [ ] **Step 5: Run the tests.** Same command — expect all PASS.
- [ ] **Step 6: Add the `spread` CLI subcommand** with the same flags as `mcgill` (`--use-configured-db`, `--db-url-env`, `--file`, `--sums`, `--backup-dir`, `--db-free-path`, `--yes`), include `spread` in `BACKUP_CHECKED`, and add a test that `ggt db import spread --help` exits 0.
- [ ] **Step 7: Write the sums file** from the manifest into a scratch path (`<sha256>  data.csv`) and run the loader against a scratch database copy of the schema. Confirm: row count equals `wc -l - 1`, `SELECT count(DISTINCT md5_key)` matches the file, and the match rate equals Step 1's.
- [ ] **Step 8: Commit** `git add sql src tests && git commit -m "Add spread file loader"`.

---

### Task 2: Predictors loader

**Files:**
- Create: `src/ggTrader/data/gap_import/predictors.py`
- Modify: `sql/gap_data_schema.sql` (predictors table), `src/ggTrader/cli/cmd_db.py`
- Test: `tests/db/test_gap_import_predictors.py`

**Interfaces:**
- Consumes: the loadlog and guards helpers from Task 1; `kaggle_chars.mcgill` as the layout model.
- Produces: table `kaggle_chars.oap_predictors(load_id bigint, permno bigint, yyyymm int, month_end date, <209 lower-case double precision columns>)`; `def predictor_columns(schema: pa.Schema) -> list[str]` returning lower-cased names and raising `LoadFailed` on a collision; `def load_predictors(conn: connection, parquet_path: Path, sums_file: Path, *, backup_dir: Path | None, db_free_path: Path, batch_rows: int = 50_000) -> int`; CLI `ggt db import oap`.

- [ ] **Step 1: Generate the DDL column list** from `Predictors.parquet`'s schema (read the schema only, no data) and write the `CREATE TABLE` into `sql/gap_data_schema.sql`, with a primary-key-like unique index on `(load_id, permno, yyyymm)`. Confirm `permno` and `yyyymm` are the only non-measure columns and that the other 209 are numeric; if any is not, stop and list it.
- [ ] **Step 2: Write the failing tests.**
  - `test_predictor_columns_lowercases`: `["permno","yyyymm","AM","AOP"]` → `["permno","yyyymm","am","aop"]`.
  - `test_predictor_columns_rejects_collision`: `["AM","am"]` raises `LoadFailed` naming both.
  - `test_nan_and_inf_become_null`: a two-row fixture parquet with NaN and inf loads as NULL, and `checks->>'nulled_values'` counts them.
  - `test_month_end_from_yyyymm`: `199302` → `1993-02-28`.
  - `test_second_load_raises_already_loaded`.
  - `test_resume_after_interrupt`: fail after chunk 0 (monkeypatch the copy of chunk 1 to raise), rerun, final row count equals the fixture's.
- [ ] **Step 3: Run the tests** — expect FAIL.
- [ ] **Step 4: Implement** `predictor_columns` and `load_predictors`. Read the parquet by row group (`pq.ParquetFile.iter_batches(batch_size=batch_rows)`) so the 1.9 GB file never sits in memory at once. Reuse the NaN and infinity handling from `mcgill._prepare`. `PARSER_VERSION = "oap-v1"`, dataset `"oap-predictors"`. Estimate bytes per row from the column count (209 × 8 plus overhead) for the free-space check.
- [ ] **Step 5: Run the tests** — expect PASS.
- [ ] **Step 6: Add the `oap` CLI subcommand** as in Task 1 Step 6.
- [ ] **Step 7: Scratch-database full-size load** under `scripts/run_capped.sh` (MemoryMax 6G). Confirm `count(*) = 5544521`, `count(DISTINCT (permno, yyyymm))` equals the same, and report the share of `permno` values present in `kaggle_crsp.daily`.
- [ ] **Step 8: Commit** `git add sql src tests && git commit -m "Add predictors loader"`.

---

### Task 3: SEC 1994–1998 quarterly indexes

**Files:**
- Create: `src/ggTrader/data/gap_import/sec_zips.py`
- Modify: `src/ggTrader/cli/cmd_db.py`
- Test: `tests/db/test_gap_import_sec_zips.py`

**Interfaces:**
- Consumes: `load_index(conn, entries, *, backup_dir, db_free_path, only_quarters, margin_bytes)` and `CacheEntry` from `ggTrader.data.sec_import`; `quarter_of(url)` expects a URL ending in `.../1994/QTR3/master.idx`-style names — read it first and match its parsing.
- Produces: `def entries_from_zips(folder: Path) -> list[CacheEntry]` (kind `"quarterly_index"`, status 200, `content_sha256` of the zip body, synthetic URL that `quarter_of` accepts); CLI `ggt db import sec-gap-index`.

- [ ] **Step 1: Read `CacheEntry`, `quarter_of` and `read_master_zip`** and note the exact fields the loader needs. If `read_master_zip` can read the downloaded zips as they are, the adapter only builds entries; if not, stop and report the difference.
- [ ] **Step 2: Write the failing tests.**
  - `test_entries_cover_eighteen_quarters`: a fixture folder with 18 tiny valid zips yields 18 entries, quarters `1994Q3` to `1998Q4`.
  - `test_entry_hash_matches_file`: `content_sha256` equals the file's SHA-256.
  - `test_missing_zip_is_reported`: removing one file makes `entries_from_zips` raise `LoadFailed` naming the quarter.
  - `test_load_is_idempotent`: loading the same fixture twice leaves `sec.index_entries` row count unchanged after the second call (or raises `AlreadyLoaded`, matching `load_index`'s existing behavior; assert whichever it does and name it in the test).
- [ ] **Step 3: Run the tests** — expect FAIL.
- [ ] **Step 4: Implement `entries_from_zips`** and the CLI subcommand that calls `load_index` with `only_quarters` set to the 18 quarters.
- [ ] **Step 5: Run the tests** — expect PASS.
- [ ] **Step 6: Scratch-database load of the real 18 zips.** Confirm the new `date_filed` range starts in 1994 and ends before 1999-01-04, and the existing rows from 1999 onward are unchanged (same count as before).
- [ ] **Step 7: Commit** `git add src tests && git commit -m "Add SEC 1994-1998 index adapter"`.

---

### Task 4: Reviews, live loads and docs

**Files:**
- Modify: `docs/kaggle_import_runbook.md`, `docs/cli_reference.md`, `docs/changelog.md`, `docs/next_steps.md`

- [ ] **Step 1: Two independent reviews** from different vendors (Codex Sol and Gemini or Claude Opus), each given the diff, not the conclusions. Fix findings and rerun the targeted tests.
- [ ] **Step 2: Owner gate.** Report the scratch-load results (row counts, spread match rate, predictor permno coverage, SEC date range) and wait for the owner's yes before any write to `ggtrader`.
- [ ] **Step 3: Apply the schema** to `ggtrader`: `ggt db import apply-ddl --use-configured-db --backup-dir /media/thesix/ggTrader-data/db-dumps --yes`. Check that the existing tables are unchanged.
- [ ] **Step 4: Run the three live loads one at a time**, overnight, under `scripts/run_capped.sh`: spread, then SEC gap quarters, then predictors. After each, query the counts and compare with the scratch results; stop on any difference.
- [ ] **Step 5: Record the loads** in the runbook (load ids, counts, hashes) and update the changelog and `docs/next_steps.md`.
- [ ] **Step 6: Commit** the docs. Do not merge or push without the owner's yes.

---

## Self-Review

- **Coverage:** spread (Task 1), predictors (Task 2), SEC 1994–1998 (Task 3), reviews, gates and live loads (Task 4). The owner's backup decision is handled by using the existing freshness guard with today's dump instead of a bypass.
- **Open risks, named rather than hidden:** the spread key encoding is unconfirmed until Task 1 Step 1; the SEC adapter depends on `quarter_of` and `read_master_zip` accepting the downloaded zips (Task 3 Step 1); wide-table loads of 5.5M rows need the disk and memory checks already in the McGill pattern.
- **Out of scope:** using any loaded data in a study, mapping predictors to the McGill columns, and parsing individual SEC filings (the existing `sec.filing_headers` loader).
