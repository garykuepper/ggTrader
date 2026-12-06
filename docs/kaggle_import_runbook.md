# Kaggle import runbook

**Live status (2026-11-23): loaded.** CRSP daily is load 1, McGill-FIAM load 2, and derived CRSP bars load 3; release 1 is published. The live steps were: take the pre-load baseline with main’s code, apply the schemas, load and compress CRSP, load McGill, derive and compress bars, build the release, then run the closing checks against that baseline. All eight data checks passed. If a release is wrong, use the withdrawal command in step 8 and investigate before publishing a replacement. The live database volume is treated as unbacked-up until the owner confirms otherwise. The gates below apply before further writes.

Before the first load, save the closing checks' baseline on the target with the original code.
After the load, supply it with `--compare-baseline PATH` and describe its origin with
`--baseline-origin TEXT`. Saving a baseline after the change cannot establish the before/after
comparison. Saving is a baseline-only operation: it writes the file before any release exists,
does not run the release checks, and exits nonzero until a later comparison is made.

1. Check the backup: `backup_fresh` requires a dump at least 1 MiB and no older than seven days in the supplied backup directory. A freshness check does not prove a restore works. G1 requires the owner to accept the 2026-11-22 backup or a successful restore drill before any write to `ggtrader`.
2. Apply the schemas after G1: `ggt db import apply-ddl --use-configured-db --backup-dir BACKUP_DIR --yes`. The command refuses to run without a recent dump in the backup directory (`--no-backup-check` exists for scratch databases only and is refused for `ggtrader`). It re-applies the whole Kaggle schema file as well as the newer tables; both are safe to repeat on a database that already has compressed data (tested), and the command gives up after 15 seconds instead of queueing behind a reader that holds a lock. For a scratch target, use `--db-url-env NAME` instead.
3. Run the pilot on a disposable database server using an environment variable containing its connection: `scripts/run_capped.sh .venv/bin/python scripts/kaggle_pilot.py --scratch-url-env GGT_SCRATCH_URL --file CRSP.parquet --sums SHA256SUMS.txt --out results/kaggle_pilot/pilot.json`. The optional `--year` selects a year. The pilot creates and drops a scratch database and measures a load, compression and reload. At G2 the owner approves projected size, peak disk use and free-space margin before a full load.
4. After G1 and G2, load CRSP: `ggt db import crsp --use-configured-db --file CRSP.parquet --sums SHA256SUMS.txt --backup-dir BACKUP_DIR --db-free-path DB_VOLUME --yes`. The full load automatically runs `compress_kaggle_chunks` after completion; it also vacuums the affected chunks to reclaim space. Row-group subsets and `--year` pilots do not automatically compress. Run compression only after all row groups have landed, since each group can touch every year. Allow time and disk space for the vacuum.
5. Load McGill: `ggt db import mcgill --use-configured-db --file MCGILL.csv --sums SHA256SUMS.txt --backup-dir BACKUP_DIR --db-free-path DB_VOLUME --yes`. The backup and free-space guards run again. `--no-backup-check` is available for scratch work; it does not satisfy G1.
6. Derive and compress bars: `ggt db import derive-bars --crsp-load N --calendar-file CRSP.parquet --backup-dir BACKUP_DIR --db-free-path DB_VOLUME --use-configured-db --yes`. Record the derived load ID.
7. Generate the approved links with `scripts/kaggle_find_links.py --crsp-file CRSP.parquet --out LINKS.csv` and the Yahoo connection selected by `GGT_YAHOO_URL`. Keep the resulting `LINKS.csv.manifest.json` next to the CSV. After G3 and G5 approval, publish: `ggt db import release build --crsp-bars-load N --mcgill-load M --links LINKS.csv --use-configured-db --yes`. The manifest must match the CSV, approved settings, and the raw CRSP file behind the derived load. Review the counts, demoted links and fingerprint. Use `ggt db import release list --use-configured-db` to check the final status and counts.
8. If a release is wrong, withdraw it with `ggt db import release withdraw --release-id N --use-configured-db --yes`; investigate and publish a corrected release.

A load marked `failed` is terminal: correct the cause and start a new load. A running load can resume with the same file and parser; do not read partial data. Use `kaggle_crsp.daily_of(load_id)` and `kaggle_chars.mcgill_of(load_id)` to read completed loads.

Derived-load `file_sha256` identifies its derivation inputs rather than a physical file. Its
`checks.derivation_identity` records the parent load, raw file and parser, a SHA-256 of the ordered
calendar timestamps, the derivation version, and chunk layout. A running derivation resumes only
with the same identity; to use a changed calendar or chunk layout, first mark the old running
load failed, then start a new derivation.

To exercise the backup restore, set an administrative connection to the server hosting the `ggtrader_db` container in an environment variable and run `scripts/run_capped.sh .venv/bin/python scripts/kaggle_restore_drill.py --scratch-url-env GGT_SCRATCH_URL --out results/kaggle_restore_drill.json`. Use `--dump`, `--expected`, and `--sums` to select the backup and its evidence when needed. The drill creates a scratch database on that server and runs `pg_restore` inside the `ggtrader_db` container, so the connection and container must refer to the same server. It can consume substantial disk space; the live database is not the restore target.

Further owner gates: G3 approves the written link table after calibration; G4 approves wiring the dead-stock rule into the engine; G5 approves the first release before publication. See the [implementation plan](superpowers/plans/2026-11-22-kaggle-import-version-one.md) for the evidence at each gate.

A published release reads Yahoo bars only through the date recorded in its Yahoo fingerprint.
Release publication first builds the release and its records in one transaction, then seals it as
published. A building release is unavailable to readers; published and withdrawn releases cannot
gain new child records.
Rows added after that date are excluded; Yahoo rows within the horizon remain mutable and can
trigger the release's drift check.

## Known limits of version one

- Check 4 can accept CRSP rows before the first Yahoo date in a column that should contain only
  Yahoo data after a link is rejected.
- Check 5 compares most named stocks with the release's own records. It can pass when optional
  names are absent, so it is not an independent confirmation of every historical identity.
- Checks 9 through 13 are labelled `covered_by_tests`; the closing-check script does not run
  those suites. Run the listed tests separately.
- The guard against running beyond the end of the CRSP file uses each column's last valid bar
  date. A stock that ended on that date can be refused, while a file-end stock with missing last
  prices can escape that guard.
- The link manifest's Yahoo fingerprint is recorded but not checked again when building a release.
  Yahoo symbols without an end-of-life record have no forced exit.
- A combined-data read has a fixed cost of roughly three to five seconds per call on the
  rehearsal database.
- A manually committed `building` release cannot be read, but can still be published by a later
  direct database update. Do not publish or add records to such a release by hand.

## Dumps and restore drill (stage 0a)

A dump is a database backup file. The live volume is treated as unbacked-up until the owner
confirms otherwise; a recent dump alone does not prove it can be restored. The owner must approve
live database writes and accept the backup or a successful restore drill before those writes.
Among the SEC loaders, only `ggt db import sec-gap-index` accepts `--no-backup-check`, and only on a scratch database.
`sec-index` and the other SEC loaders require a dump at least 1 MiB and at most seven days old in
`--backup-dir`. Confirm sufficient free space on the database drive and pass its
path as `--db-free-path` before loading.

Create a dump with `scripts/run_capped.sh .venv/bin/python scripts/db_dump.py --out-dir /media/thesix/ggTrader-data/db-dumps/`.
The output directory must already exist. The script writes `ggtrader_YYYYMMDD.dump.part` while
working and renames it to `ggtrader_YYYYMMDD.dump` on success. If the before and after snapshots
(the recorded counts and content digests) differ, because something wrote to the database during
the dump, it discards that dump and takes the dump once more. If the second try also differs, it
keeps `ggtrader_YYYYMMDD.dump.mismatch` for inspection and exits 3; a mismatch file of an earlier
day is deleted on the next run. The checksum line is written before the final rename.
The exit codes are 0 for success, 1 for a failure, 2 for an invalid output directory or
insufficient space, and 3 for a snapshot mismatch. Digests are computed with the database
session time zone pinned to UTC. The directory also holds `SHA256SUMS` and dated counts files,
and an `attempts/` subfolder with the superseded and failed runs from the first drill. The
installed user timer at
`~/.config/systemd/user/ggtrader-db-dump.timer` runs Sunday at 04:30 and keeps four dumps.

Run a restore drill (a test restore into a disposable container) with:

```text
scripts/run_capped.sh .venv/bin/python scripts/db_restore_drill.py --dump DUMP --counts COUNTS_JSON --out REPORT_JSON
```

`--sums PATH` selects a checksum file; otherwise the drill uses `SHA256SUMS` beside the dump.
`--image IMAGE` selects the container image, and `--keep` retains the scratch container and files.
`--scratch-root PATH` chooses the folder where the test builds its temporary copy of the database (the default is the `thesix` RAID). The full database needs about 25 GB and many small writes, which slow other jobs on a spinning RAID, so for a daytime or busy-drive test use a folder on the main drive outside the git checkout; the free-space check follows that folder's drive, and `/` or a folder inside the repository is refused.
The report's `ok` says whether all recorded counts and digests matched; `stage` identifies where a
failure occurred and `error` names its error type. `server_message`, when present, is the database
server's primary error message. `catalog_version_aligned` says whether the drill updated the
stored TimescaleDB version note. The live database records TimescaleDB 2.25.0 in its catalog
(the database's internal records), although 2.25.1 is installed. A real restore must align that
note to the installed version before `SELECT timescaledb_post_restore()`:

```sql
UPDATE _timescaledb_catalog.metadata SET value = '<installed version>' WHERE key = 'timescaledb_version';
```

The drill performs this alignment automatically and reports whether it changed a row.

## Running the database tests

Tests marked `integration` and `db` (for example the eight in `tests/data/test_bars_combined.py`) create a throwaway `ggt_test_<id>` database on the server named by `GGT_TEST_DB_URL`. Skip the live container: run them on a disposable TimescaleDB container, which the Kaggle schema needs for its hypertables. Only the controller runs these commands.

1. Start `timescale/timescaledb:latest-pg16` with a random password in a shell variable, a memory cap, `--tmpfs /var/lib/postgresql/data` and a Docker-assigned loopback port (`-p 127.0.0.1::5432`). Install a trap that removes the container on exit. Refuse port 5433 and any non-loopback binding.
2. Wait until an authenticated `select 1` works inside the container.
3. Run `GGT_TEST_DB_URL=postgresql://postgres:$PW@127.0.0.1:$PORT/postgres scripts/run_tests.sh -m integration tests/data/test_bars_combined.py -q`. Expect `8 passed` and no skips; a skip means the variable did not reach the run. If the runner reports too little free memory for its default 4 GB cap, set `GGT_TEST_MEM_MAX=2G GGT_HEAVY_MARGIN=2G` for this run.
4. Check `docker ps -a` shows no `ggt-scratch-pg` container left and `ggtrader_db` still runs.

To run every `integration` test (523 on 2026-12-06) on the same server, use `scripts/run_tests.sh -m integration -rs -q` and set three more things in the same shell command:

- `GGT_SCRATCH_DB_ADMIN_URL`, the same server URL, for `tests/paper/test_persist_real_db.py`.
- `POSTGRES_CONNECTION_STRING`, written with the `postgresql+psycopg2://` prefix (plain `postgresql://` makes SQLAlchemy look for the uninstalled `psycopg` driver), pointing at an empty scratch database. Eight tests (`test_cached_yfinance_loader.py`, `test_google_trends_data.py`, `test_negative_cache.py`, `test_persist.py`, `test_fred_data.py`) use the project's usual engine.
- A `public.ohlcv` table in that scratch database, with the live table's columns (`timestamp` timestamp, `symbol` varchar(20), `interval` varchar(5), `open`, `high`, `low`, `close`, `volume` double precision, `trades` integer, `venue` varchar(20) default `'kraken_spot'`) and primary key `(timestamp, symbol, interval, venue)`. Read the layout from the live database with `\d public.ohlcv` (read only); the DDL is not in the repository. One test needs it.

One test skips on purpose: `test_membership_db_integration.py:200` reads the production database and needs `GGT_TEST_PROD_READONLY=1`. Last full run, 2026-12-06: 520 passed, 1 skipped, 2 failed. The two failures were membership tests whose fixed "today" no longer matched the wall clock and whose expected source list predated `sp_press_listing`; both are fixed in the tests.

Never point `GGT_TEST_DB_URL` at port 5433 or the `ggtrader` database. Last run: 2026-12-06, image `timescale/timescaledb:latest-pg16` (id `sha256:e2139f5d2fe2`), TimescaleDB 2.25.1, `8 passed`, on main at `05ccc252`.

## SEC imports and records

The four SEC loaders record saved responses, quarterly filing index entries, filing headers, and
frozen study labels respectively. `ref.load_files` records source paths, hashes (content
fingerprints) and sizes; `ref.load_coverage` records what each load covers; and
`ref.integrity_checks` stores integrity-check results. The SEC tables hold fetched-file records,
index entries, headers and death labels. Every load, the older market-data loads included, must carry exactly one coverage label to complete: the three older loaders now write theirs, and the database refuses to complete a load without one. A coverage label describes the scope of stock data:
`includes_dead_stocks` includes stocks that later ended; `survivors_only` includes only survivors;
`partial_dead_stocks` includes some ended stocks; `large_stocks_only` covers large stocks;
`unaudited_sample` is a sample whose coverage has not been checked; and `not_a_stock_source`
means the data is not a stock source. SEC loads use `not_a_stock_source`. See the
[CLI reference](cli_reference.md) for the commands and their dry runs. These new SEC loads have
not yet been run against the live database.

### Recovering from an interrupted SEC load

A load that stopped halfway stays `running`. Run the same command again with the same inputs and it resumes where it stopped. If the cause has to be fixed by changing the inputs (a different `--only-quarter`, a repaired cache), the new run is refused because the old one is still open; close the old one first:

```text
ggt db import fail-load --load-id N --reason "why" (--db-url-env NAME | --use-configured-db) --yes
```

Only a `running` load can be closed this way; a finished load is never changed. `ggt db verify-data` lists any load that is still `running`.

Each retained load counts toward a limit of two per kind of data. A rerun of an identical cache, index or header load stops with "already loaded"; an identical label file returns the existing load number.

SEC complete-load readers are `sec.fetched_files_of(load_id)`, `sec.index_entries_of(load_id)`, `sec.filing_headers_of(load_id)` and `sec.death_labels_of(load_id)`, which refuse a load that is not complete, so a half-finished or failed load never shows up in a study. A direct `SELECT` on the tables is not blocked (the research session logs in as the database owner); the study checker is expected to insist on these readers. For filtered reads of the big filing list (one company, one year) use the view `sec.index_entries_complete` (rows of completed loads only) with a `load_id` filter: it answers in milliseconds, while `index_entries_of(n)` builds the whole load first and takes about 16 seconds. All four SEC tables, the filing list included, refuse `UPDATE`, `DELETE` and `TRUNCATE`.

A command that finds nothing to load (a wrong `--folder`, a label file with no readable rows) stops with an explanation instead of recording an empty load. Rows that cannot be read are set aside with their reason, are counted in the preview, and are reported by `ggt db verify-data`.

### Price tables side by side and their edit protection

`market.prices_daily_sources` is a read-only view that lists every daily price set with its own
label and nothing merged: `crsp_daily` (the raw CRSP file; `raw_close` is the absolute price,
`is_midpoint` marks a negative price, which is a bid-ask midpoint, and `total_return` is CRSP's
return), `crsp_derived_bars` (the spell-chained series in `adj_close`, with the raw price in
`raw_close`) and `yahoo` (adjusted prices in the `adj_*` columns; Yahoo rows have no load number and
the loader overwrites them in place, so the adjustment date is not recorded). A query must name
the source it wants or it sees every source's rows; the view never picks a "best" source. Rows of
loads that are not complete are hidden. Filter on `permno` (CRSP) or `symbol` (Yahoo) and on `date`
to use the table indexes: one stock on one date answers in about 26 milliseconds. Each later price
source is added as another branch of the view once it is loaded.

`kaggle_crsp.daily`, `market.daily_bars` and `kaggle_chars.mcgill` refuse `UPDATE`, `DELETE` and
`TRUNCATE` ("append-only table"). TimescaleDB does not allow an "always enabled" trigger on a table
with compression on, so these triggers are the ordinary kind: they stop every normal statement,
including on compressed chunks, but a superuser who sets `session_replication_role` to `replica`
(as a restore does) can step around them. No loader edits or deletes rows in these tables.

The downloaded 1994–1998 SEC gap uses dataset `sec-index-1994-98`; ordinary quarterly
imports retain dataset `sec-index`. The complete index view and load-specific reader include
both datasets. Only gap imports reject overlapping quarters in another running or complete load;
ordinary index imports may include previously loaded quarters.

The predictors parser version changed from `oap-v1` to `oap-v2` when chunks were cut at row-group
boundaries (112 chunks, not 111). A `running` `oap-v1` load is never resumed; close it with
`ggt db import fail-load` before the first `oap-v2` load, or it keeps counting toward the
two-load limit and `verify-data` keeps reporting it.


## Downloaded gap data: prepared loaders

The spread, Open Source Asset Pricing (OAP) predictor, and 1994Q3–1998Q4 SEC index loaders are
built and reviewed. Their real files were tested only in disposable scratch databases. **No live
gap-data load has happened yet**; wait for the owner's yes before writing to `ggtrader`. Treat the
live volume as unbacked-up beyond the existing dump. The paper trader and its cron stay stopped.

Apply the schemas first using `ggt db import apply-ddl --use-configured-db --backup-dir BACKUP_DIR
--yes` after authorization. The spread CSV and predictor Parquet commands are `ggt db import
spread` and `ggt db import oap`; each needs `--file`, `--sums`, `--db-free-path`, a database target,
a backup choice and `--yes` to write. A sums file records the manifest's SHA-256 fingerprint and
filename separated by two spaces; keep it outside the source folder if making a scratch copy.
`ggt db import sec-gap-index --folder PATH` validates all 18 archives against `MANIFEST.json` and
needs the same target, backup choice, database-volume path and confirmation. See the [CLI
reference](cli_reference.md#market-data-imports) for the complete flags. Only a scratch target may
use `--no-backup-check`.

The tables are `market.spread_monthly` for monthly bid-ask spreads (the gap between quoted buy and
sell prices), `kaggle_chars.oap_predictors` for stock measures, and `sec.index_entries` for filing
indexes. Each row has a `load_id` identifying its import. For the first two tables, join `ref.loads`
on `load_id` and filter `status = 'complete'` and the chosen load ID; direct table reads can include
unfinished loads. For the SEC gap use `sec.index_entries_complete` filtered by the chosen `load_id`,
or `sec.index_entries_of(load_id)`; the gap dataset is `sec-index-1994-98`. Spread keys without a
match in completed CRSP stock identifiers remain in the table with NULL `permno` (unknown stock
identifier), and the load checks count them. The spread and OAP coverage label is
`unaudited_sample`, meaning their stock coverage has not been audited; SEC indexes are labeled
`not_a_stock_source`.

Use `scripts/run_capped.sh` for each full import, one heavy job at a time across worktrees. The test
wrapper and capped runner share a lock and wait for one another; do not bypass it or stop another
job. The load resumes committed batches after recoverable interruptions. Run `ggt db verify-data
--deep` with an explicit database target after a load to check stored row counts and rehash recorded
source files. Research use still needs an evaluation of data coverage and rights.
