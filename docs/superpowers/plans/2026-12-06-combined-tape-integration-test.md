# Combined-tape integration test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Run the eight database-backed tests in `tests/data/test_bars_combined.py` (marked `integration` and `db`; the file's other six tests run in the fast tier) against a throwaway database server and record the real result, so the style-ratchet merge (`05ccc252`) stops carrying an "unverified" gap.

**Architecture:** The tests create and drop their own `ggt_test_<uuid>` database on whatever server `GGT_TEST_DB_URL` names, with the real Kaggle DDL (needs the TimescaleDB extension). Run them on a disposable `timescale/timescaledb:latest-pg16` container (the live image), bound to a Docker-assigned loopback port, with no volume. Nothing touches the live `ggtrader_db` container on port 5433. No code change is needed; the deliverable is a recorded pass or an honest failure report.

**Tech Stack:** Docker, `scripts/run_tests.sh`, pytest markers `integration` and `db`.

**Spec:** none. Sources: `tests/data/test_bars_combined.py`, `tests/data/scratch_db.py` (how `GGT_TEST_DB_URL` is used and which URLs it refuses), `docs/kaggle_import_runbook.md` (scratch-server pattern), the home and project `AGENTS.md`.

## Global Constraints

- Production freeze stays: do not start the trader or its cron, send no broker orders, leave production paper state alone.
- Never point `GGT_TEST_DB_URL` at the live `ggtrader_db` container (host port 5433) or the `ggtrader` database. `tests/data/scratch_db.py` skips the tests in that case; do not set `GGT_TEST_DB_ALLOW_SHARED=1`.
- The scratch container binds to `127.0.0.1` only (a `0.0.0.0` or LAN bind needs the owner's OK), has a memory cap, and is removed at the end.
- Only the controller (the session lead) runs the docker and database commands. A delegate never runs them.
- Tests only through `scripts/run_tests.sh`; never bare pytest. One heavy job at a time.
- Do not print, log or write the scratch password to disk. It lives in one controller shell variable only, with tracing off (`set +x`).
- Report a failure at its measured size. Do not mark the gap closed unless all eight tests ran and passed (a skip is not a pass).

## Review Focus

- Skipped instead of run: all eight tests skip when `GGT_TEST_DB_URL` is missing, so a green "4 skipped" must not count. Expect `8 passed`, `0 skipped`.
- Wrong server: the URL must resolve to the scratch container; the run script rejects port 5433 and any name or port it did not create.
- Missing TimescaleDB extension: the Kaggle DDL runs `CREATE EXTENSION timescaledb`; a plain Postgres image fails at fixture setup.
- Leftover state: the container and any `ggt_test_*` database must be gone afterwards, and `ggtrader_db` untouched.
- Environment-only failures: report any failure that also reproduces on the previous main commit as pre-existing, not as caused by the style ratchet.

---

### Task 1: Run the tests against a disposable TimescaleDB server

**Files:** none changed. Test: `tests/data/test_bars_combined.py`.

**Interfaces:**
- Produces: a container `ggt-scratch-pg-<random>` (removed at the end), the recorded image ID and TimescaleDB version, and pass or fail counts for the eight integration tests in `tests/data/test_bars_combined.py`:
  `test_combined_returns_five_fields_and_flags_from_one_call`, `test_default_release_is_newest_and_id_is_recorded`, `test_withdrawn_or_unknown_release_raises_release_unavailable`, `test_spans_exclude_alive_and_file_end_series_and_mark_successors`, `test_drift_flag_reaches_provenance`, plus the three further `integration` tests in the file (list them with `--collect-only`).

All of it runs in **one controller shell command** so the password never touches disk and cleanup is guaranteed.

- [x] **Step 1: Confirm selection first.** Run `GGT_TEST_DB_URL=postgresql://x:y@127.0.0.1:1/z scripts/run_tests.sh -m integration tests/data/test_bars_combined.py --collect-only -q` (the wrapper passes `-m integration` after its default `-m 'not integration'`; the last one wins). Expected: eight tests listed, none from the fast tier.
- [x] **Step 2: Run, in one script** (`set +x`, `set -eu`):
  1. `NAME=ggt-scratch-pg-$(openssl rand -hex 4); PW=$(openssl rand -hex 16)`; `trap 'docker rm -f "$NAME" >/dev/null 2>&1' EXIT INT TERM` installed before the container starts.
  2. `docker run -d --name "$NAME" --memory 2g --tmpfs /var/lib/postgresql/data -e POSTGRES_PASSWORD="$PW" -p 127.0.0.1::5432 timescale/timescaledb:latest-pg16`.
  3. `PORT=$(docker port "$NAME" 5432/tcp | sed 's/.*://')`; abort unless the mapping shows only `127.0.0.1` and `PORT` is not `5433`.
  4. Wait at most 60 s for readiness with an authenticated probe: loop `PGPASSWORD="$PW" docker exec -e PGPASSWORD "$NAME" psql -U postgres -h 127.0.0.1 -tAc 'select 1'` (fails during init and restart, so it proves the final server is up); abort on timeout and print `docker logs "$NAME" | tail -20`.
  5. Record `docker image inspect timescale/timescaledb:latest-pg16 --format '{{.Id}}'` and `docker exec "$NAME" psql -U postgres -tAc "select default_version from pg_available_extensions where name='timescaledb'"`.
  6. `GGT_TEST_DB_URL="postgresql://postgres:$PW@127.0.0.1:$PORT/postgres" scripts/run_tests.sh -m integration tests/data/test_bars_combined.py -q`. Expected: `8 passed`, no skips. The URL is assigned inline for this one command.
  7. The trap removes the container on success, failure or interrupt.
- [x] **Step 3: Confirm teardown.** `docker ps -a --format '{{.Names}}' | grep -c ggt-scratch-pg` expects `0`; `docker ps --format '{{.Names}}' | grep -x ggtrader_db` still prints `ggtrader_db`.
- [x] **Step 4: If anything fails, decide whether the style ratchet caused it.** Check out `ebf0e4ce` in a throwaway worktree (`git worktree add ../ggTrader-pre-ratchet ebf0e4ce`), run the same one-command script from there with `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python`, and first confirm the imported package path and `git rev-parse HEAD` are the tree under test (the wrapper puts `src` on the path, but the venv's editable install points at main). Remove the worktree afterwards. A failure on both is pre-existing; one only on `05ccc252` is a regression to fix before anything else.

### Task 2: Record the result

**Files:**
- Modify: `docs/kaggle_import_runbook.md` (a short "Running the database tests" paragraph with the Step 2 flow, written with `$PW` rather than any secret, expecting `8 passed`, warning never to use port 5433)
- Modify: this plan (tick the checkboxes and add a one-line result with date, image ID, TimescaleDB version, counts)
- Modify: `docs/changelog.md` only if Step 4 leads to a code, test or data fix (this plan changes no code; `docs/roadmap.md` and `docs/next_steps.md` do not mention this gap, so they need no entry)

- [x] **Step 1: Write the runbook paragraph and the plan result line** from what actually ran.
- [x] **Step 2: Run the shared checks.** `.venv/bin/ruff check .`; `git status` shows only the runbook and this plan changed.
- [x] **Step 3: Report to the owner** in plain words: whether all eight tests ran and passed (or the measured failure and whether it predates the style ratchet), and that the live database was untouched. Commit only if the owner asks.

**Result (2026-12-06, main at `05ccc252`):** `8 passed, 6 deselected` in 2.78 s, no skips. Image `sha256:e2139f5d2fe2e86422da88cdb2f8c4e60a5d560bc6d5ccf6239101d087f56576`, TimescaleDB 2.25.1, container on `127.0.0.1:32768`, removed afterwards; `ggtrader_db` untouched. The runner refused the default 4 GB cap (7.5 GB free, 8 GB needed), so the run used `GGT_TEST_MEM_MAX=2G GGT_HEAVY_MARGIN=2G`. Step 4 (compare against `ebf0e4ce`) was not needed because nothing failed.
