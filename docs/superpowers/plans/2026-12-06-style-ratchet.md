# Style ratchet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Ruff enforce the Google Python Style Guide rule families `ANN`, `D`, `N` and `PLC0415` on `src/ggTrader`, with every finding fixed or listed as a survivor.

**Architecture:** One task per rule family, in order. Each task adds the family to `ruff.toml` (`select` and the `"!src/ggTrader/**"` per-file-ignore together), fixes the findings with behavior-preserving edits, and commits. No logic changes, no deploy.

**Tech Stack:** Ruff 0.17.4 (`.venv/bin/ruff`), `scripts/run_tests.sh`, `scripts/verify_pins.py`.

**Spec:** `docs/superpowers/specs/2026-12-05-style-ratchet-design.md` (approved 2026-12-06).

## Global Constraints

- Production freeze: no deploy, no broker orders, no change to paper state. Edits are style only.
- Tests only through `scripts/run_tests.sh`, targeted paths; one heavy job at a time. Never bare pytest.
- Keep the inherited `self.logger` on `YFinanceDataLoader` untouched (used 8 times in `CachedYFinanceLoader`, read or set by three tests).
- No renames of public classes, exceptions or modules; `N818` and `N999` stay off.
- Do not edit byte-pinned files: `src/ggTrader/utils/study.py`, `src/ggTrader/utils/io.py`, nor any path with `do_not_edit=yes` in `research/CODEMOVED.csv`.
- Each commit message ends with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Docstrings follow the Google style; code stays within 100 columns.

## Shared check (referenced by every task as "the shared check")

Run from the repo root and require all to pass:

1. `.venv/bin/ruff check .` and `.venv/bin/ruff format --check src`
2. Targeted tests via `scripts/run_tests.sh <paths> -q` for the folders the batch touched
3. `python scripts/verify_pins.py --expect MATCH=6,MOVED-MATCH=4,HISTORY-MATCH=18,FAIL=0`, and `git diff --name-only` contains neither pinned file above nor any `do_not_edit=yes` path
4. Every finding is fixed or listed as a survivor in `ruff.toml` with a one-line reason; merge into an existing key for that file where one exists
5. One bullet added at the top of `docs/changelog.md` (format `- 2026-12-06: <what changed and why>.`)

## Review Focus

- A fix that changes a docstring's displayed text (backslashes, capitalization). Test: `tests/utils` or the owning folder still passes and `git diff` shows docstring-only hunks in Task 2.
- A moved import that a test patches at call time. Test: targeted tests of the touched folder pass after each file in Task 4.
- A rename that breaks a keyword caller (`pairwise_correlation`). Test: `grep` shows positional calls only, and `tests/data/kaggle_import` passes.
- An `__init__` annotated differently from its parent signature. Test: `tests/data` and `tests/paper` pass.
- A new rule that fires outside `src` because the negated ignore missed a code. Test: `ruff check .` is clean.

---

### Task 1: Return types (`ANN` minus `ANN401`)

**Files:**
- Modify: `ruff.toml` (replace `"ANN001", "ANN201"` with `"ANN"` in `select` and in the `"!src/ggTrader/**"` list; add `"ANN401"` to `ignore` with a comment: `Any` is the honest type at pandas and vectorbt boundaries)
- Modify (19 findings): `cli/cmd_db.py:404,425,438,446,480`; `data/historical/timescaledb_loader.py:21`; `data/kaggle_import/crsp.py:42,86`; `data/kaggle_import/mcgill.py:34,57,190`; `data/live/cached_yfinance_loader.py:45,81`; `data/live/tiingo_loader.py:42`; `data/live/yfinance_loader.py:18`; `engine/stats.py:62,105`; `paper/planning.py:75,279` (all under `src/ggTrader/`)
- Test: existing `tests/data`, `tests/paper`, `tests/engine`, `tests/db`

**Interfaces:**
- Produces: every function in `src/ggTrader` has a return annotation; `ruff.toml` selects `ANN`.

- [ ] **Step 1: Enable the family and see it fail.** Edit `ruff.toml` as above. Run `.venv/bin/ruff check src`. Expected: exactly 19 findings, ANN202 and ANN204 only.
- [ ] **Step 2: Annotate each function** with its true return type (`-> None` for every `__init__`; read the body for the rest; `_connect` returns the psycopg2 connection type already imported in that module). Leave `self.logger` alone.
- [ ] **Step 3: Run the shared check.** Test folders: `tests/data tests/paper tests/engine tests/db`.
- [ ] **Step 4: Commit** `style: enforce ANN return types in src/ggTrader`.

### Task 2: Docstring layout (`D` minus `D105`, `D107`)

**Files:**
- Modify: `ruff.toml` (replace `"D100", "D101", "D102", "D103", "D104"` with `"D"` in `select` and the negated list; add `"D105", "D107"` to `ignore`; keep the existing comment that the class docstring covers `__init__`)
- Modify: the files `ruff check --select D --ignore D105,D107 src` reports (126 findings, 44 auto-fixable)
- Test: folders of the touched files

**Interfaces:**
- Produces: Google-convention docstrings across `src/ggTrader`; code unchanged.

- [ ] **Step 1: Enable the family and see it fail.** Run `.venv/bin/ruff check src`. Expected: 126 findings (D205 69, D209 34, D417 12, D212 6, D403 4, D301 1).
- [ ] **Step 2: Apply the safe autofixes** with `.venv/bin/ruff check --select D --ignore D105,D107 --fix src`, then confirm `git diff` shows docstring lines only.
- [ ] **Step 3: Fix the rest by hand:** D205 (blank line after the summary), D417 (add the missing argument description; a real description when the meaning is not obvious from the name), and the two hand cases: `D301` at `data/universe_algebra.py:137` reduces the backslash escape when the `r` prefix is added so the rendered text is identical; `D403` at `engine/selfcheck.py:47` and `engine/stats.py:68,75,158` is reworded so the docstring starts with an ordinary word and `vectorbt` or `inf` stays lowercase later in the sentence.
- [ ] **Step 4: Prove code is unchanged.** Write a throwaway script in the scratchpad that, for each changed file, parses the before (`git show HEAD:<path>`) and after text with `ast`, removes every docstring node, and compares `ast.dump` of the two; expect no difference. Do not commit the script.
- [ ] **Step 5: Run the shared check.** Test folders: every `tests/<area>` matching a touched `src/ggTrader/<area>`.
- [ ] **Step 6: Commit** `style: enforce Google docstring layout in src/ggTrader`.

### Task 3: Naming (`N` minus `N818`, `N999`)

**Files:**
- Modify: `ruff.toml` (add `"N"` to `select` and the negated list; add `"N818", "N999"` to `ignore` with a comment: renaming public exceptions and the `ggTrader` package name is out of scope)
- Modify (10 findings: the 9 `main` reports, plus the `PgConnection` import Task 1's annotations added to `data/live/cached_yfinance_loader.py`): `data/kaggle_import/links.py:36` (`Y` → `y`, `C` → `c` in `pairwise_correlation`; callers pass positionally); `data/live/cached_yfinance_loader.py:59` (`_MAP` → `_map`); `PgConnection`/`PgCursor` aliases in `cli/cmd_membership.py:14`, `data/kaggle_import/ddl.py:3`, `data/membership_events.py:31`, `data/sec_import/ddl.py:3`, `data/universe_db.py:26-27`
- Test: `tests/data`, `tests/data/kaggle_import`, `tests/db`

**Interfaces:**
- Produces: lowercase argument, variable and alias names. `pairwise_correlation(y, c, min_sessions)` keeps its positional signature.

- [ ] **Step 1: Check callers.** Run `grep -rn "pairwise_correlation(\|PgConnection\|PgCursor" src tests scripts research`. Expected: positional calls only, and no import of the aliases from outside their module. If a keyword caller or an outside import appears, stop and keep that finding as a survivor in `ruff.toml` instead.
- [ ] **Step 2: Enable the family and see it fail.** Run `.venv/bin/ruff check src`. Expected: 10 findings (the 9 on `main`, because Task 1's annotation batch adds the `PgConnection` alias in `data/live/cached_yfinance_loader.py`).
- [ ] **Step 3: Rename** the arguments and variable, and give each alias a lowercase name (`pg_connection`, `pg_cursor`), updating every use inside its module.
- [ ] **Step 4: Run the shared check.**
- [ ] **Step 5: Commit** `style: enforce PEP 8 naming in src/ggTrader`.

### Task 4: Imports inside functions (`PLC0415`)

**Files:**
- Modify: `ruff.toml` (add `"PLC0415"` to `select` and the negated list; merge any file-wide survivor into the file's existing key, 10 of the 25 files already have one)
- Modify: the 25 files reporting PLC0415 (77 findings)
- Test: folders of the touched files, plus the combined-tape integration test

**Interfaces:**
- Produces: imports at the top of modules except the keep-lazy cases below, each recorded.

Keep lazy (design section "PLC0415 keep-lazy list"): CLI dispatch in `cli/main.py` and `cli/cmd_db.py` (27 findings, one per-file survivor entry); imports that tests replace at call time, `# noqa: PLC0415 - patched by <test>` at `lab/data.py:77`, `lab/blend.py:91-92`, `lab/cli.py:196`, `cli/main.py:83`, `data/bars.py:236` and the paper CLI `run_paper_trading`; the `registry` import at `lab/blend.py:88`, an init-order dependency that must fail inside strategy discovery's `StrategyModuleError` boundary; the dead-stock helpers (`forced_exit_frames`, `simulation_close`) at `lab/wfo/run.py:590`, resolved at call time on the combined-tape-only path; the cycle at `data/core/index_constituents.py:47` through `universe_db`; the lazy imports recorded in `research/CODEMOVED.csv` (`significance.py`, `fred_data.py`) and the `utils/results.py` provenance import, a deferred heavy dependency with no CODEMOVED row; imports inside an error handler where an import failure is recoverable. Prefer line-level `noqa` so new offenders in those files still fail.

- [ ] **Step 1: Enable the rule and see it fail.** Run `.venv/bin/ruff check src`. Expected: 77 findings.
- [ ] **Step 2: Work file by file.** For each file: move an import to the top only if no test patches it at call time (`grep -rn "<module>" tests`) and the module still imports cleanly (`.venv/bin/python -c "import ggTrader.<module>"`); otherwise annotate per the list above. After each file run its folder's tests via `scripts/run_tests.sh tests/<area> -q`.
- [ ] **Step 3: Find the combined-tape test invocation.** Run `GGT_TEST_DRY_RUN=1 scripts/run_tests.sh -m integration tests/data/test_bars_combined.py` and confirm the printed pytest command ends with `-m integration` after the default `-m 'not integration'`. If it does not, state the working command in the commit message and use it. The test needs the scratch database; if it is unavailable, record "skipped: no scratch DB" instead of passing.
- [ ] **Step 4: Run the shared check.**
- [ ] **Step 5: Commit** `style: enforce top-level imports in src/ggTrader, with recorded exceptions`.

### Task 5: Close-out (orchestrator)

- [ ] **Step 1:** `scripts/run_tests.sh --fast`; expect pass.
- [ ] **Step 2:** `scripts/run_tests.sh -m integration tests/data/test_bars_combined.py` with the invocation confirmed in Task 4; expect pass or a recorded skip.
- [ ] **Step 3:** `.venv/bin/ruff check .` and `.venv/bin/ruff format --check src`; expect clean.
- [ ] **Step 4:** Read the four diffs, rerun the shared check yourself, and report counts and survivors to the owner. Self-review is not independent review; the repo requires two independent reviews from different vendors before merge.
