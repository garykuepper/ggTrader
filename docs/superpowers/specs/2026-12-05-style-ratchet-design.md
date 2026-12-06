# Style ratchet: keep `src/ggTrader` clean under PEP 8 and the Google Python Style Guide

Status: revised 2026-12-06 after review by Sol and Neon; awaiting owner approval. Size: a small project, four small batches.

## Intent and why

The refactor is complete and `ruff check` passes. The owner wants Ruff to enforce more of the
Google Python Style Guide so new code follows the same rules.

## Goals

- Enable one group of rules at a time in `ruff.toml`. Limit the new rules to `src/ggTrader`,
  keeping `tests/`, `scripts/` and `research/` outside their scope.
- Preserve behavior and keep the production freeze in force. Make style edits only, with no
  logic changes or deployment.

## Non-goals and anti-goals

- Keep `CachedYFinanceLoader` intact and preserve the cache → yfinance → Tiingo order in
  `fetch_chain.py`. Keep structural refactoring out of this work.
- Preserve the public names of classes, exceptions and modules. Do not rename them.
- Reserve `noqa` for justified survivors, findings deliberately kept.

## Constraints

- Use the pinned Ruff 0.17.4 at `.venv/bin/ruff`.
- Run targeted tests first and one heavy job at a time. Use only `scripts/run_tests.sh` for tests.
- Follow [Pin safety](#pin-safety) for files whose exact contents are recorded.

## Approaches considered

- **A. Stricter rules in batches (chosen by the owner).** One pass of edits gives Ruff rules it
  can keep enforcing.
- **B. One-off sweep.** The smallest edit lets the same gaps recur because it adds no rules.
- **C. Sweep plus structural splits.** Splits exceed the requested scope.

## Order and checks

Work through the numbered batches in order. In each batch, start in `data/live/` and
`paper/signal_runner.py`, then cover the rest of `src`. The 2026-12-05 graphify repository
graph identified `data/live/` as a cluster of style gaps.

Enable each whole rule family except its listed skips. This also enforces already-clean sibling
rules such as `ANN002`, `ANN003`, `N801` and `N802`.

### Shared completion criterion

A batch meets the shared criterion when all of the following hold.

- The batch's rules are added to `select` and the `"!src/ggTrader/**"` per-file-ignore together.
- `.venv/bin/ruff check .` passes from the repo root, as in CI, so a missed ignore shows up
  outside `src`. `.venv/bin/ruff format --check src` passes.
- Targeted tests for the touched folders pass.
- Every finding is fixed or recorded as a survivor with a one-line reason.
- The [pin checks](#pin-safety) pass.
- A batch that touches data or lab code includes the changelog entry.

Make one commit per batch after it meets its completion criterion.

## Pin safety

Run `scripts/verify_pins.py` before and after the edits. The script can fall back to Git history,
so it can pass even when a pinned path has changed. Before each batch, compare the paths you
will edit with the current matching pins, using CI's exact pin counts, and with every
`do_not_edit=yes` entry in `research/CODEMOVED.csv`. Keep those files' contents intact.
`utils/study.py` and `utils/io.py` have zero findings today. `fred_data.py` and
`significance.py` are editable.

## Left to the builder

- Choose the exact survivor list and write the one-line reasons per file.
- For each `D417` (missing argument description), decide whether it needs a real description
  or only the missing argument name.

## Design

Sol and Neon both reproduced the counts below on 2026-12-06 using
`.venv/bin/ruff check --select <rule> src`.

### 1. Return types

Enable `ANN` minus `ANN401` (19 findings). Add `-> None` and other return types.
Keep the inherited `self.logger` attribute intact. `CachedYFinanceLoader` uses it 8 times, and
three tests read or set `loader.logger` (`test_cached_loader_close_failure.py`,
`test_cached_loader_persist.py`, `test_cached_yfinance_loader.py`).

**Done when** the [shared criterion](#shared-completion-criterion) is met and the diff
preserves the inherited logger.

### 2. Docstring layout

Enable `D` minus `D105` and `D107` (126 findings, 44 auto-fixable). Limit source edits to
docstrings. Make two fixes by hand.

- For `D301` at `universe_algebra.py:137`, reduce the backslash escape when adding the raw
  string prefix `r` so the displayed text stays the same.
- For `D403`, reword the 4 lines that start with `vectorbt` or `inf` and keep those terms
  lowercase (`engine/selfcheck.py:47`, `engine/stats.py:68,75,158`).

**Done when** the [shared criterion](#shared-completion-criterion) is met, all source edits
are in docstrings, and both hand fixes meet the conditions above.

### 3. Naming

Enable `N` minus `N818` and `N999` (10 findings; the annotation batch in
[section 1](#1-return-types) adds one alias, so `main` reports 9). Rename `Y` and `C` in
`pairwise_correlation`. The caller check found that every caller passes them by position.
Fix the other `N812` and `N806` findings.

**Done when** the [shared criterion](#shared-completion-criterion) is met, the two parameters
are renamed with positional calls still working, and public names are preserved.

### 4. Imports inside functions

Enable `PLC0415` (77 findings). Move an import to the top of the module only if tests leave
it alone at call time and the move creates no import cycle. Follow the
[keep-lazy list](#plc0415-keep-lazy-list) for imports that stay inside functions.

**Done when** the [shared criterion](#shared-completion-criterion) is met, the imports that
stay lazy follow the list below, and every moved import meets the conditions above.

After the four batches, the orchestrator runs the whole fast tier once with
`scripts/run_tests.sh --fast`. Run the combined-tape integration test by hand with
`scripts/run_tests.sh tests/data/test_bars_combined.py` because the fast tier excludes it.
Both runs must pass to close the work.

### PLC0415 keep-lazy list

- CLI dispatch in `cli/main.py` and `cli/cmd_db.py` (27 findings). Use a per-file survivor entry.
- Imports that tests replace when the function is called. Use
  `# noqa: PLC0415 - patched by <test>` at `lab/data.py:77`, `lab/blend.py:91-92`,
  `lab/cli.py:196`, `cli/main.py:83`, `data/bars.py:236`, and in the paper CLI
  `run_paper_trading`.
- The `registry` import at `lab/blend.py:88`. Hoisting it moves strategy discovery ahead of the
  engine import, so a broken strategy module escapes discovery's `StrategyModuleError`
  boundary; its position is an init-order dependency.
- Resolved at call time on one path: the dead-stock helpers (`forced_exit_frames`,
  `simulation_close`) at `lab/wfo/run.py:590`, reached only from the combined-tape branch.
- Import cycle through `universe_db` at `data/core/index_constituents.py:47`.
- Deliberate lazy imports recorded in `research/CODEMOVED.csv` (`significance.py`,
  `fred_data.py`), plus the `utils/results.py` provenance import, a deferred heavy dependency
  (it has no CODEMOVED row).
- Imports inside an error handler where an import failure is recoverable.

Prefer line-level `noqa` so Ruff still catches new findings in the same files. Merge file-wide
entries into existing `ruff.toml` keys where present (10 of the 25 files already have one).
