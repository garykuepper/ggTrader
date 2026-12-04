# Task 2 implementation report

Six independently recalculated synthetic examples match the pinned TaxLotBook source at base
f32a05f4d6d7e44b40b8f363f6c956b1e59ccab5 (SHA-256 e881458bf2dfee671dff202127c54fa2867ff5ce4d43a337d881f8fce52826d3).
See research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting.md and its raw JSON. All values
and source claims were self-reviewed, not independently reviewed. Accounting acceptance remains
blocked: no public opening-lot/pre-window wash-history contract or complete dated tax-funding,
unpaid-balance and insolvency path. The historical Book and tax-lot implementation were unchanged.
The synthetic examples run beside the latter in its own study; the audit invokes that isolated
script as a separate process, avoiding a cross-study private import and a premature shared-code move.

Validation: targeted `scripts/run_tests.sh` passed 2 tests; audit `scripts/study.py check` passed;
Ruff check and format check passed on the changed Python files; `git diff --check` passed. Checking
the older paper-system/tax-lots folder separately reported `study.toml is missing` (pre-existing
study lacks a card). The first red test failed at collection because its new examples module did not
yet exist; no production code was changed. No full suite, independent vendor reviews, strategy
backtests, broker operations, database writes, production changes, deploy, merge or push were run.
The roster was consulted but not regenerated; the audit remains open and does not produce a new
strategy verdict. The lead should reconcile this with the project-wide roster-refresh instruction.

Commit: 7016403d (full SHA recorded by git).


## 2026-12-03 audit fixes

Clarified actual dates and ordering, the replacement case's 2025-01-01 window, and that a
pre-execution commit of the calculations was not established. Completed scaffold and conditional
sharing steps are checked; calculation and comparison steps remain open against their original
wording, as does acceptance. Original JSON, examples fixture and historical Book are unchanged.
The runner now checks both original hashes, requires an output path and refuses the evidence path.
Case 5 terminal liquidation at $1 per Y sells 20 shares, then raises InsufficientCash with $20
cash, no lots and $240 unpaid. This partial mutation needs a caller policy before acceptance.

Checks (host virtualenv, PYTHONPATH=src, worktree source):
- Initial `scripts/run_tests.sh` invocation failed before tests: worktree `.venv` missing.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/audits/b5-c8-accounting/code/tests/test_b5_c8_accounting.py research/paper-system/tax-lots/code/tests/test_b5_c8_examples.py`: before fix, 1 failed and 3 passed; altered fixture ran rather than being rejected. After fix, 5 passed, including rejection of original output path and terminal state. The wrapper used its shared lock and 4G cap.
- `PYTHONPATH=src /home/flynn/ggTrader/.venv/bin/python research/audits/b5-c8-accounting/code/run.py --eval-start 2023-01-01 --eval-end 2025-12-31 --out /tmp/b5-c8-accounting-reproduction.json`: succeeded; JSON comparison confirmed all six values and both hashes match original.
- `/home/flynn/ggTrader/.venv/bin/ruff check research/audits/b5-c8-accounting/code research/paper-system/tax-lots/code/tests/test_b5_c8_examples.py` and `ruff format --check` on those paths: passed.
- `PYTHONPATH=src /home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/audits/b5-c8-accounting`: passed. Initial invocation with separate category and slug arguments failed with usage exit 2.
- `git diff --check`: passed. No full suite or independent reviews; no backtests, broker orders, database writes, production changes, merge or push.
- The first commit attempt stopped at the pre-commit hook because `ruff` was absent from PATH;
  retrying with `/home/flynn/ggTrader/.venv/bin` on PATH passed the hook and committed.

## 2026-12-03 settlement review fixes, round 1

The synthetic single-event journal rejects a second entitlement for the pinned symbol and ex-date, requires receipt source, identity, revision, observed amount and an as-of date through payment, and prevents subsequent actions before that as-of. Economic receipt remains dated at actual payment and recognition evidence at observed date. An altered receipt under the original transaction ID commits a replayable stop using a separate transaction-chain entry; exact retries remain idempotent. Initial close rejects any unpaid remainder before publication. Source and external head remain unverified; no accounting acceptance or independent review is claimed. The receipt schema change means pre-change persisted version 3 journals with receipt commands do not replay under this prototype; historical pinned ledger and results were not modified.

Checks (shared lock, 4G cap):
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py -k 'same_transaction_changed or duplicate_ordinary or tiny_unpaid or requires_observed'`: four failed as expected, though the duplicate case initially had invalid argument names; corrected and reran that case and observed the expected missing rejection.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py -k cutoff_prevents`: one failed as expected before the cutoff guard.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_journal.py`: 67 passed after fixes, covering restart, write failure, retry, chain and unchanged cash.
- First shell edit attempt used unavailable `python` and did not edit; repeated with `python3`.

No broker, database writes, production, external collection, backtest, merge, push or delegates.

## 2026-12-03 settlement review fixes, round 2

- New synthetic manifest version 4 uses an absolute $0.000000001 receipt comparison tolerance
  (zero relative tolerance) and books the computed entitlement amount. A fractional 0.1 + 0.2
  share entitlement at $1 per share accepts an observed $0.30; $0.300001 fails without mutation.
- Canonical JSON now governs duplicate receipt comparison, so an altered `10` to `10.0` under
  the same transaction ID records a stop. Generated stop IDs probe for existing IDs and choose
  an unused suffix; after replacement but failed directory sync, a conflict retry syncs the
  directory before returning the stop. Tests cover a caller-supplied colliding ID and injected
  failure after replacement, including repeated sync failure.
- All version 3 manifests fail closed at create/read/transact with an explicit independent-
  evidence compatibility error; no missing evidence is inferred from dates, and no old bytes are
  changed. Synthetic settled fixtures reproduce version 3 at commits 51c0f486 and 735333c4.
  Version 1 empty manifests and version 2 event-guard behavior remain supported as before;
  version 2 does not settle receipts. The audit states the full compatibility boundary.
- Initial test-first run of the five new cases: five failed for the intended defects. Following
  fixes, the five passed. Final targeted `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python
  PYTHONPATH=src scripts/run_tests.sh` with `test_journaled_ric_settlement.py`,
  `test_comparison_journal.py` and `test_comparison_boundary.py`: 86 passed under the shared lock,
  4G memory cap and no swap. Ruff check and format check on changed Python files and
  `git diff --check` passed.
- This is self-reviewed; source completeness, an independently verified external head,
  independent reviews and accounting acceptance remain open. No production, broker, database,
  live collection, backtest, merge, push or delegate activity occurred. Full test tiers were not
  run under this targeted implementation brief. The research roster was consulted but not
  regenerated; this slice closes no research arc or strategy verdict, and the requested snapshot
  workflow requires a broad independent research survey outside this bounded delegated slice.
- `PYTHONPATH=src /home/flynn/ggTrader/.venv/bin/python scripts/study.py check
  research/audits/b5-c8-accounting` failed with four existing problems: three historical report
  names do not match the study naming rule, and the existing audit test uses a hand-rolled path.
  All four paths/lines existed at 735333c4; they were not changed or moved in this slice.
- Repository-wide `/home/flynn/ggTrader/.venv/bin/ruff check .` passed, and `ruff format --check .`
  passed for 884 files.

## 2026-12-03 independent-head attempt — unresolved

Precommitted crash/retry cases in bb548b58. A temporary mandatory-pin prototype passed five narrow new tests but broke 75 existing journal and settlement tests (12 passed) because callers did not supply pins. It also could not safely distinguish an uncertain receipt-conflict retry from a different caller's generated-looking ID: the existing stop has no bound original request ID. The tentative inference could falsely acknowledge a different operation. The prototype and temporary tests were discarded; journal source is unchanged. See research/audits/b5-c8-accounting/2026-12-03-independent-head-cases.md for the exact collision, proposed direction, tests and limits. No comparison acceptance or independent review is claimed.

After reverting: `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py` — 87 passed, shared lock, 4G no swap. No full tier, broker, DB write, live collection, production, backtest, merge, push or delegates. Roster consulted, not regenerated; no verdict closed.

## 2026-12-03 origin-bound stop prerequisite

See the tracked independent-head cases for the precommitted cases, implementation, compatibility, command and results. Self-reviewed; no external head or accounting acceptance.

`GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py`: 96 passed, shared lock and 4G no-swap cap. Repository Ruff check and format check passed. The eight new cases failed before implementation; extra strengthened assertions were added afterward. Full tier and independent reviews were not run.
