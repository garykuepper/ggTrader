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

Precommitted crash/retry cases in bb548b58. A temporary mandatory-pin prototype passed five narrow new tests but broke 75 existing journal and settlement tests (12 passed) because callers did not supply pins. It also could not safely distinguish an uncertain receipt-conflict retry from a different caller's generated-looking ID: the existing stop has no bound original request ID. The tentative inference could falsely acknowledge a different operation. The prototype and temporary tests were discarded; journal source is unchanged. See research/audits/b5-c8-accounting/evidence/2026-12-03-independent-head-cases.md for the exact collision, proposed direction, tests and limits. No comparison acceptance or independent review is claimed.

After reverting: `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py` — 87 passed, shared lock, 4G no swap. No full tier, broker, DB write, live collection, production, backtest, merge, push or delegates. Roster consulted, not regenerated; no verdict closed.

## 2026-12-03 origin-bound stop prerequisite

See the tracked independent-head cases for the precommitted cases, implementation, compatibility, command and results. Self-reviewed; no external head or accounting acceptance.

`GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py`: 96 passed, shared lock and 4G no-swap cap. Repository Ruff check and format check passed. The eight new cases failed before implementation; extra strengthened assertions were added afterward. Full tier and independent reviews were not run.

## 2026-12-03 independent-head implementation

The synthetic journal now requires the caller's expected SHA-256 head at creation, read and transaction. The caller derives and retains the initial head from trusted opening inputs, then retains only heads returned by confirmed operations. A durable guard stop raises `JournalBlocked` with the new result and head. Reads and transactions reload and verify the complete chain under the lock against the external head. An explicit uncertain retry accepts only the immediate successor with the exact identifier, canonical input hash and predecessor; a generated receipt-conflict stop additionally requires its replay-validated original request binding. Recovery syncs the directory before reporting either success or the blocked result. Matching reads sync the directory, including after uncertain creation. The test client retains pins in its own memory, never by reading the journal. Ordered worker tests explicitly pass each returned pin to the next worker; a separate competing-writer test checks that only one writer can advance the same pin.

The caller must durably retain and serialize its head and pending request outside the journal. The journal cannot detect a different request after a failure before replacement, because the failed request left no journal record; a caller must honor its own pending-request discipline. A stale, colocated or uncoordinated pin provides no independent rollback protection. Simulated fsync failures do not prove hardware power-loss behavior. Manifest versions 1, 2 and 4 retain their prior limited replay behaviors; version 3 still fails closed. A synthetic legacy unbound conflict cannot prove the original caller's retry, although a direct-ID uncertain retry can recover its exact immediate successor. Historical pinned evidence was not changed, and no provenance was inferred. Source authenticity, completeness, independent review and accounting acceptance remain open; this is self-review, not permission to compare strategies.

Commands and observations (host virtualenv; the test wrapper held the shared lock, 4G cap and no swap):

- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_independent_journal_head.py`: the first three new tests failed before implementation with `AttributeError: ... no attribute 'initial_head'`; after implementing the API those three passed. That red run established the missing API, not each separate behavioral failure.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_independent_journal_head.py -k creation_recovery`: initially one failed because read did not sync after uncertain creation; after adding the sync, one passed. Other extra cases were added after implementation and were not separately observed failing.
- The first migration run of the three existing journal, settlement and boundary files produced 20 failures, 77 passes and four teardown errors: the new test client's monkeypatch proxy failed teardown and legacy tests still assumed unpinned writers or implicit idempotence. After fixing monkeypatch targeting, the same files produced 13 failures and 84 passes, all traced to legacy pin-handoff/retry expectations and synthetic legacy fixture setup. These were updated to retain or pass explicitly computed and returned pins, and reuse of a confirmed ID now fails. No test obtains a trusted pin from a journal read.
- Final targeted command: `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py research/paper-system/tax-lots/code/tests/test_independent_journal_head.py --tb=short` — 108 passed in 3.47s. This includes rollback, alternate valid opening/command, pre/post replace faults, repeated sync failure, immediate/later/stale retries, competing writers, blocked results, generated-looking IDs, legacy unbound behavior, and prior v1/v2/v3/v4 checks.
- `/home/flynn/ggTrader/.venv/bin/ruff check .` passed. `/home/flynn/ggTrader/.venv/bin/ruff format --check .` passed for 886 files. `git diff --check` passed before this report update.
- The research roster and candidate backlog were consulted. The requested `research-snapshot` skill was not available in the installed skill roots; the roster was not regenerated and no verdict changed. No full tier or independent review was run under this targeted sub-agent brief. No backtest, broker, production, DB write, live collection, merge, push or delegate was used.
- The first staging command returned nonzero because `.superpowers` is ignored even though the report itself is already tracked; the requested files were staged. Updated the tracked report with `git add -u` and retried the commit with the repository virtualenv on `PATH`.

## 2026-12-03 delayed RIC character and lot holding period

Synthetic manifest v5 adds one common-share RIC event whose ordinary character and issuer-eligible
fraction may arrive after ex-date. Registration records each unambiguous original lot quantity and
purchase date. Replay uses subsequent recorded sales of those lot IDs to determine the eligible
quantity, excluding acquisition day and including disposal day within the 121-day window. After
window end the receipt must supply ordinary character, issuer fraction, source, revision, source
availability, and explicit complete-history and no-diminished-risk attestations. Settlement books
qualified and ordinary amounts separately, revises the already paid prior-year assessment, and
fully pays the increase atomically. Receipt is dated at actual cash payment, recognition at
December 31, and evidence at the later observed date. Version 4 retains its prior nonqualified
contract; version 3 still fails closed. No historical source, journal, ledger or result was edited.

In the precommitted four-share example, one sale at 60 days does not qualify, one at 61 days and
two held shares do. The $20 receipt contains $7.50 qualified and $12.50 ordinary income, tax
$4.125, and ending cash $21.875 with $6 remaining basis. The acquisition-window test has one of
two shares qualify, $2.175 tax and $13.825 cash; the latest permissible purchase held through the
last window day has $0.975 tax and $4.025 cash. Synthetic examples only; no strategy results.

Scope is deliberately narrower than general tax accounting. Earliest cash blocks intervening
trading until settlement, and qualification waits for the entire window. Losses, wash adjustments,
seeded replacement/ambiguous lots, hedges, reduced-risk positions, unknown or non-ordinary
character, incomplete histories, refunds, earlier amendments, preferred shares and multiple events
are unsupported. Attestations do not verify completeness or source authenticity, and the caller
must retain the independent journal head and pending request. No data adapter, tax-law acceptance
or independent review is claimed. Existing comparisons and Task 2 remain blocked.

Hand calculations were committed before their tests in 43537be6 and ec3ef0d4. The first new test
failed because v5 was unsupported, then passed after implementation. A second red run failed on
the old future-looking risk assertion schema; the assertion was moved into later evidence. A third
red run failed on the missing ordinary-character and complete-history schema. The two additional
boundary examples and several negative assertions were added after implementation and were not
individually observed failing. The primary test was later strengthened to check lot identity,
partial sales and the remaining basis. This is self-review, not independent review.

`GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh` with
`test_qualified_ric.py`, `test_journaled_ric_settlement.py`, `test_comparison_journal.py`,
`test_comparison_boundary.py` and `test_independent_journal_head.py` passed 121 checks under the
shared lock, 4G cap and no swap. Research roster and backlog were consulted; `research-snapshot`
was unavailable in the installed skill roots and no verdict was changed. No full tier, independent
review, broker, production, DB write, live collection, backtest, merge, push or delegates were used.

A further targeted red test exposed acceptance of classification availability before declaration; the guard now rejects it. Repository-wide Ruff check and format check passed.

## 2026-12-03 qualified RIC review corrections

Version 5 retains the actual receipt observation and issuer classification dates independently.
The income and assessment revision date is the latest of receipt observation, classification
availability and the end of the holding window; funding sales and payment must follow that date.
Manifest facts must be known between declaration and ex-date inclusive. A later compound close
cannot assess December 31 before the accepted receipt as-of cutoff. Its payment-date check remains
in place. For compatibility these new manifest and compound-close checks apply to version 5;
version 4 retains its earlier behavior, including its earlier compound-close cutoff limitation.
The historical tax-lot ledger and stored evidence were not modified.

Version 5 checks original lot totals against entitlement shares with 1e-12 absolute and relative
share tolerances, rejects material mismatch, tolerates only bounded per-lot disposal roundoff,
and allocates qualified and ordinary amounts from the same gross. Old version 5 journal bytes
are not migrated; some previously recorded version 5 snapshots may fail replay where corrected
float arithmetic changes results. Version 4's pinned legacy journal replay is covered by the
existing tests. These synthetic checks do not verify source completeness or tax-law treatment.

- Initial targeted red run (`GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src
  scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_qualified_ric.py -k
  'receipt_observation_precedes or manifest_rejects_known or close_cannot_assess or
  fractional_lot_sales or material_entitlement'`): four failed for the reported defects, two
  passed (the ex-date upper bound and one fractional sale sequence already worked).
- Separate red run with `-k fractional_roundoff`: one failed because ordinary income was
  -2.220446049250313e-16. The fractional fixture introduces a one-ULP mismatch at the internal
  entitlement boundary; the material-mismatch regression similarly uses an internal synthetic
  mismatch. Both are checked alongside a real journal fractional-sale sequence.
- After implementation, the first qualified-file run had two failures in tests that assumed the
  old receipt/qualification coupling. They were changed to test observation before actual cash
  and payment before the end of the holding window. The full targeted rerun is recorded below.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh` on
  `test_qualified_ric.py`, `test_journaled_ric_settlement.py`, `test_comparison_journal.py`,
  `test_comparison_boundary.py`, and `test_independent_journal_head.py`: 130 passed, shared lock,
  MemoryMax=4G and no swap.
- Repository-wide `/home/flynn/ggTrader/.venv/bin/ruff check .` and `ruff format --check .`
  passed; `git diff --check` passed.
- The research roster and backlog were consulted. Contrary to an earlier implementation report,
  `.claude/skills/research-snapshot/SKILL.md` does exist. A full regeneration was not performed:
  its broad survey and required parallel delegates conflict with this bounded no-delegation task;
  105 research commits since 2026-12-02 make a complete incremental survey unverified. No strategy
  verdict or research comparison was changed. The lead should arrange the required refresh.
- Self-reviewed only; independent vendor reviews, complete sources and accounting acceptance
  remain open. No full tier, backtest, database, broker, production, merge, push or delegates.

## 2026-12-03 January journal continuation

Precommitted the synthetic issuer facts, dates and calculations in `bd8f5495`. Manifest v6
runs the new case through the owned journal using the existing RIC settlement, assessment and
terminal liquidation paths. The January 2 cash receipt and evidence precede the same-day sale
in the simulated sequence. The $10 dividend produces a $2.40 assessment revision for 2024.
The $150 sale of the $100-basis share produces a $50 short-term gain and $12 tax for 2025.
December 31, 2025 terminal cash is $145.60 with no remaining basis. The original case still
lacks issuer facts. Its rejection was preserved and its hypothetical $0/$14.40 year split
was not executed. See the tracked audit amendment for the assumptions and results.

The journal only accepts scheduled cash actually observed and applied to the revision that
day in this manifest. Compound funding sales, other issuer classes, unresolved character and
unsettled or non-flat terminal cases fail closed. Version 6 reuses the caller-held head and
prior-year amendment safeguards. Existing manifests retain their behavior. The chosen fixture
assumes immediate observation, contemporaneous nonqualified classification and explicit
synthetic command order, with no verified intraday or source data. Task 2 stays open. This
work was self-reviewed and does not establish accounting acceptance.

- Red run of `scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_january_ric_path.py`
  produced two failures because v6 was unsupported. The first implementation run then hit the
  old next-year-only payment guard on the initial assessment. The two cases passed after
  adding the zero initial assessment and flat-book terminal path. Further checks of ordering
  and terminal sealing were added after first green. The first broader run exposed a test
  assertion that treated a serialized date as a timestamp. Corrected the assertion.
- Final targeted command, using `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src`,
  ran `scripts/run_tests.sh` with `test_january_ric_path.py`, `test_qualified_ric.py`,
  `test_journaled_ric_settlement.py`, `test_comparison_journal.py`,
  `test_comparison_boundary.py`, `test_independent_journal_head.py` and
  `test_b5_c8_accounting.py --tb=short`. All 140 passed under the shared lock, 4G cap and no swap.
- Repository-wide Ruff check and format check (888 files) and `git diff --check` passed.
  `PYTHONPATH=src /home/flynn/ggTrader/.venv/bin/python scripts/study.py check
  research/audits/b5-c8-accounting` no longer reports the test path construction. Five
  historical report filenames still fail the study naming rule. Their names and inbound
  references were preserved. The new hand case was moved to the allowed audit amendment name.
- The research roster and backlog were consulted. Their strategy verdicts did not change.
  The broad snapshot refresh was not run under this no-delegation brief. No full test tier,
  backtest, database write, broker, production, merge, push or delegate activity occurred.

## 2026-12-03 mixed-term terminal liquidation on the January journal

The prospective hand calculations were committed in `b2c3c280` before tests. Version 7
extends the existing owned RIC journal. It accepts a receipt-year terminal command with
dated caller-asserted raw prices from one named synthetic source, with exact held-symbol
coverage. It reuses the existing atomic liquidation operation and exposes remaining basis
in version 7 snapshots. Versions 1–6 keep their preceding replay behavior.

On the pinned November 1, 2024 through December 31, 2025 synthetic range, the journal settled
the $10 January RIC receipt, paid $2.40 for the prior year, sold X the same day and liquidated
the two still-open Y lots at year-end. It assessed $31.50 for 2025 and ended with $326.10 cash
and zero basis. A separate insolvent close preserved journal bytes, the retained head,
zero cash and $357.60 basis. Its solvent retry paid $55.50 for 2025 and closed at $402.10 cash
and zero basis. The audit retains the raw accepted journal histories. Invalid, extra, adjusted
or missing marks, unsupported losses, wrong dates and a stale head were rejected without
publication. Earlier replay behavior was exercised in the existing targeted tests.

The first targeted test run failed twice at manifest validation because version 7 did not
exist. The two cases passed after implementation. The targeted wrapper run across
`test_mixed_term_journal.py`, `test_january_ric_path.py`, `test_qualified_ric.py`,
`test_journaled_ric_settlement.py`, `test_comparison_journal.py`,
`test_comparison_boundary.py`, `test_independent_journal_head.py` and
`test_b5_c8_accounting.py` passed 142 checks under the shared 4G cap and no swap.

This is self-reviewed synthetic evidence. Journal wash and funded-sale cases, verified
point-in-time inputs, independent reviews and accounting acceptance remain open. No
strategy verdict changed. No database, backtest, broker or production action occurred.

Repository-wide Ruff lint, format check and `git diff --check` passed. Both committed raw
histories were also replayed from fresh temporary files using their recorded head hashes.
The research roster and candidate backlog were consulted. The roster and prompt regeneration
were deferred because this is an open synthetic slice and the broad refresh calls for delegates.
