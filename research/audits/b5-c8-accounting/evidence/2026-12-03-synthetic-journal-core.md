# Synthetic journal core — partial Task 2 slice

2026-12-03 independent-head implementation: the synthetic journal now requires a caller-retained head for creation, reads and transactions and returns the next head, including with a durable blocked outcome. Explicit uncertain retries accept only the matching immediate successor and re-sync the directory; bound receipt conflicts require the original caller ID. The caller must durably and independently retain and serialize the head and pending request. Versions 1, 2 and 4 keep their existing supported replay; version 3 remains rejected. Source authenticity, completeness, independent review and accounting acceptance remain open; this synthetic implementation is self-reviewed and is not authorized for comparisons.

Earlier dated entries describe the state at that time.

2026-12-03 Task 2 conflict-stop prerequisite: generated receipt-conflict stops now bind a versioned original caller ID, canonical command hash and predecessor, validated during replay. Unbound historical stops remain readable, but cannot establish a conflict retry; their bytes are not migrated. At that point the journal had no caller-held independent head; accounting acceptance and independent review remained open. This synthetic work is self-reviewed.

2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.


2026-12-03 Task 2 settlement recheck: the synthetic journal uses manifest version 4, compares receipt amounts within an absolute $0.000000001 tolerance, and durably blocks canonical receipt conflicts with collision-safe transaction IDs. All version 3 journals fail closed pending independent evidence; their bytes are preserved. Versions 1 and 2 retain their existing limited behavior. This is self-reviewed synthetic work; source completeness, an independent external head, independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement review fixes: the synthetic journal rejects duplicate symbol/ex-date entitlements and any unpaid initial close; receipt evidence now requires a source-qualified identity and revision, matching observed amount and an as-of date covering payment and preceding evidence and fills. Conflicting receipt retries persist a replayable stop without repeating cash. Existing receipt commands without the new evidence cannot be replayed by this revised prototype; historical pinned evidence was not modified. Source completeness, independent external head, review and accounting acceptance remain open. Self-reviewed.


**2026-12-03 update:** Version 3 adds one synthetic nonqualified RIC settlement; prior version 1 and 2 journals retain their earlier behavior. It does not verify complete sources or an external journal head and is not accepted for comparisons. See the [audit](../2026-12-03-b5-c8-accounting.md).

The synthetic journal accepts previously valid midnight-form opening dates when checking manifest overlap, without changing the stored opening or its hash. Command dates retain their stricter format. This compatibility fix is self-reviewed; source and accounting acceptance remain open.

The synthetic journal refuses a symbolic-link lock path so another journal cannot replace the inode being locked. This is a self-reviewed local safeguard; independent head verification, RIC integration and accounting acceptance remain open.

Status: **Task 2 open; accounting path not accepted**. This self-reviewed experiment is not an independent review and is not suitable for a RIC comparison. Hand cases were committed first at `0e2c8c6c` on base `26193589`; the historical ledger and results were not modified.

The study-local `comparison_journal` offers `create(path, opening, manifest)`, `read(path)` and `transact(path, transaction_id, command)`. `create` explicitly creates a new journal and refuses an existing one; `read` and `transact` require an existing journal. The only accepted manifest is the version 1 empty synthetic list, which is an assertion, not proof of completeness. The only supported commands are `interest`, `buy` and `sell` with named arguments and ISO date strings. It reconstructs the existing guarded comparison book for every operation and rejects all other commands. Its snapshots contain cash, sale events with ledger sequence IDs, and event count and head; there is no replay interface accepting Python realization objects. Its versioned opening pins inputs and manifest, and checks the initial event head. Each transaction records the ID, command, input hash, predecessor, resulting event head and a hash of the transaction.

All operations take the same persistent sidecar file lock, then reload and replay. Writes use a temporary file in the same directory, file flush and fsync, atomic replacement and directory fsync before returning. A retry of an already committed ID with identical input re-syncs the directory and returns the current replayed state; a different input is rejected. A failure before replacement leaves the previous journal; a failure after replacement is uncertain until retry. The integrity chain detects tested corruption, but cannot detect a valid tail being removed or a coordinated rewrite without an independently retained head pin. Explicit re-creation after a lost journal is a separate caller action, not recovery. The lock only coordinates callers using this module and the same canonical path; it is not a security boundary.

Precommitted example: $100 opening cash plus $20 interest, minus $40 purchase and plus $60 sale leaves $140; the original $50-basis lot yields a $10 gain. Reopen reproduces the result and event head. The initial test run failed because the new module did not exist (four failures at test execution, not established behavioral regressions); after implementation the tests passed. A separate opening-head test failed before that pin was added; the pre-replace failure test passed on first execution and the tamper test was added after integrity validation existed. These tests therefore do not all have independent failing-first evidence.

Final targeted wrapper run: `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py` — 19 passed, using the shared lock and 4G no-swap cap. The two-process test uses separate spawned processes. Neither a full suite nor independent review was run.

Remaining before RIC integration: accept and validate a complete source-pinned synthetic event manifest; require registration by ex-date and persist a blocked state for invalid expected events even with ordinary receivables; pin and enforce the evidence-backed earliest possible cash date until settlement; journal all supported actions including annual close, funding, receivables and terminal flow; implement stable sequence-ID loss status for replay; cover independent-process interleavings, crashes and retries for those actions; and integrate actual receipt, prior-year revision and real funded fills in one transaction. The current empty-manifest journal has none of these guards and must not be used to infer event completeness or enable comparisons. Real source verification, comprehensive accounting acceptance and independent reviews remain open. No broker, live data, production state, database write, backtest, merge or push occurred.

## Review fixes — 2026-12-03

Journal paths ending in `.lock` are rejected before creating or acquiring a sidecar, including resolved aliases. The JSON reader rejects duplicate keys at all levels, and journal and manifest versions must be integer 1. Command dates must be valid canonical `YYYY-MM-DD` strings on both application and replay. Two concurrent processes committed after a collision attempt without replacing the lock inode. The precommitted example now sells the remaining share and observes one share with $40 basis and $200 cash; this extra sale is a test observation, not a separately precommitted result.

Targeted tests: 35 passed across journal, comparison boundary and precommitted full paths, under the shared lock, 4G cap and no swap. The duplicate-key, version, noncanonical-date and unused `.lock`-name tests were observed failing before the fix; other assertions were not all independently red. This remains self-review, not independent review. The chain has no independently retained head or general tamper-proofing; source verification and RIC support are unimplemented. Empty synthetic manifests only; accounting acceptance remains blocked.


## Synthetic manifest guard — 2026-12-03

The version 2 manifest pins synthetic event ID, revision, symbol, ex-date, earliest possible cash date and a separately asserted source for that earliest date. Version 1 empty manifests remain supported. A registered event permits actions before its earliest cash date, while an unregistered event prevents actions on or after ex-date. At or after the earliest possible cash date all economic actions stop because settlement is not implemented. A bad registration, or an earlier or conflicting receipt assertion, is committed as a permanent block before the caller receives an error; replay preserves the block even with an ordinary pending receivable. Retrying the same failed transaction reproduces its error. A valid receipt is rejected as unsupported and books no cash.

This is a guard on caller assertions, not a validated entitlement: registration does not establish shares, issuer, amount, tax character, real source authenticity, or completeness. Omitting an event from the manifest remains undetectable. There is no externally retained chain-head pin, so truncation and coordinated rewriting cannot be detected. A write failure before replacement cannot promise a persisted stop; after an uncertain replacement, retry the same transaction ID. Existing lock and synced replacement remain in use. Integration, settlement, acceptance and independent reviews remain open.

Cases were committed in `180c6421` before test execution. Initial targeted run: three failures from unsupported version 2 and one pass because the old code rejected all nonempty manifests; this does not independently test duplicate detection. After implementation, the journal, comparison boundary and precommitted full-path tests passed 41 checks with the shared lock and 4G no-swap cap. The conflict and retry assertions were added after implementation and were not separately observed failing. This is self-review, not independent review. No broker, production, database write, live collection, backtest, merge, push or delegate.

## Manifest review fixes — 2026-12-03

Known events dated on or before the opening window are rejected on creation and replay, conservatively including events before the history start. Opening replay cannot register them or enforce their cash cutoff. Ordinary entitlement and payment commands reject all pinned identities. Registration validates revision, date and command fields before the duplicate check; a conflicting fresh transaction commits the blocked state even after a valid registration, while an exact transaction-ID retry preserves existing hashes. The version 2 manifest has no evidence-availability timestamp at ex-date: its source is only an assertion for the earliest cash date. No real source completeness is established. There is no independent external head, so truncation or coordinated rewriting can go undetected. Receipt settlement and accounting acceptance remain open.

Nine focused cases failed before this fix; the payment case already failed for a missing receivable but not because its identity was reserved. The valid-first two-process test coordinates the writers to establish ordering and verifies the persisted block on reopen. The journal, comparison boundary and precommitted full-path files passed 50 tests with the shared lock and 4G no-swap cap. This is self-review, not independent review. Historical pinned evidence was not changed.

## Settlement recheck and format compatibility, 2026-12-03

Manifest version 4 identifies the current single-event synthetic RIC rules. Its receipt
compares the observed dollar amount to the computed entitlement using an absolute $0.000000001
tolerance, with no relative tolerance. The ledger books the computed amount, not a rounded
receipt; the tolerance permits small differences including differences from binary arithmetic.
Receipt retries use canonical JSON identity, so `10` and `10.0` are different inputs even though
Python considers them equal. A conflicting receipt is recorded with a collision-checked ID.
If replacement succeeds but directory sync fails, retrying that conflict repeats the sync
before reporting the persisted stop.

Manifest version 1 still supports only the empty-event synthetic journal; version 2 retains its
known-event guard and does not support settlement. All version 3 journals, including empty or
pre-receipt transaction histories and journals written under either previous rule set, fail
closed on create, read and transact with a compatibility error. Even a version 3 file produced
under the later rules does not uniquely identify those rules. The error requires independent
evidence for any future compatibility work; no automatic migration or inference of missing
receipt, entitlement or close evidence from dates is provided. Existing files remain byte-for-byte
unchanged. Fixtures reproduce settled version 3 journals using commits 51c0f486 and 735333c4.

The targeted regression first produced five expected failures; after the change, the journal,
RIC settlement and comparison-boundary tests passed 86 checks through the capped, locked test
wrapper. Source identities and completeness remain caller assertions, and no independent head,
independent review or accounting acceptance is claimed. No broker, production, database, live
collection or backtest activity was performed.
