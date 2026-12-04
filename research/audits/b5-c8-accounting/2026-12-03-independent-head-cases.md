# Synthetic independent journal head: cases fixed before tests

Earlier prerequisite: the journal rejects direct caller use of an internally generated bound conflict-stop ID; retries remain tied to the originating caller ID. At that point the independent head and accounting acceptance remained open.

The caller separately and durably holds a trusted head, derived from trusted opening inputs before creation and advanced only on a confirmed result. It serializes pin updates as well as journal operations. Hashes detect a mismatch to that pin; they do not establish that any source facts are authentic or complete. This remains a synthetic prototype, not accounting acceptance.

Cases to test before implementation:

1. Opening $100, no events. Create from the independently retained initial pin; a read with it returns $100 and that pin. After a $20 interest command commits, the result has $120 and a new pin. Reading or transacting with the old pin fails and changes no bytes, except for the exact uncertain-commit retry in case 4.
2. Save the initial bytes, commit $20, then replace the journal with the valid initial bytes. The retained new pin rejects read and transaction. A separately constructed valid journal with different opening or an independently rehashed command also fails against the retained pin. No pin is silently adopted from disk.
3. Failure before replacement leaves the old journal and old pin: retry the exact ID and command with that pin commits once. Failure after replacement but before directory sync is uncertain: retry the same ID, identical canonical command and predecessor pin, only when that exact transaction is the current immediate successor. Re-sync before returning $120 and the new pin. A second sync failure remains uncertain. If a different or later entry is at the head, fail without mutation.
4. An ID previously committed cannot be reused with the current pin, even for identical input; altered input fails. An old predecessor pin cannot turn a different operation or an old ID into a success. Two processes using the same pin and different IDs race: exactly one commits and the other fails; final cash is $120, not $140.
5. A guarded invalid registration or receipt is committed as a blocked journal, with a result carrying its new pin even though the operation reports an error. Retrying after uncertain replacement with the exact original request and predecessor pin returns the same blocked outcome after sync; retry or read using an incorrect pin fails. Receipt ID conflicts retain the durable stop, including generated-ID collisions, without confusing an old unrelated stop with the retry.
6. A corrupt journal, malformed or absent pin, mismatched valid opening, or independently changed state fails closed. Missing files never imply a fresh journal. Existing version 1 and 2 behavior and version 4 settlement remain supported only when the caller supplies the appropriate external pin; version 3 remains rejected and historical pinned files stay unchanged.

Creation has the same uncertain-write problem: the caller saves the initial pin before calling create, and after an error reads using that pin. A missing file requires an explicit create retry. A mismatch is not repaired automatically. These cases cover simulated filesystem faults, not hardware power-loss guarantees. A pin stored beside or rewritten with the journal, a stale pin, or multiple writers that do not coordinate their external pin is not independent rollback protection.

## Attempt and blocker

The case outline was committed in `bb548b58` before tests. A discarded prototype made a pin mandatory, returned a new head, and added an explicit uncertain-retry option. Four initial tests failed at execution because the pin API did not exist; those four passed with the prototype. Two additional tests initially failed because the explicit retry option did not exist; all five temporary tests passed after adding it. These limited results do not establish the complete contract: the tests did not cover the conflict collision, all fault cases or compatibility. Neither the temporary implementation nor those tests was retained.

A specific unsafe inference remained in the prototype. A conflicting receipt can generate a stop ID derived from the original ID and altered command, but the stored stop entry does not contain the original ID. A different caller can choose that same generated-looking ID for an independent command. Matching only the ID prefix, command, predecessor and blocked result can then mistake that independent stop for a retry of the first caller's request. The existing collision-safe ID allocator avoids overwriting IDs, but cannot by itself prove retry origin. A possible remedy is a versioned, replay-validated transaction field binding a generated stop to the original request and its canonical command; legacy stop histories need a conservative compatibility policy that does not invent the missing binding. Explicit recovery must also distinguish a caller intentionally retrying an uncertain operation from an ordinary stale-head transaction.

The mandatory-argument prototype also caused 75 failures and 12 passes in the existing journal, settlement and comparison-boundary tests because those journal callers supplied no pin. Migrating those callers is required; reading the current head from the same journal to make the tests pass would not provide independent rollback protection. After reverting the prototype and removing the temporary tests, the same targeted files passed 87 tests using the shared lock and 4G no-swap cap:

```text
GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py
87 passed in 1.87s
```

These are existing regression checks on the unchanged unpinned implementation, not proof of the proposed pin contract. No independent review or full test tier was run. No broker, database writes, live collection, production, backtest, merge, push or delegation occurred. The verdict roster was consulted but not regenerated: this bounded attempt closed no research verdict, and the snapshot workflow's broad survey was not performed.

## Prerequisite: bound conflict-stop cases (fixed before tests)

1. Settle the original receipt, then submit changed canonical receipt input under its ID. The resulting durable blocked entry must bind the original caller ID, changed command hash and immediate predecessor in a versioned field covered by its transaction hash. After an uncertain directory sync, the same request re-syncs and reports the same blocked outcome without appending or changing cash; repeated sync failure remains uncertain. A caller ID already occupying the generated ID forces a distinct ID while retaining the same binding.
2. A different caller submits that same changed receipt under the generated-looking ID and creates a stop before the original caller submits its conflict. The latter fails closed as a conflicting ID, without treating the unrelated stop as its retry, syncing it as its own, or changing stored bytes.
3. A historical unbound stop remains readable and its bytes remain untouched. An attempted conflict retry whose origin cannot be established fails closed even if its generated-looking ID and command match; an ordinary exact-ID retry continues to report its blocked outcome. No inferred origin is added.
4. Replay rejects a rehashed stop whose version, original ID, command hash, predecessor or original receipt relationship is invalid; it also rejects a binding attached to a non-conflict transaction or one that does not cause the durable receipt block. Invalid records cannot be read or transacted and are not rewritten.

This slice does not implement a caller-held head or authorize comparison. Task 2 remains open.

### Prerequisite result — 2026-12-03

The version 1 `conflict_origin` field is included in the transaction hash and binds the original caller ID, canonical changed-command hash and immediate predecessor. Replay checks the original was a previously committed receipt with different canonical input, the generated ID is the first available candidate, and applying the command produces a durable receipt stop. An exact retry of the bound original request re-syncs before reporting the stop. A generated-looking ID belonging to another caller or a legacy unbound stop cannot establish that retry; the conflict is rejected without a write or sync. Older records remain readable, ordinary exact-ID retries retain their existing behavior, and no provenance is fabricated. Older code will reject entries carrying the new field. Rewriting or truncating a journal can still evade an internal hash chain: independently held head verification and explicit uncertain-retry handling are not implemented. Source authenticity, completeness, accounting acceptance and independent review remain open. This is self-review.

The cases were committed in `4adb0c6e` before tests. Initial targeted execution produced eight expected failures: absent binding, collision and legacy retries incorrectly acknowledged, and absent binding in the five replay-tampering variants. The extra ordinary-transaction validation and strengthened collision, retry and legacy assertions were added after implementation and were not independently observed failing. All work used synthetic files only.

Initial failing-first command, under the shared lock and 4G no-swap cap:

```text
GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py -k 'conflict_stop_binds or generated_looking_caller or unbound_historical_conflict or rehashed_false_conflict_origin'
8 failed, 41 deselected in 0.42s
```

Final targeted verification under the shared lock, 4G memory cap and no swap:

```text
GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python PYTHONPATH=src scripts/run_tests.sh research/paper-system/tax-lots/code/tests/test_journaled_ric_settlement.py research/paper-system/tax-lots/code/tests/test_comparison_journal.py research/paper-system/tax-lots/code/tests/test_comparison_boundary.py
96 passed in 2.16s
```

`/home/flynn/ggTrader/.venv/bin/ruff check .`, `ruff format --check .` and `git diff --check` passed. No full suite, independent reviews, backtest, database access, live collection, broker, production, merge, push or delegates. The verdict roster was consulted but not regenerated; this slice closes no study or strategy verdict.

## Independent-head implementation — 2026-12-03

The synthetic API now checks a caller-supplied head under the journal lock, returning the new head on success and on a durable guard stop (`JournalBlocked.result`). A stale head is accepted only for an explicit uncertain retry of the immediate successor with the exact canonical request and original ID; bound conflicts also validate the stored origin. Recovery syncs the directory before reporting a result. Reads sync after matching the retained head, covering uncertain creation. A caller must independently persist and serialize its head and pending request; the test client keeps them in memory only. The journal cannot enforce what a caller chooses after a failed write before replacement, because no record of that attempt exists on disk. Neither a colocated pin nor an uncoordinated or stale pin establishes rollback protection.

Version 1 and 2 behavior and version 4 settlement remain subject to their previous limits. Version 3 remains rejected. Synthetic legacy unbound stops can be read against their separately retained head; they cannot prove the original receipt-conflict request, although a direct-ID uncertain retry can recover the exact immediate entry. No provenance is inferred or historical pinned file rewritten. Simulated directory-sync failures do not prove hardware power-loss behavior. Source authenticity, completeness, independent reviews and accounting acceptance remain open. This is self-review and does not authorize comparisons.
