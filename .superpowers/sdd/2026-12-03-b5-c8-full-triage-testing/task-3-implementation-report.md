# Task 3 implementation report: ETF and cash capture contract

Date: 2026-12-03

Base: `7016403db0b4898160c7985a09321d762ae0299a`

## Result

Added `ggTrader.lab.etf_capture`, a file-backed, append-only capture primitive for the
fixed research manifest `SPY`, `SSO`, `BIL`. BIL remains explicitly provisional because
the approved design does not select a cash instrument. Captured source bytes are immutable
SHA-256-addressed blobs. A one-time manifest and append-only JSONL observation ledger record
source identifiers, record kind, actual observed time, source publication time when supplied,
raw digest and a prior-record hash. Ledger verification checks both the chain and blob bytes.
No capture was made from an external source and no existing collector was changed.

The module also exposes strict required-record coverage checks, an as-of check that falls back
to observation time when publication time is missing, split share/price/basis conversion,
separate raw-plus-distribution and adjusted-close return functions, and whole-share sizing from
a known decision-time reference price. The caller must attest complete source coverage before
an empty action set can mean “no event”; absent required records raise `CaptureError`.

The read-only research route is to read the captured files directly, verify the fixed manifest,
blob hashes, ledger chain, date coverage and source timestamps, then pass only validated records
to a research calculation. This path does not connect to or write the live database, production
paper-price chain, broker or collector. Historical downloads captured today retain today's
`observed_at_utc`; they cannot claim availability on their event date without source evidence.

## Synthetic fixture outcomes

`tests/lab/test_etf_capture.py` exercises:

- a missing distribution fails when that record is required, while a fully covered interval
  with no expected action record can represent a verified zero;
- a 2:1 split keeps a 10-share, $800 position and aggregate basis at $800 while doubling shares;
- raw prices plus a $1 distribution and a total-return adjusted series each yield 0% in the
  synthetic case, while adding the distribution again to adjusted close yields a false +1.01%;
- records published after the decision cutoff are rejected, including when only observation
  time is available;
- quantity remains 20 shares at a $100 known reference price for both later $90 and $110 fill
  scenarios; and
- raw bytes, manifest identity and the append-only hash chain can be verified from disk; and
- a changed manifest is rejected by the read-only verifier.

These are contract fixtures, not evidence that any provider's source records are complete.

## Source feasibility and registration

| Instrument | Capture contract can hold the needed record types | Demonstrably complete, point-in-time source path | Registration |
|---|---|---|---|
| SPY | Yes | No: complete split/action coverage and historical first-publication timestamps remain unproven | Blocked |
| SSO | Yes | No: complete raw market-price plus point-in-time event vintages remain unproven | Blocked |
| BIL (provisional) | Yes | No: cash instrument is not selected; split/action completeness and publication vintages remain unproven | Blocked |

The dated, linked [ETF data feasibility record](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md)
contains the free-source inventory and citations. Issuer pages demonstrate useful public source
subsets, but no row-by-row complete issuer workbook or source publication archive was verified.
No source completeness or point-in-time availability is upgraded by this implementation.
Registration remains blocked for all three.

## Checks, limits and disposition

Targeted command: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
tests/lab/test_etf_capture.py -q` — **8 passed** under the wrapper's shared lock and 4G cap.
Ruff check and format check passed for the new module and test. `git diff --check` passed.
Code SHA-256: `cc9732c9a53d9e3fd61d08dfdf29a4e8c8ec1dce76c3be844edcb763dd9666df`.
Fixture SHA-256: `9381fe18360e5c74964eca935a537bdc91361923502fceda9555618d881ef0db`.
No full suite, real `.env`, live data collection, database access/write, production state, order,
backtest, deployment, registration or independent review was performed. Concurrent appends from
multiple capture writers have not been validated; use one writer unless a later design adds
serialized writes. The capture contract does not establish an issuer's source coverage claim or
automatically certify action-free intervals.

Self-review only. Task 3's source inventory, capture-contract, fixture and status-recording
deliverables are complete for this slice; demonstrable data completeness, cash-instrument choice
and registration remain blocked.

## Reviewer-finding fixes (2026-12-03)

The implementation was tightened against the Task 3 review findings. The original result above
describes the first implementation; this section is the current contract.

- **Availability:** `published_at_utc` counts only when `PublishedRevision.raw_sha256` matches the
  exact captured blob digest. Otherwise availability uses `observed_at_utc`. A later correction
  cannot inherit an older publication timestamp for a previous revision; a fixture proves that
  such a record is rejected before the later observation time.
- **Coverage:** `require_action_coverage()` reads the verified local ledger and its immutable raw
  blobs. The caller supplies the requested date range and an external ledger pin. The reader needs
  complete dated evidence separately for SPY, SSO and provisional BIL and for each `split` and
  `distribution` stream. Evidence records source and source identifier. A complete interval with an
  empty event list is the explicit no-action result. Fixtures reject missing SPY split, SSO split,
  and BIL distribution coverage, reject a short date interval, and accept a fully covered no-action
  interval through this same read path.
- **Ledger integrity and recovery:** Public verification requires an externally retained record
  count and final record hash. Removing a valid tail fails that pin even though the remaining
  prefix is internally hash-chain valid. Appending to an empty ledger works. A torn final append is
  copied to a digest-named recovery file and synced before the incomplete bytes are removed from the
  active ledger; the next full record then appends to the last verified head. Fixtures exercise two
  successive records, tail removal, interrupted append recovery, changed manifest and raw-blob
  corruption. Keep the pin outside the capture directory; one writer remains the supported mode.
- **Price basis:** `order_quantity()` rejects non-raw execution prices. `total_return_from_adjusted()`
  rejects a separate distribution because adjusted close already includes it. Split conversion is
  exercised across a 2:1 boundary: the prior $80 close converts to $40, and a $40 post-split close
  is a 0% return without a second split adjustment.
- **Decision sizing:** The test records a $100 raw reference at 2026-12-10 20:00 UTC and a decision
  at 21:00 UTC. It fixes the submitted quantity at 20 shares for a $2,000 target. Later fills at $90
  and $110 produce $1,800 and $2,200 cash costs respectively without changing quantity.

### Updated checks and hashes

- Targeted: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
  tests/lab/test_etf_capture.py -q` — **13 passed** under the shared lock and 4G memory cap.
- Ruff check passed for the module and fixture. Ruff format check passed. `git diff --check`
  passed.
- Current module SHA-256: `ee9ba4209f7b674a673bf7a658f7ece62d650466dd3d21567b8effc00ab5c6fe`.
- Current fixture SHA-256:
  `dd2f39d7c1bc0f0053ed05c99f120717224a78a7dad921d626263144fad15991`.
- No external capture, broker call, DB access/write, production state change, order, backtest,
  deployment, registration or full test tier was used. No provider coverage claim has been
  verified. Registration remains blocked for SPY, SSO and provisional BIL; BIL is still not a
  selected cash instrument. This is self-review, not an independent review.

## Recheck fixes (2026-12-03)

The follow-up review required stricter event resolution, cutoff-aware revision choice, an indivisible
decision price reference and crash-safe torn-append recovery. The implementation and fixtures now
cover those requirements:

- `require_action_coverage()` resolves every listed event ID from the externally pinned, verified
  ledger to a raw action record with the same instrument and action kind. It reads that record's
  effective date, rejects missing or conflicting action records, checks that the date belongs to the
  source's claimed coverage interval and returns only events in the requested interval. A fixture
  proves events from the wrong instrument or action stream cannot satisfy coverage, missing event
  IDs fail, and wider evidence is filtered by effective date.
- `select_revision()` reads only records in the verified, externally pinned ledger and selects the
  latest matching instrument/source/source-ID/record-kind revision available by the decision cutoff.
  Equal-cutoff records with different raw digests fail as unresolved conflicts. Publication time is
  usable only when the publication digest is a valid nonempty SHA-256 and exactly matches the
  captured raw digest; otherwise observed time controls availability. Tests prove an empty digest
  does not advance availability, a valid exact revision does, late revisions are excluded, and an
  unresolved same-cutoff conflict fails.
- `order_quantity()` now accepts one `ExecutionReference` carrying its price, basis and availability
  timestamp, plus the decision cutoff. It rejects a late or adjusted reference. A $2,000 target at
  the available raw $100 reference produces 20 shares; later $90/$110 fills change cash cost to
  $1,800/$2,200 without changing the share count.
- Interrupted recovery writes the fragment to a temporary file, flushes and fsyncs it, atomically
  publishes the digest-named recovery file, fsyncs the recovery directory, and only then truncates
  and fsyncs the ledger. The containing directory is synced after truncation. An injected interruption
  after publication proves the torn ledger remains intact with the recovery copy present; retry syncs
  and reuses that copy before truncating, without losing the fragment.

### Recheck commands and results

- A pre-implementation targeted run reached collection and failed because the new
  `ExecutionReference` API was absent. After the feature tests were in place, the focused malformed-
  digest regression failed as expected (`require_as_of()` incorrectly accepted the matching but
  non-SHA placeholder); the digest validation fix made it pass.
- `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
  tests/lab/test_etf_capture.py -q` — **23 passed**, using the shared runner lock and 4G cap.
- Ruff check passed on the module and fixture. Ruff format check passed. `git diff --check` passed.
- Module SHA-256: `6c35b01ceaede0f7cccd9a7814dbb3650ee7b0f13b3122b0b64f7686306f33ae`.
- Fixture SHA-256: `f6426a859a37094a428946e50e48956fcb6def679588a4a882b55c27b69761d0`.
- No full test tier, real `.env`, external data, database access/write, broker call, production state
  change, order, backtest, deployment or registration occurred. Source completeness and historical
  point-in-time availability remain unproven for SPY, SSO and provisional BIL. This remains
  self-review, not an independent review.

## Overlapping coverage claim fixes (2026-12-03)

`require_action_coverage()` now checks every complete claim that overlaps the requested dates.
Claims are compared only on their shared dates. Each event ID resolves against action records from
the claim's own source and carries its effective date into the comparison. Repeated claims from one
source must agree on source-local IDs and dates; claims from different sources are compared by the
dated event occurrences, so a provider-local ID reused for a different date is a conflict.

New fixtures prove that a Jan 10–20 empty distribution claim conflicts with a January claim that
contains a Jan 15 distribution, and that two providers reusing the same event ID for Jan 15 and Jan
20 are rejected. A parent-directory fsync fault during first recovery also proves that the ledger
remains untruncated, the recovery fragment is published, and a retry completes safely. This
complements the existing recovery-directory fsync fault fixture.

### Recheck commands and results

- Before the code change, the targeted fixture run had **2 expected failures**: both new coverage
  disagreement cases were accepted. The parent-directory fsync retry fixture passed against the
  existing recovery ordering.
- `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
  tests/lab/test_etf_capture.py -q` — **28 passed**, under the shared runner lock and 4G memory cap.
- Ruff check and format check passed for the module and fixture. `git diff --check` passed.
- Module SHA-256: `405f7e9c49a84789e076a1764baae7a9db6740108995e46935269a30d03f9efa`.
- Fixture SHA-256: `a0dad0d7c01b0c02c14ccffde91e7ed252c99c2db834aec399cb108a1c02abe6`.
- No real `.env`, live data, database, broker, order, backtest, deployment or registration was used.

## Issuer source verification addendum (2026-12-03)

A separate read-only audit subsequently downloaded and verified current State Street and ProShares
issuer files in `/tmp/b5c8-task3/`; this updates the earlier “no external data” status for the
implementation work only. Exact SHA-256 hashes, worksheet/CSV row counts, fund-specific dated
coverage and direct issuer links are in the [ETF feasibility record](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03).
The files establish accessible event/tax/NAV records for discovery, including SPY/BIL distribution
snapshots and four SSO splits. They do not attest complete coverage or historical first-publication
times; SPY and BIL split coverage remains unresolved and BIL remains provisional. Registration
remains blocked. No capture-contract input, database, broker, production state, or backtest was
touched.

## Action coverage cutoff follow-up (2026-12-03)

`require_action_coverage` now requires a timezone-aware decision timestamp. It checks the full ledger against the external pin, then uses claims and candidate events available at or before that timestamp. Eligible conflicts still fail and resolved events retain their source-qualified pinned identities.

With the new argument wired but before applying the filter, five behavioral checks failed. Late empty coverage and late referenced events were accepted, future claim and event conflicts affected an earlier cutoff, and a timezone-free timestamp was accepted. Exact-boundary availability and future blob integrity already passed with the argument wired. After the fix all 43 targeted synthetic tests passed through the shared 4 GiB test runner. Ruff passed. Source completeness, historical availability and registration remain open. This implementation is self-reviewed.
