# Task 5 accounting decision v1: BLOCKED

Decision date: 2026-12-04. **Real accounting acceptance is blocked.** The
selected synthetic journal and its supporting fixtures are not sufficient to
register, score or compare a strategy. This is a versioned blocked decision,
not an acceptance of the accounting path for real data.

## Reviewed scope

The reviewed synthetic code and tests are pinned to Git revision
`52a5ded8c758777bda7726b534ed9d4e4c380d89`. The selected manifest is version
24, operated through the shared durable caller and research accounting
journal. The lead reran the seven targeted study paths through the locked,
4 GB no-swap `scripts/run_tests.sh` wrapper: **145 passed**. The scoped
independent whole-path re-review passed the requested synthetic coverage after
tax-year and event-order assertions were added. This is a scoped review; it is
not a second independent vendor review for merge or a finding about real input
accuracy. The [coverage matrix](2026-12-04-v24-coverage-matrix.md) and
[verification record](2026-12-03-shared-owner-verification.md) identify the
precommitted fixtures, outputs, targeted checks and prior revisions. The 12
import/surface checks, study layout and 28 pin checks recorded there were run
at the earlier test-only revision specified in that record.

There is **no verified real input bundle or real-input hash for this decision**.
The source audit identifies inspected snapshots, including State Street's
historical distributions workbook with SHA-256
`8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837`. That hash
identifies a current inspected file, not complete historical publication or
correction coverage. See the [historical source audit](../../b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern).

## Gates to resolve before a new decision

| Gate | Evidence needed |
| --- | --- |
| Raw prices and availability | Pin actual as-traded execution and valuation fields for the instruments and dates, their provider semantics, decision-time availability and revisions. The saved diagnostic files do not establish complete raw open and close pairs or historical publication times. |
| Actions and tax character | Reconcile complete distributions, payable and actual receipt dates, splits and corrections to source-qualified, dated records; establish when issuer tax character became available. The issuer snapshots do not establish complete historical vintages. |
| Opening account facts | Provide and verify opening lots, basis, dates, prior tax and wash history, unrepresented cash movements and any receivables. Current attestations are caller assertions and cross-year opening replay remains unsupported. |
| Provider-to-owner bridge | After provider semantics and coverage pass Tasks 1–2, build and independently review Task 4's source-specific adapter. It must bind exact revisions to the owner and reject missing, late, conflicting, adjusted-as-raw or duplicate records without committing state. |
| Accounting reconciliation | At the exact candidate code and input hashes, independently reconcile precommitted end-to-end cases and failures, including daily after-tax value and separately settled terminal wealth. Identify any discrepancy and repeat the decision for the corrected revision. |
| Exclusions | Resolve or explicitly rule out unsupported general losses, carries and refunds; qualified post-entitlement splits; wash-adjusted entitlement qualification; and any distribution or corporate-action cases outside the supported model. Establish execution-cost inputs rather than treating an omitted optional cost as verified zero. |

The issuer, receipt, tax-character and investor holding-history labels in the
synthetic interface are assertions, not authenticated evidence. The RIC and
other tax outcomes in the fixtures follow their stated synthetic assumptions.
This decision does not validate the named source as complete or suitable for
any diagnostic or forward comparison.

Task 5's real-input reconciliation remains **Running** and unmet. This initial
blocked decision completes only the act of recording the current disposition;
it does not complete Task 5's acceptance criteria. Tasks 4 and 6–8 and any
registration remain subject to their own gates and owner authorization. No
real data was ingested, no backtest or comparison was run, and no broker,
production or database state was touched in making this decision.
