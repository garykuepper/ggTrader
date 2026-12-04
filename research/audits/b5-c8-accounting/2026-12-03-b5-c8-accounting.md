# B5/C8 accounting audit: comparison path remains blocked

2026-12-03 Task 2. From November 1, 2024 through December 31, 2025, the separate synthetic ordinary January fixture matched the owned journal with $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. The original January case still lacks issuer and recognition evidence. Task 2 remains open. Self-reviewed. [Evidence record](evidence/2026-12-03-synthetic-accounting-acceptance-v3.md).

2026-12-03 Task 2: Synthetic manifest v10 netted mixed-term terminal losses through the owned journal. From November 1, 2024 through December 31, 2025, it closed with $230.40 cash, $9.60 total tax paid and zero basis. A recent same-symbol purchase preserved the prior journal and head. The v10 funding and insolvency cases also passed. Task 2 remains open pending verified sources, durable caller state and independent review. Self-reviewed. [Evidence record](evidence/2026-12-03-synthetic-accounting-acceptance-v2.md).

2026-12-03 Task 2: Prospective hand calculations cover a terminal netting case and rollback when the loss symbol has a purchase within 30 days. Accounting acceptance remains open. [Prospective cases](evidence/2026-12-03-terminal-loss-hand-cases.md).

2026-12-03 Task 2: the versioned evidence record accepts arithmetic for the specified synthetic fixtures. Both v9 fractional journals replayed against fixed heads and matched a separate decimal calculation. The original January continuation remains unexecuted. Task 2 stays open pending broader supported cases, verified sources, durable caller state and two independent reviews. Self-reviewed. [Evidence record](evidence/2026-12-03-synthetic-accounting-acceptance-v1.md).

2026-12-03: Synthetic manifest v9 completed a fractional wash, a zero-tax December 31 close and a January 2 receipt. From November 1, 2024 through January 2, 2025, the $1 distribution resulted in $0.24 paid for 2024 and $0.86 cash. The pinned v8 journal still replays. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Fractional wash results](2026-12-03-b5-c8-accounting-amendment.md#version-9-fractional-wash-journal-results).

2026-12-03: Synthetic manifest v8 ran a pre-window replacement wash, a tax-funded January sale, the January dividend receipt and terminal liquidation in one owned journal. From November 1, 2024 through December 31, 2025, it finished with $398.70 cash, $36.30 tax paid and zero basis. A funding shortfall preserved the prior journal and head. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Hand cases and results](2026-12-03-b5-c8-accounting-amendment.md#version-8-journal-results).

2026-12-03: Synthetic manifest v7 used one owned journal for January RIC dividend settlement, the same-day sale and year-end liquidation of open short- and long-term lots. From November 1, 2024 through December 31, 2025, it finished with $326.10 cash, $31.50 in 2025 tax and zero basis. An insolvent close preserved the journal and its head; the solvent retry finished with $402.10 cash. Version 7 lacked wash and tax-funded sale coverage. Task 2 remains open pending source verification and independent review. Self-reviewed. [Synthetic cases and results](2026-12-03-b5-c8-accounting-amendment.md#version-7-journal-results).

2026-12-03: The synthetic version 6 journal rejects a separate receipt-year close that would strand terminal liquidation. A focused test checks the tax adjustment and payment dates and order. Earlier version 6 journals that recorded the now-rejected close need the reader pinned to `45d6c8d7` for inspection; preserve their bytes. Accounting acceptance remains open.


2026-12-03 January journal check. Synthetic manifest v6 settled a $10 nonqualified RIC dividend on January 2 before the same-day owned sale. It revised 2024 tax to $2.40, assessed $12 for 2025, and closed the flat book with $145.60 cash and zero basis. The original January case lacked issuer evidence and its continuation remains unexecuted. Task 2 remains open pending verified sources, broader coverage and independent review. This check was self-reviewed. [Hand calculation and scope](2026-12-03-b5-c8-accounting-amendment.md).

2026-12-03: Earlier synthetic version 5 journals can fail replay under corrected rules because their known date predates declaration, a close assessment precedes the receipt cutoff, or floating-point allocation changes a saved snapshot. Preserve their bytes and audit them with the reader pinned to commit `95009ba1`; no migration or stable-format compatibility is claimed. A fixture created and read by the pre-fix reader verifies that an incompatible opening fails closed without changing its bytes; independent review remains open. Accounting acceptance remains blocked.


2026-12-03 qualified RIC review corrections: Version 5 now retains the receipt observation and issuer classification dates separately, dates the revision at the latest of those dates and the holding-window end, and requires manifest facts between declaration and ex-date. Its compound close rejects a December 31 assessment before the accepted receipt as-of date. Lot and entitlement shares must reconcile within 1e-12 absolute or relative tolerance; qualified and ordinary income share the same gross. Version 4 replay and its existing close guard are unchanged. Some version 5 journals written by the earlier prototype may fail replay if corrected arithmetic changes a recorded result; their bytes are not migrated. This is self-reviewed synthetic work; source verification, independent review and accounting acceptance remain open. No comparison is authorized.

2026-12-03: Synthetic manifest v5 records ex-date lot quantities and later partial sales, then applies separately dated issuer eligibility and lot-specific common-share holding periods after the 121-day window ends. The issuer fraction is not shareholder qualification. The path requires caller-attested complete, unhedged history and ordinary character; unknown character, unsupported history, refunds and prior amendments remain rejected. Trading is blocked from the earliest possible cash date through settlement. This is self-reviewed synthetic work, not accepted accounting; verified source completeness and independent review remain open. See the [hand cases and limits](evidence/2026-12-03-qualified-ric-hand-cases.md).

2026-12-03: Additional RIC hand cases pinned acquisition and window-end boundaries and required explicit ordinary character and end-of-window risk evidence before testing.

2026-12-03: Synthetic qualified RIC holding-period and delayed-character hand cases were recorded before testing. Accounting acceptance remains open; no research comparison is authorized.

2026-12-03 independent-head implementation: the synthetic journal now requires a caller-retained head for creation, reads and transactions and returns the next head, including with a durable blocked outcome. Explicit uncertain retries accept only the matching immediate successor and re-sync the directory; bound receipt conflicts require the original caller ID. The caller must durably and independently retain and serialize the head and pending request. Versions 1, 2 and 4 keep their existing supported replay; version 3 remains rejected. Source authenticity, completeness, independent review and accounting acceptance remain open; this synthetic implementation is self-reviewed and is not authorized for comparisons.

Earlier dated entries describe the state at that time.

2026-12-03 Task 2 conflict-stop prerequisite: generated receipt-conflict stops now bind a versioned original caller ID, canonical command hash and predecessor, validated during replay. Unbound historical stops remain readable, but cannot establish a conflict retry; their bytes are not migrated. At that point the journal had no caller-held independent head; accounting acceptance and independent review remained open. This synthetic work is self-reviewed.

2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.


The synthetic RIC receipt comparison preserves exact integer input precision when applying the absolute tolerance, preventing a large integer mismatch from disappearing during float conversion. This correction is self-reviewed; independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement recheck: the synthetic journal uses manifest version 4, compares receipt amounts within an absolute $0.000000001 tolerance, and durably blocks canonical receipt conflicts with collision-safe transaction IDs. All version 3 journals fail closed pending independent evidence; their bytes are preserved. Versions 1 and 2 retain their existing limited behavior. This is self-reviewed synthetic work; source completeness, an independent external head, independent review and accounting acceptance remain open.

2026-12-03 Task 2 manifest review fixes: opening replay rejects known events on or before the window start; ordinary dividend commands cannot use pinned event identities; conflicting registration facts persist a block even after a valid registration. Ex-date evidence availability, real source completeness, an independent external head, settlement and accounting acceptance remain unresolved. This is self-review; independent review remains open.

2026-12-03: The synthetic journal has a pinned known-event guard and durable failure stop; RIC settlement, independent head pin and source completeness remain unsupported. Accounting acceptance remains blocked. See [journal report](evidence/2026-12-03-synthetic-journal-core.md). Self-reviewed.

2026-12-03: The [synthetic journal review fixes](evidence/2026-12-03-synthetic-journal-core.md#review-fixes--2026-12-03) tighten lock names, JSON and dates. The journal is still restricted to empty synthetic manifests; external head verification, source completeness and RIC support remain unimplemented. Acceptance remains blocked and this work is self-reviewed.

2026-12-03 Task 2 integration attempt: the requested durable, single-writer RIC comparison path is **not implemented**. The [implementation contract](evidence/2026-12-03-ric-integration-contract.md) maps the existing interfaces and a proposed journal, replay, chronology and atomic revision path. Accounting acceptance remains blocked; no new accounting result or independent review is claimed.


The isolated RIC revision prototype now requires explicit funding-sale proceeds and gain when a sale date is supplied; an explicitly zero gain remains valid. This self-reviewed correction does not integrate the model or establish accounting acceptance.

2026-12-03 Task 2: an isolated flat-rate synthetic RIC revision now stages an evidenced January receipt, prior-year ordinary-income assessment revision and full funding. The precommitted $10 receipt yields $2.40 tax and $7.60 cash; with a $5 later sale it yields $12.60 cash and a $2 next-year gain. This is not integrated into the comparison facade or accepted for comparison. Its single-rate model excludes loss history, refund, real source verification and durable replay; independent review remains open. The original January 2 $14.40/$145.60 example lacks the required RIC facts and was not executed. Self-reviewed.


2026-12-03 Task 2: prospective synthetic RIC recognition and assessment-revision cases are recorded before implementation; integration and accounting acceptance remain open.


## RIC gate review blocker, 2026-12-03

**Task 2 remains open; the comparison facade is not accepted for comparisons.** The review found that a caller can catch a rejected registration, including one rejected while an ordinary receivable is outstanding, and then proceed to close. The current stop is an instance field outside the event chain. The underlying `TaxLotBook` stores its events in a Python list, and the comparison facade has no durable write, restart, replay or recovery contract. Reopening an attested book can therefore lose any stop. A hash-chained event by itself would document a call in that in-memory instance; it would not make the event durable or prove no entitlement was omitted.

The payment and observation dates are caller assertions, not a source-qualified event or revision with a verified availability date. Registration and staged actions also have no single-writer enforcement: concurrent operations can both observe the old state and an action can commit after registration. Point-in-time output in the synthetic timeline is conditional on its asserted inputs, not evidence of actual source availability.

Before accepting a fix, establish a durable event store with atomic append and recovery of the stop, a transaction or enforced single-writer contract covering registration and every staged action, and an adapter bound to verified corporate-action source identities, revisions, availability and a defensible completeness scope. The failure marker must survive a caught unsupported registration and prevent subsequent closes even with an ordinary receivable pending. Test restart, write failure, concurrent close/registration and point-in-time revisions. If completeness cannot be established, keep comparisons blocked. A marker and lock can be built for synthetic instances, but neither can supply the absent source or persistence contract; this review does not claim they are impossible to implement independently. No code change, source verification, accounting acceptance or independent review is claimed here.

2026-12-03 RIC comparison gate: a caller can register a synthetic, unclassified year-end RIC/REIT entitlement on the comparison facade. The gate reports the separately asserted payment date and evidence date without booking cash or tax and blocks further economic actions, including annual close and funding. It has no release or persistence mechanism; callers can omit an entitlement, and input labels are not verified. No qualified or unqualified classification is accepted. This is self-reviewed, not accounting acceptance; verified complete inputs, issuer character, point-in-time recognition, atomic funding and independent review remain blockers. See [precommitted cases](../../paper-system/tax-lots/2026-12-03-ric-comparison-gate-cases.md).

The precommitted synthetic checks now identify mixed-term sale lots, tie the pre-window wash adjustment to its purchase, verify funding event order, and retry terminal liquidation after insolvency. The January example tests rejection only; its full continuation remains unsupported. These assertion corrections are self-reviewed; accounting acceptance remains open.

The synthetic comparison facade also rejects splits that overflow an unmatched wash-sale quantity, even when no shares remain. The failed action rolls back. This focused correction is self-reviewed; accounting acceptance and verified inputs remain open.

2026-12-03 facade review corrections: the synthetic comparison facade rejects legacy funding dividend credits, closed-year wash adjustments even when tax and carry remain unchanged, and splits producing nonfinite staged holdings or wash quantities. Failed actions leave the ledger unchanged. Same-year wash identity and the terminal seal have stronger regression checks. The pinned historical books and results are unchanged. These checks are self-reviewed; accounting acceptance and independent review remain open.


2026-12-03 synthetic comparison boundary: a new study-local facade owns an attested same-year opening, stages economic actions, requires the annual close and full payment together, and rejects closed-year amendments. The separately committed hand cases matched, including $240 2024 tax, $120 of 2025 sale gains, $1,001.20 terminal cash and atomic insufficient-funding rollback. The historical APIs remain available for historical work; only the new facade is the proposed comparison interface. This is self-reviewed, not accounting acceptance: verified data, January RIC recognition, late classification, broader precommitted cases and independent reviews remain open. Private Python state is not a security boundary. No backtest or production activity occurred.


2026-12-03: Hand calculations for a narrower synthetic comparison boundary were recorded before execution; implementation and accounting acceptance remain open.


2026-12-03 review correction: A retried synthetic year-end assessment now rejects an existing close with the wrong date or followed by a same-day economic action. A cross-year wash replacement overflow test confirms rollback of the original assessment, lots, cash, events and action date. The 203 study-local checks passed. This is self-reviewed; accounting acceptance and the existing blockers remain open.

The study-local synthetic OpeningBook now requires correctly dated prior-year assessments before public economic actions, rejects actions after the same-day close, and rejects midyear or skipped closes. Funding still stages its specified actions and payment atomically; ordinary actions do not force callers to use that operation. The checks are self-reviewed, and accounting acceptance remains blocked by unverified input completeness and provenance, dividend tax treatment, precommitted calculations and independent review. No historical tax-lot code or results changed.


The synthetic receivable interface now requires each earlier modeled year to have an assessment dated December 31 before recording an entitlement or payment. A focused regression first failed because a 2025 entitlement was accepted without a 2024 close; after the guard, 84 targeted receivable, integrated accounting and funding checks passed. Rejected actions leave the ledger unchanged. At that stage this guard did not cover ordinary trades or prove that an assessment followed every same-day action. Source records, dividend qualification, January recognition, complete opening history, comprehensive chronology and independent review remain unresolved; accounting acceptance remains blocked. This is self-reviewed synthetic work.

The isolated synthetic RIC/REIT timeline requires a separate caller-asserted payment evidence availability date. Before that date, payment and recognition remain unknown, even for an eventual February payment; an unsupported payment fails when evidence becomes available. Cash is dated to payment and recognition becomes known on the evidence date. Missing payment evidence stays pending; the zero cash output then means no confirmed cash, not proof of nonpayment. An evidence date without payment or before payment is invalid. Other supplied facts are assumed available by the ex-date, and the evidence is not verified. The calculation is not integrated with the ledger; existing January guards and accounting acceptance blockers remain. This change is self-reviewed.

Task 2 synthetic RIC/REIT timeline: hand-calculated examples were committed before tests and execution. An isolated, synthetic calculation separates entitlement, confirmed recognition on December 31 and actual January cash payment. It accepts only unclassified distributions and caller-asserted evidence; it is not connected to the ledger. The existing January guards stay in place. Accounting acceptance, verified facts, classification, lot-level holding periods and amendments remain open. This work is self-reviewed, not independently reviewed. See [the examples](../../paper-system/tax-lots/2026-12-03-synthetic-ric-dividend-timeline.md).

The synthetic accounting interface now rejects all January dividend payments, including direct and funding credits, until issuer, declaration, record-date and payment facts can establish the proper tax year. This conservative guard also rejects some valid January payments. Investor holding-period qualification and verified source provenance remain open; accounting acceptance remains blocked. This correction is self-reviewed.

The synthetic path rejects unknown source labels, rejects mixing legacy dividend credits with receivable-based credits across the book, and checks finite tax aggregates after each replayed assessment. A staged close regression verifies rollback of a new assessment, dividend receipt and sale. Source identity and raw prices remain caller assertions; accounting acceptance remains blocked. These corrections are self-reviewed.

The study-local synthetic close now handles a previously assessed year and dated outstanding receivables alongside funding sales and payment, atomically. In the precommitted example a $24 assessment, $1 dividend and $100 sale leave $77 cash, with $0.15 dividend tax in 2025. A later receivable remains unpaid; explicitly unknown sources and ambiguous same-day ordering fail closed. The source label remains a caller assertion, not verified provenance. Targeted tests passed; this is self-reviewed and does not establish accounting acceptance. Direct-action bypasses, verified data, and independent review remain open. No production or broker action occurred.

Review corrections require payment of a dividend due in the assessed year before year-end assessment; reject renames with outstanding receivables and nonfinite replay aggregates, reject duplicate symbol/ex-date entitlements and same-day split/dividend ordering, and reject nonfinite annual tax aggregates atomically. Opening history now requires an explicit attestation that no pre-window dividends remain unpaid. The synthetic funding close now stages caller-labeled receivable payments in date order with funding sales and the tax payment; later receivables remain unpaid, and ambiguous same-day ordering fails closed. Source and raw-price labels are caller assertions, not bound to verified records, and duplicate detection cannot establish source completeness or distinguish multiple legitimate distributions on one ex-date. Actual dated corporate-action and price provenance, pre-window receivable support, broader funding integration, direct-action bypasses and independent review remain blockers for accounting acceptance and allocation comparisons. These changes are self-reviewed; no strategy run or production action occurred.


**Classification:** Internal research and engineering audit

**Date:** 2026-12-03

**Audience:** Research collaborators and owner

## 1. Executive summary and audit

**Decision: not accepted for allocation comparisons.** Six isolated synthetic checks agree with
hand calculations, but they do not provide an opening-lot and pre-window wash-history interface or
a complete automatic tax-funding and insolvency path. Historical `Book` has material January
sequencing and payment problems. The six examples are narrow checks, not acceptance of either
complete accounting path, tax-law compliance or an actual personal return. No strategy result was
calculated and no production state was accessed.

The examined source is Git commit `f32a05f4d6d7e44b40b8f363f6c956b1e59ccab5`:
[`tax_lots.py`](../../paper-system/tax-lots/code/tax_lots.py) SHA-256
`e881458bf2dfee671dff202127c54fa2867ff5ce4d43a337d881f8fce52826d3`, and
[`a23_rebalance.py`](../../../src/ggTrader/lab/a23_rebalance.py) SHA-256
`174a17e502b7e2fdb021af4bd5134b63009d544019347b3b3fc3331d58d139ba`.
The new runner and examples are versioned with this audit; JSON identifies the base revision and
truthfully marks the working tree dirty during execution. The runner now checks both the tax-lot source and original examples hashes.
The check was self-reviewed; it is not an independent vendor review.

## 2. Synthetic observations

The [brief](2026-12-03-b5-c8-accounting-brief.md) specifies the inputs, actual event order and arithmetic. The calculations were not established as committed before execution.
Raw outputs are in [_b5_c8_accounting_results.json](_b5_c8_accounting_results.json). The overall
synthetic date range is 2023-01-01 through 2025-12-31, not a performance evaluation against SPY.

| Case | Expected and observed | Scope |
|---|---|---|
| January sale and dividend | 2024 tax $0; 2025 tax $16.20; cash $308; basis $800 | January items are dated in 2025. |
| Mixed terms | Tax $24; cash $500; basis $900 | Highest basis first selects the short-term lot. |
| Pre-window replacement | Tax $0; cash $700; basis $550; short-term carry −$150 | Purchase 30 days before sale was supplied as a historical buy; assumes no later replacement. |
| Funding sale | 2024 tax $120; 2025 tax and unpaid $9; cash $0; basis $1,440 | The funding sale is a manually supplied fill. |
| Insufficient cash | Payment rejected; cash $0; basis $2,000; unpaid $240 | At $1 per Y, terminal liquidation sells all 20 shares before payment fails: cash $20, no shares, $240 unpaid. |
| Terminal liquidation | Estimated and actual cash $1,877; basis $0 | Both lot terms are used; no costs. |

All six agree with the specified calculations. Rates are synthetic 24% short-term and ordinary,
15% long-term and qualified; zero fees and no external transactions. The opening positions are
created by synthetic buys, not imported lots. The runner reads private lot state only to inspect
basis; that is not a supported seeding interface.

## 3. Accounting map and discrepancies

Historical [`Book`](../../../src/ggTrader/lab/a23_rebalance.py) accepts dollar buys and sells,
charges one basis point per side, sorts long-term lots first and then highest basis, reinvests
cash distributions and pools income with capital gains. Its date-only wash check does not match
replacement quantities, does not handle later buys, can include future-dated recent buys and can
assign basis to a lot that disappears. Its `year_end()` has undated annual buckets; the
[allocation driver](../../allocation/_lib/a23_backtest.py) and
[century driver](../../allocation/century-leverage/code/century_leverage.py) process first-session
January trades and distributions before closing the preceding year. `pay_tax()` may leave negative
cash; `liquidate()` sells by term, assesses and pays, but funding sales after assessment could create
unassessed gains. Marked value does not subtract accrued unpaid tax.

[`TaxLotBook`](../../paper-system/tax-lots/code/tax_lots.py) takes quantity and caller-priced fills;
it orders highest basis first across holding terms and uses dated transactions. Dividends are paid in
cash and classified by the caller; reinvestment requires a buy. Income is kept separate from capital
losses, while short- and long-term capital gains and carries net by character. Same-symbol wash
matching is quantity based across the 30-day window and can amend an assessed year. It does not
cover substantially identical different symbols or outside-account purchases. `year_end(year, asof)`
assesses; `pay_tax` requires cash and an existing assessment; `liquidation_value` estimates and
`terminal_liquidate` sells, assesses and pays. Execution dates, costs and funding are the caller's
responsibility. Terminal liquidation is not atomic on insolvency: fills and assessments can persist
when payment raises `InsufficientCash`; a caller must handle this state before acceptance. The private stock-signal driver has its own funding loop, which is not an accepted
allocation driver.

The books make different lot-selection and income-netting choices. In particular, a $100 short-term
loss plus $100 qualified income produces zero in `Book`'s pooled model; the separate-income model
would assess $15 and carry the $100 loss under these synthetic assumptions. This is an arithmetic
example, not an additional executed case or a tax-law conclusion.

## 4. Historical evidence

Existing reports, results and the distinct historical `Book` remain unchanged. The preliminary
one-year check and these six synthetic examples do not establish real broker-ledger parity.

## 5. Next action

Specify and implement a public opening-lot contract with complete pre-window wash history, choose a
lot-order policy, and implement and test the complete dated tax-funding path, unpaid balances and
insolvency behavior before allocation comparisons use it. Specify distribution entitlement,
classification and timing, fees, same- and cross-symbol wash assumptions, year closure before January
events, and terminal versus marked value. Test year-crossing wash amendments, loss plus qualified
income, costs, opening lots and funding sales in the complete caller. Reconcile ETF data separately.

## 6. Limits and reference context

The read-only gg-library search covered Trading and Mathematics-Statistics. Georgia Tech's
*Machine Learning for Trading*, Project 5 (Fall 2023 courseware; bundle
`gatech-ml4t/880d0db5495ae78d.html`, SHA-256 `2a98b7e546`, segment 0 offset 5988)
notes that transaction costs include tax considerations and models trading costs explicitly; this
supports treating the zero-cost examples as unit checks only. The Mathematics-Statistics search
did not yield a relevant tax source. The paper index was stale, 44 papers were unclassified and
75 bundle items lacked searchable text. These library findings do not establish current tax law.

## 7. Validation record

The original targeted `scripts/run_tests.sh` run passed two tests; its exact arguments were not
recorded. Its first red run failed during collection because the new examples module did not yet
exist, so that failure did not demonstrate an accounting regression. The follow-up fix and exact
checks are recorded in the [implementation report](../../../.superpowers/sdd/2026-12-03-b5-c8-full-triage-testing/task-2-implementation-report.md). Acceptance remains open.

## 8. Subsequent synthetic opening-history prototype

The study-local [importer](../../paper-system/tax-lots/code/opening_history.py) seeds homogeneous lots at a history boundary, recording adjusted per-share basis, original purchase date, tax holding-period start and whether a replacement slice was already used. It records those assumptions in the hash chain and replays ordered same-symbol buys and sells before the window through the pinned ledger. It requires at least 30 days of history, and explicit caller attestations that the fill history is complete and no prior sale remains eligible for a wash match at the boundary. Seed basis and holding periods must already reflect earlier adjustments; splits and renames during replay are unsupported. Completeness and the assertions cannot be proven by the importer. Only buy and sell fills are accepted; opening cash is supplied at the boundary, and earlier income, tax assessments, loss carries and external or cross-symbol activity are not imported. The caller must enforce chronology after return.

Targeted synthetic fixtures check mixed short- and long-term lots, the 30-day backward replacement boundary, a pre-window loss followed by a replacement purchase, invalid inputs and the event chain. The prototype does not establish complete comparison-path acceptance, real broker parity or tax-law compliance. Funded sales, chronological year closing, integration and independent review remain open. The original report, raw JSON, pinned book and historical Book remain unchanged.


## 9. Opening-history review correction

The prior description of caller-enforced chronology in section 8 records the original prototype.
The revised importer enforces a window-start and nondecreasing calendar-date boundary on its
public dated actions. It requires an original purchase ID and explicit same-day purchase order,
keeps that identity across washed and unwashed slices, rejects duplicate slice basis/date ties
whose original ordering cannot be established, rejects symbols with whitespace or lowercase,
and records tax rates in the opening event. A synthetic direct replay confirms that a sale of
five washed shares at $80 does not treat the five unwashed shares of the same purchase as
replacement shares; a later purchase matches the $100 loss and refers to the sale event.
Same-day action order is still supplied by the caller; completeness attestations, external
transactions and earlier tax history remain unverified. Terminal liquidation is still non-atomic
in the pinned book. This correction was self-reviewed and does not constitute independent
review or accounting acceptance. No historical result or pinned source was changed.


## 10. Opening-history recheck correction

The importer rejects multiple unused slices of one purchase and unused slices with a transferred
holding period, because their wash matching would depend on input order or contradict their status.
It requires the repository's canonical Yahoo ticker form at import, replay, action and price-map
boundaries. The returned interface contains a private ledger instead of inheriting its mutators;
unbound pinned-book calls and wrapped-method access cannot bypass its public date checks, and its
recorded immutable tax parameters cannot be replaced through the public interface. This is an
internal Python interface, not a security boundary against deliberately accessing private state.
The pinned book's terminal liquidation remains non-atomic, and the separate transactional prototype
is not integrated. Complete history, lot policy, closing, tax funding and independent review remain
open. This correction is self-reviewed and is not accounting acceptance.


## 11. Synthetic year close and funding prototype

A study-local synthetic close-and-fund operation now closes December 31 before dated, caller-sized funding sales and a specified payment, committing all or none. It records costs and source lot identity; January gains are assessed in their actual year. The finite sale limit fails closed. Targeted examples passed, but direct book actions can bypass the operation, terminal liquidation is not integrated, and accounting acceptance and independent review remain open. The [frozen synthetic policy](../../paper-system/tax-lots/2026-12-03-synthetic-year-close-policy.md) records inputs, costs, limitations and prewritten hand calculations. In the two-asset case the 2024 tax is $240, January net proceeds are $270, remaining cash is $30 and 2025 tax on the $120 gain is $28.80; a $10 qualified January dividend adds $1.50. Insufficient cash, missing shares, invalid timing and the sale limit leave the original book unchanged. This work is self-reviewed and is not independent review or acceptance.

Review corrections reject a funding window that skips the next year-end and an assessment dated before December 31, allow only a $0.0000000001 absolute cash-roundoff shortfall, and reject nonfinite aggregates atomically. The $500 sale at 7% costs funds $465 in the synthetic check. This is self-reviewed; independent review, integration and accounting acceptance remain open.


## 2026-12-03 replay and rounding review fixes

Cross-year opening replay now assesses each December 31 after that day’s fills and before the next year. It requires an explicit attestation of no prior loss carries, unpaid tax or earlier taxable activity in the starting year, and no omitted taxable activity during replay; nonzero prior history is not supported. The same attestation is required before a later assessment of a same-year import. A cash-roundoff event records the exact target balance, avoiding a second floating-point addition. These are synthetic, self-reviewed fixes; independent review, complete history, terminal integration and accounting acceptance remain open.


## 2026-12-03 event-order and buy-cash review fixes

The synthetic close now rejects an existing December 31 assessment followed by a same-day economic action, using event order for every modeled year. Each buy records a dated version 1 `buy_cash_balance` event referencing the original buy; its `cash` is the authoritative resulting balance for reconciliation, not another transaction. The pinned book and historical results are unchanged. These fixes are self-reviewed; direct-action bypass, complete history, terminal integration, independent review and accounting acceptance remain open.


## Synthetic integration, 2026-12-03

The study-local guarded book now exposes explicit close-and-fund and exact-lot atomic terminal liquidation, retaining the prior realization identity and event chain. The [precommitted examples](../../paper-system/tax-lots/2026-12-03-integrated-synthetic-examples.md) passed in six integration tests; the four targeted files passed 89 tests total. In example 3 the test sold X and Y for zero **before** the year close; the precommitted prose placed those sales after the close. Both leave the $240 interest tax and $10 terminal proceeds in this model, but this timing discrepancy means that particular chronology was not precommitted as executed. The tests are synthetic and self-reviewed, not independent review. Prior tax history other than the attested zero case remains unsupported, completeness attestations are unverified, and ordinary book actions can bypass the close-and-fund operation. Complete-path accounting acceptance remains blocked pending independent review and verified inputs. The pinned book and historical results were not changed.


## Integrated accounting review corrections, 2026-12-03

Review fixes seal a successfully terminally liquidated book against further economic actions; a later replacement purchase could otherwise turn the illustrative $150 into a $12 tax liability. The atomic close can stage caller-supplied dated dividends before funding sales; same-day dividend and sale ordering is rejected. The insolvency test now closes 2024 before the 2025 loss sales. Direct book actions can still bypass the close operation, input completeness and classifications are caller attestations, and full accounting acceptance remains blocked. These fixes are self-reviewed.

The insolvency case retains $240 unpaid, zero assessed carry, $150 unassessed 2025 short-term loss, and the Z holding before and after the failed terminal operation. The direct-action bypass remains; the atomic funding operation does not support arbitrary intervening actions. Same-day dividend and sale order is deliberately unsupported. The pinned ledger and historical evidence remain unchanged.

### 2026-12-03 dividend entitlement and terminal assumption

The synthetic funding operation rejects a dividend after a same-symbol funding sale: it does not
model a separate entitlement receivable. Before using it in a comparison, establish entitlement
on ex-date, payable-date cash, and valuation through liquidation. Terminal cash assumes no later
same-symbol or outside-account replacement purchase changes a loss during the remaining 30-day
wash window; cross-symbol and outside-account activity remain outside this model. Loss-status
queries are read-only and do not advance the book's action boundary. Accounting acceptance remains
open.

The synthetic funding caller must explicitly supply the dividend's entitled share count. The
prototype rejects absent or nonmatching entitlement instead of crediting shares held at payment
as though they were entitled. It still cannot pay a differing entitlement: receivable modeling and
independent verification of the caller's count remain open. Loss-status queries reject dates before
the sale and do not change the action boundary.

### Precommitted synthetic receivable examples, 2026-12-03

Before implementation: one X share worth $100 on December 1 becomes worth $99 on
December 2 (ex-date); one share entitled to $1 payable January 2 has a $1 receivable,
so raw-price holdings plus receivable remain $100. Selling the share for $99 before
payment leaves $99 cash plus $1 receivable; payment gives $100 cash. With two shares,
selling one for $99 leaves $99 cash, $99 holdings and $2 receivable; selling both
leaves $198 cash and $2 receivable, and payment gives $200 cash. A second payment,
missing source evidence, unknown or late tax character, adjusted-price valuation,
out-of-order events and terminal liquidation with an unpaid receivable must fail without
mutation. This model assumes classification is known by ex-date and treats the payment
as income in its payment calendar year; these are modeling assumptions, not a tax ruling.

### Synthetic receivable implementation

The study-local synthetic dividend path records an evidenced ex-date entitlement and values the unpaid receivable with raw prices; payable-date income uses the original shares even after sales. Unknown or late character, overdue payments, adjusted prices and terminal liquidation with an unpaid receivable fail closed. The model assumes character is known by ex-date and taxes income in the payment year. These are self-reviewed synthetic checks, not accounting acceptance; evidence completeness, direct-action bypasses, broader funding integration, and independent review remain open. No strategy run or production use occurred.

The source identifier and known date are caller-supplied, not independently verified. The raw-price valuation is before tax; terminal liquidation rejects outstanding receivables; the newer close-and-fund path handles supported dated payments. The legacy dividend method remains available outside this path; it cannot be mixed with receivable-based credits in the same book. The caller must provide all events, avoid bypassing the guarded interface, and pay on the exact payable date. Receivable valuation does not advance the event boundary. The examples above were written before implementation and separately committed afterward, so the commit timestamp alone does not establish the original writing order. The pinned tax ledger and historical evidence remain unchanged.

### Precommitted cross-year dividend checks (2026-12-03)

IRS [Publication 550, Dividends received in January and Qualified Dividends](https://www.irs.gov/publications/p550) says a RIC or REIT dividend declared and record-dated in October–December and actually paid in January is reported in the declared year. The ordinary common-stock holding-period rule generally requires more than 60 days in the 121-day window around ex-date; exceptions and diminished-risk days matter. A fund's eligible portion alone does not establish an investor's qualification.

Before running the new tests: a one-share, $1 entitlement ex 2024-12-02 and payable 2025-01-02 has ambiguous issuer, declaration, record and actual payment facts. Reject it before adding any event or cash, for either boolean. A January 2025 ex-date with a January 2025 payment is not cross-year and remains permitted by this narrow guard; the flag is still an unverified synthetic assertion. A December 2024 ex-date with February 2025 payment remains permitted by this narrow guard, assuming payment occurs on the specified payable date; it is not proof of tax character. The existing cross-year January examples in earlier results remain historical, not valid current evidence of correct tax-year treatment.

Acceptance requires separately modeling the tax year and cash payment date, complete issuer/declaration/record/actual-payment facts, and delayed, potentially partial qualification based on each investor lot's holding period and risk exposure. Do not infer that every January payment qualifies for the special rule. Caller-supplied character and known date remain assumptions, not verified facts; this guard does not fix direct dividend entry or other unsupported distributions. Accounting remains unaccepted.

The two cross-year January tests failed before the guard because no error was raised; after the guard, both pass and the same-year January example passes. The receivable, year-close funding, integrated accounting and opening-history targeted tests passed (122 total) under the capped, locked wrapper. Existing synthetic funding tests now use February payment dates; the prior January results remain above as historical evidence. This work is self-reviewed, not independent review. No live data, broker, production state, database write or backtest was involved.


### Separately precommitted full-path checks, 2026-12-03

The [prospective cases](evidence/2026-12-03-preexecution-full-path-cases.md) were committed at `397cbce9` before these tests were written or executed. The comparison-facing facade passed five isolated checks: mixed-term terminal sales retained $100 basis and $50 gain in each term and returned $280.50; the October 20 replacement absorbed the November 5 $30 loss, producing $110 basis and $187.60 terminal cash; the January 2 funding sale had a $35 gain in 2025, with $24 assessed for 2024, $8.40 for 2025 and $202.60 terminal cash; insolvency left events and cash unchanged; and the January dividend was rejected without mutation. The January sale and dividend continuation and its $145.60 calculation were **not executed**: the facade rejects the entitlement. The insolvency check verifies remaining position through the unchanged event stream, not a separately exposed lot balance.

These outcomes match the tested expectations; the January full path is unsupported, not a successful accounting comparison. The test runner used the shared lock, 4G memory cap and no swap. Attestations are not verified source completeness or legal tax treatment. Prior tax history, January recognition, dividend qualification, source and price provenance, broader full-path coverage and independent reviews remain blockers. This is self-review; the path is not accepted and dependent comparisons remain blocked. The pinned historical ledger and results are unchanged.


Prospective dated journaled RIC lot and funding calculations were recorded before tests in [the hand cases](../../paper-system/tax-lots/2026-12-03-journaled-ric-hand-cases.md). Integration and acceptance remain open.


## 2026-12-03: synthetic journaled RIC settlement

Status: **Task 2 remains open; accounting is not accepted.** The separately committed [hand cases](../../paper-system/tax-lots/2026-12-03-journaled-ric-hand-cases.md) fix dates, lots, costs and expected amounts before testing. A version 3 synthetic journal accepts exactly one asserted nonqualified RIC event. Registration records the original held lot slices before ex-date actions. An initial fully paid assessment may close before the pinned earliest possible cash date; further economic actions at or after that date stop until receipt evidence arrives. Settlement records cash on the actual January date, records prior-year income and the assessment revision on the separate evidence date, and commits those entries, optional costed sale fills and payment together under the existing single-writer journal lock. The sale uses the book's HIFO selection, requires the specified single actual owned lot and records net proceeds, basis and gain. A duplicate transaction ID replays without duplicating economics; conflicting receipt facts persist a block.

In the hand case the two original X shares earned $10 despite selling one after ex-date. The initial $24 assessment was paid January 9; evidence January 15 revised it to $26.40, and payment left $7.60 without a sale. The January 16 sale of the remaining X share generated $5 net proceeds and $2 of 2025 gain; January 17 payment left $12.60. These amounts are synthetic, not strategy returns. Tests also cover an invalid lot, oversale, loss sale, ambiguous dates, qualified or late manifest facts, conflicting evidence, overpayment, failed atomic replacement, uncertain commit/retry, restart and two ordered independent process writers. The original historical tax-lot implementation and recorded evidence were not changed.

This is self-review. Caller assertions are not verified source records or proof that every distribution was reported; an external trusted head is absent. Only one synthetic event and one already-closed tax year with fully paid prior tax, no losses, carry, wash adjustments, earlier amendments or refund is supported. The funding example's sale is optional because the $10 receipt itself funds the $2.40 revision; a genuine cash-shortfall settlement is unreachable with nonnegative cash and this flat nonqualified rate capped at 100%, so no insufficient-cash execution is claimed. The source-to-accounting integration, wider tax treatment and independent reviews remain unresolved. No backtest, live data, broker, production, database write, merge or push was used.

The final targeted synthetic RIC, journal and comparison regression run passed 92 checks using the locked test wrapper with a 4G cap and no swap. The whole study suite was not run by this implementation sub-agent.
