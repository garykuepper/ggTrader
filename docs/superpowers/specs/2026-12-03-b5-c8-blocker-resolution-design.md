# B5 and C8 blocker-resolution design

Status: Draft for owner review. Date: 2026-12-03.

## Purpose and constraints

Resolve the data and accounting gates for the B5 and SPY/SSO research comparisons. Preserve historical results and failures, including A24's historical NO-GO. This design does not authorize an allocation change, broker order, production access, live collector, purchase, push, merge or forward registration. The paper trader and cron remain stopped; the account is taxable.

The owner chose to exhaust free sources first and review specific paid options and prices if free evidence is insufficient. The owner chose separate BIL and synthetic Treasury-bill rate-proxy cases, a descriptive drawdown/after-tax return trade-off without a numerical pass bar, and September 30, 2027 as the proposed forward end for both studies. Each registration requires separate approval and prospective dates.

## Approaches

1. **Parallel free-source audit and forward preparation — selected.** Reconcile historical evidence while completing accounting and designing prospective capture. A historical gap need not delay forward preparation; neither lane scores before its own gates pass.
2. **Historical first.** Resolve all historical data and accounting verification before forward preparation. This simplifies sequencing but a missing archive can delay everything.
3. **Forward first.** Prepare prospective capture and defer the historical diagnostic. This reduces reliance on missing historical vintages but offers less context before the proposed 2027 review.

## A. Free sources and historical diagnostic

Inventory free sources for as-traded SPY, SSO and BIL opens and closes, splits, distributions, ex-dates, payable dates and tax character, plus dated bill-rate releases. For each proposed interval pin provider, raw bytes, hashes, retrieval time, field semantics and evidence of when each revision became available. Observation time and documented historical publication time are different facts. A current file is not a historical vintage, and silence does not prove no action.

Reconcile issuer action rows with independent records where available, including BIL's documented 2017 reverse split and the split-normalized BIL close in the old A23 file. Check exchange sessions, actual first and last usable bars, raw-versus-adjusted prices, distributions, split ratios, conflicts and missing records. Missing completeness or availability evidence stops the affected case. The BIL ETF and bill-rate proxy remain separate; the proxy needs its own accrual and tax convention.

Investigate the previously requested B5 windows and the historical A23 window first as diagnostics; verify and report actual endpoints rather than assuming the requested dates were scored. Record a per-case evidence matrix: B5/BIL needs SPY and BIL prices and actions; B5/proxy needs SPY prices/actions and the rate-release history; the allocation comparison needs SPY and SSO. A missing input blocks only the cases that depend on it. An evidence audit that identifies an unfillable gap is a valid completed deliverable, not a score.

A historical run may proceed only after its own interval, source hashes, comparator, costs and tax assumptions are fixed. Label it a diagnostic of previously examined history, not a fresh holdout or reproduction of lost B5 inputs. Save provenance-bearing raw JSON and every failed check. If free evidence is insufficient, document the precise missing data and investigate paid alternatives read-only. Present coverage, licensing limitations and cost to the owner before any purchase; do not assume a paid source provides historical revision timing.

## B. Prospective data path

Design a research-only capture path for SPY, SSO, BIL and the selected rate series. Preserve immutable raw bytes, source and instrument identity, observed time, revision and hashes in an append-only ledger with an independently retained head. Select coverage claims and actions when available at or before the decision cutoff. Keep decision, next-open execution and later accounting evidence times distinct; the opening price cannot size a prior-close order. Missing, stale, conflicting or incomplete evidence stops the affected case. Hashes prove byte integrity, not source truth or coverage.

Before connecting capture to accounting, specify and verify each provider's price, action, payable-date and tax-character fields. Reject adjusted prices presented as raw, duplicate distributions, missing actions and unresolved conflicts. Exclude a late revision from decisions made before it was available, but retain it as dated evidence for later eligible accounting. Distinct same-date distributions require independently verified identities; ambiguous duplicates stop the case. Apply splits to holdings and basis and avoid counting distributions twice. Establish a verified 273-close SPY warm-up before B5 registration. Date-only bill-rate evidence becomes eligible no earlier than the following Eastern midnight; exact timestamps follow the stated strict cutoff. Pre-registration observations are inputs, not scored forward sessions. Design and isolated fixtures may proceed; ingestion or deployment of a live collector needs separate authorization.

## C. Accepted accounting path

Choose one versioned, repository-compliant shared accounting entry point for both comparisons, without importing another study's private modules. Preserve pinned historical engines and evidence. Integrate source-qualified inputs, dated entitlements and receivables, lots and basis, holding periods, splits, wash adjustments, annual netting, funded sales, payment chronology and atomic terminal liquidation. Model qualifying January RIC recognition and later classification only as information becomes available. Record ex-date entitlement and payable cash with classification pending when necessary; bind each later classification to its source revision and availability. An annual assessment may be provisional under a precommitted policy, with any supported revision and funding recorded at the later evidence date. The existing B5 brief stops scoring if final tax character or other required evidence is missing; do not relax that rule without a dated approved amendment. Internal provisional accounting may continue for diagnosis, but an affected tax or terminal result cannot be finalized without its evidence. Pin any evidence deadline in the study brief; an expired deadline stops that case. Explicitly reject unsupported losses, refunds, carryovers, cash-in-lieu, outside replacement activity or opening history until supported.

Durably and independently retain the caller's journal head and pending request; serialize writers and test crash/retry behavior. Produce daily account value after modeled annual tax payments and a separate terminal result after receivables, classification and applicable wash periods are resolved. Precommit hand calculations for January sales and dividends, mixed-term opening lots, the 30-day wash boundary, funded sales and their tax year, insufficient cash and terminal liquidation. Compare every case through the same selected path, preserve failed attempts, and pin the acceptance record to exact code and inputs. Independent reviews and repo checks are required. Synthetic passing results do not prove real-world source completeness.

## D. Comparison and registration

After data and accounting pass, prepare equal-fresh-cash 70/30 and 85/15 SPY/SSO cases and a separate illustrative existing 70/30-to-85/15 transition with explicit lots, tax-funded sales and a no-transition arm. Compare with SPY on identical dates. Retain proposed 22–38% and 7–23% SSO bands as research assumptions, document the advisory/annual-review wording mismatch, and label approximate 1.30x and 1.15x exposures against production's 1.0x.

For both studies, freeze starting capital and lots, execution and settlement, costs, tax rates and timing, lot selection and terminal treatment before scoring. State the supported same-symbol wash scope and any separately predeclared cross-symbol sensitivity. For B5, freeze the proposed rule, warm-up, fills, cash settlement, costs, tax treatment, family count and each preselected 75/25 comparator before scoring; the [existing draft](../../../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md) contains the proposed calibration and exposure tolerance. Measure exposure mismatch rather than matching after the fact. Run applicable fast screens and one-run controls. Present each complete registration for separate owner approval; fix timestamp, timezone, prospective start/end, inputs and reporting criteria. Do not backdate a start or automatically extend the proposed end. Report return, drawdown, taxes, costs, failed checks and uncertainty together. A short or calm forward period is inconclusive for long-run or severe-drawdown claims. The proposed September 30, 2027 date is the scoring end, not necessarily the final reporting date: earned but unpaid distributions, final tax classification and wash windows may require later settlement evidence. Report the scoring-period result separately and label terminal wealth provisional until those items are resolved.

A24 remains a separate follow-up decision after the fixed-allocation comparison; its historical NO-GO is preserved and B13 is not automatically promoted.

The final evidence record distinguishes tested, blocked and inconclusive work, links raw artifacts, and reconciles the roadmap and next steps. Two independent vendor reviews and the full local test tier are required before merge.

## Completion checks

- Every required free-source field has dated evidence and explicit interval coverage or a named gap; missing actions never become zero by default.
- A source-to-accounting bridge rejects adjusted-as-raw prices, late revisions, missing payable dates, conflicting actions and incomplete coverage.
- One named accounting path passes its precommitted full-path, atomicity and replay cases under documented limits and independent review.
- Diagnostics and registrations separately pin dates, source revisions, costs, tax assumptions and same-date SPY comparisons.
- Historical results and failed checks remain intact; no forward result is claimed before its sessions occur.
