# B5 and C8 blocker-resolution implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Track each numbered step's checkbox and status word together.

**Goal:** Establish evidence and an accepted accounting path sufficient to decide whether the two research comparisons can be registered and scored.

**Architecture:** Audit historical free sources and prepare prospective data in parallel with a single accounting path. Join them only through a source-specific, revision-pinned adapter after provider semantics and coverage are proved. Historical diagnostics and prospective scoring remain separate.

**Tech stack:** Python 3.12, pandas, Decimal, existing file-backed ETF capture and tax-lot journal, pytest through `scripts/run_tests.sh`.

**Spec:** [Approved blocker-resolution design](../specs/2026-12-03-b5-c8-blocker-resolution-design.md); preserve the [approved B5/C8 design](../specs/2026-12-03-b5-c8-full-triage-testing-design.md).

Phase status: Running. B5 offline completion (Tasks 1–7) and two-vendor independent review (`codex/gpt-6.2-sol`, `claudeAgent/claude-sonnet-5-5`) are Done under Option A-B5 (`DTB3` deferred); on `2026-12-10T07:06:33+00:00` the owner authorized `$10,000` per arm (`"10k and I approve"`), live Option A-B5 pilot verification is Done (`2024-12-10`–`2026-12-09`, `501` sessions, `273`-close `SPY` warm-up verified), B5 prospective registration is Running (`2026-12-10T08:50:48Z`, `--eval-start 2026-12-11`, `08:40`/`20:20 ET` collector timers enabled), and manual/follow-up receipt/ICI settlement gates remain in progress. The [C8 completion plan](2026-12-09-c8-completion.md) tracks the parallel SPY/SSO work.

## Global constraints

- Free sources first; research paid alternatives without purchase and present exact coverage, limitations and price to the owner before any expenditure.
- Paper trader and cron remain stopped; no orders, production-state changes, database loads, collector deployment, merge or push. Real-file ingestion, collector deployment and each registration require separate authorization.
- B5 has separate BIL and synthetic bill-rate cases; report drawdown and after-tax return without a numerical pass bar. September 30, 2027 is the proposed end, not a registered date.
- Preserve historical results and original input limitations. Pin actual start/end, source revisions, costs and tax assumptions; compare SPY on identical dates and retain failed checks.
- Missing, late, conflicting or incomplete required evidence stops the affected case. Hashes prove byte identity, not source truth or completeness.
- Keep historical books and evidence immutable. Share cross-study accounting only from a compliant `src/ggTrader/lab/` home after preserving history and updating move pins.
- Run tests only with `scripts/run_tests.sh`; builders use targeted paths and the shared 4 GiB/no-swap lock. Two independent vendor reviews and the full tier precede merge.
- When a step changes, update this plan, `docs/roadmap.md`, `docs/next_steps.md` and applicable changelog together; a checked box means Done.

## Review focus

- An issuer event or revision known after a decision must not influence that decision; a later eligible correction must remain available for accounting.
- A missing payable date, duplicate action, split-normalized price labeled raw, or conflicting coverage must stop the affected case.
- An ex-date entitlement with unpaid cash and pending tax classification must not become spendable or final wealth early.
- A failed funded sale, late wash adjustment, or interrupted journal write must preserve cash, lots, assessments, events and caller-held head.
- The first scored session must be after registration, and a pending 2027-09-30 end cannot be presented as completed evidence.

## Files and dependency map

- `research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md`: source inventory, per-case evidence matrix and unresolved gaps.
- `src/ggTrader/lab/etf_capture.py`, `tests/lab/test_etf_capture.py`: pinned source records and decision-time coverage.
- `research/paper-system/tax-lots/code/` and `research/audits/b5-c8-accounting/`: existing synthetic journal and precommitted evidence. Shared code, if justified, belongs in `src/ggTrader/lab/` with `research/CODEMOVED.csv` and pin checks.
- `research/allocation/b5-volatility-overlay/`: B5 proposal, fixtures and eventual diagnostic.
- `research/allocation/sso-allocation-review/`: future study home, scaffolded with `scripts/study.py new` only after its documented prerequisites.
- Tasks 1–3 may investigate independently, but serialize index edits and heavy test runs. Task 4 requires verified provider semantics from Tasks 1–2. Task 5 requires Task 3 and the bridge. Tasks 6–7 depend on their specific data and accounting gates. Task 8 consolidates evidence.

## Task 1: Audit free historical evidence

- [x] **Done:** For SPY, SSO and BIL, inventory actual dated raw opens/closes, splits, ex/payable dates, distributions and tax-character revisions; include the previously requested B5 and A23 windows as diagnostics, not fresh holdouts. Record actual source coverage, retrieval date, SHA-256, field semantics, licensing and publication-time evidence.
- [x] **Done:** Reconcile issuer actions against an independent source where possible, including BIL's 2017 1-for-2 split. Record a per-case matrix: B5/BIL needs SPY+BIL, B5/proxy needs SPY+rate releases, allocation needs SPY+SSO. Explicitly record missing events, vintages and unverifiable intervals; a documented blocker completes this audit, not the data gate.
- [x] **Done:** If a required free source fails, record its exact gap and research a named paid alternative, coverage, licensing and price without purchasing. Update the feasibility audit and tracking; verify linked files and run relevant targeted document checks.

The [historical source audit](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern) completes the inventory. All three data gates remain blocked.

## Task 2: Specify prospective provider and capture contract

- [ ] **Waiting:** Select candidate free provider schemas and state which timestamp is decision availability, which value is raw exchange price, and how publication or observed time is evidenced. Pin a verified 273-close SPY warm-up before any B5 registration; a prospective pilot supplies inputs only. (Option A / Option A-B5 selected; authenticated Option A-B5 capture and 273-close SPY warm-up verification await owner approval.)
- [x] **Done:** Add synthetic tests for a claim or revision exactly at the cutoff, a later conflicting revision excluded from the earlier decision, missing action coverage, price fields labeled adjusted, and a missing payable date. Preserve the existing full-ledger pin and run `scripts/run_tests.sh tests/lab/test_etf_capture.py`.
- [ ] **Waiting:** Document the ingestion, timestamp and coverage checklist and actual blockers. Do not ingest real files or deploy a collector without separate authorization. If only future observations can supply warm-up and the 2027 end becomes infeasible, present a revised schedule for owner decision. (`2026-12-09-b5-spy-bil-source-decision.md` and `2026-12-09-prospective-registration-proposal.md` record that meeting `2027-09-30` requires verifying Massive's historical two-year 273-close `SPY` prefix before registration.)

The [prospective contract](../../../research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md) records conditional calendar estimates. Tiingo's free Starter terms do not allow the proposed persistent capture; its paid plan has additional retention and reconciliation limits. Source semantics, decision-time availability and a 273-close warm-up are not yet verified. The new checks are synthetic, not an accounting adapter.

On 2026-12-05 an in-memory Tiingo API check returned complete calendar-matching price rows for the
requested historical windows and both 273-session SPY warm-ups. Those current responses were not
retained and do not establish past publication, revisions or complete action coverage. The owner
directed the technical assessment to continue despite the documented terms. The EOD rows contain
the known BIL and SSO split dates but no payable-date or tax-character fields. See the
[provider follow-up](../../../research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05).
Current SPY distributions match all 61 nonzero issuer rows within $0.000005 per share; BIL has
one extra Tiingo nonzero date and 12 amount differences beyond that tolerance. The comparison
uses current snapshots, not point-in-time vintages.

## Task 3: Specify and validate one accounting owner

- [x] **Done:** Write a versioned contract for one common research entry point: inputs, output events and fixed source pins; durable independent head/pending-request storage; chronological close/funding; lot identity; dividends, splits and tax characterization; supported opening history, losses, carries, refunds and wash scope. Preserve all unsupported cases as explicit stops.
- [x] **Done:** Before implementation, commit hand figures for the original January scenario with explicitly stated fictional issuer facts, day-30/day-31 replacement boundaries, mixed-term lots, taxable funding sale, insufficient cash and terminal liquidation. Keep the original issuer-unknown case unsupported and unchanged.
- [x] **Done:** Implement the smallest versioned path and targeted failing-first tests proving every case through the same public entry point, including atomic rollback, crash/retry, source-pin mismatch, delayed dividend classification and incomplete opening history. Do not move pinned historical files without verified move records.
- [x] **Done:** Run targeted tax-lot tests, `scripts/study.py check research/audits/b5-c8-accounting`, `scripts/verify_pins.py --summary`, and relevant import-boundary checks. Record tested code SHA, fixture inputs, outputs and remaining exclusions; obtain scoped independent review. Do not label real accounting accepted while provider and cross-study gates remain open.

Task 3 is Done for its scoped synthetic contract and selected v24 implementation. The [contract and hand cases](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-contract.md) preceded implementation. The durable caller and shared journal use an independently held head, and the selected-version cases passed targeted verification and scoped independent whole-path re-review at `52a5ded8`. This is not real accounting acceptance: verified provider inputs, source completeness, integration and excluded tax cases remain open.

The first shared owner handles attested synthetic opening lots and same-year pre-window fills, splits, gain-only tax funding, unqualified same-year distributions, fictional January ordinary and narrow RIC examples including later lot-level classification, raw-price daily values and fully liquidated final closes. Its versioned tax core is a provenance-pinned fork of the preserved historical source. A shared synthetic journal and caller replay supported owner operations and daily marks under an independently retained head. Version 2 pins expected entitlement terms and blocks conflicting registration, but completeness and raw-price semantics are caller assertions. Cross-year opening replay, verified event completeness, qualified post-entitlement splits, funding losses and general continuous trading across delayed RIC settlement remain unsupported. At that earlier revision, the limited slice did not complete Task 3.

Review corrections enforce earlier expected registrations, check settlement's as-of date and bind same-ID conflict stops to their original request for recovery. A follow-up handles reused IDs belonging to other commands and checks conflicting evidence before event order. Independent re-review remains required.

The durable shared path now exposes replayed audit events and checks the precommitted mixed-term, day-30/day-31 wash, funding-gain and insufficient-funding examples. Atomic terminal liquidation rolls back insolvency. A version 3 year-end close records gross value, accrued tax liability and after-tax value before January payment; a separate saved close mark blocks subsequent same-day economic actions. Versions 1 and 2 retain their prior gross-only marks. Terminal losses, real-input and unsupported-case gates remain open.

Version 4 synthetic daily marks also deduct accrued modeled liability and label unresolved character, pending washes and unsupported loss carries provisional. Earlier versions preserve their gross-only daily marks; verified source inputs and independent review remain open.

The v3 year-end replay fix preserves its original provisional rule; a pre-v4 tiny-wash journal and its separately retained head verify unchanged replay. Independent re-review remains required.

The [continuous RIC hand case](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-continuous-ric-hand-case.md) precommitted a conservative cash rule and expected values before implementation. Synthetic version 5 keeps unobserved cash nonspendable and permits trading with confirmed cash; it remains hypothetical and excludes qualified character, losses and funded RIC tax sales.

The second continuous RIC hand case now runs through the shared owner with later qualified classification and a gain-only tax-funded sale. Its synthetic after-tax value is $31.395; failed funding and unsupported qualification roll back. Source verification, loss handling, independent review and accounting acceptance remain open.

Version 7 stops and records reuse of the same source and receipt ID across entitlements regardless of revision. Versions 5 and 6 preserve earlier duplicate-credit replay behavior and are not comparison-ready.

Version 8 supports successive RIC classification adjustments only when earlier adjustments directly follow recorded RIC classifications. Durable tests cover two distributions, mixed-term lot identities, insolvency retry, incomplete openings and a wrong source pin. Execution costs on ordinary and terminal fills, post-terminal receivable settlement, distinct same-symbol same-day distributions and verified sources remain open. This slice is self-reviewed.

Targeted verification at `c97a1926` passed 97 shared accounting tests, 12 import-boundary and study-surface tests, and all 28 evidence pins. The accounting study layout passes after moving two support documents unchanged into `evidence/`. The [verification record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md) states the scope and exclusions; at that revision Task 3 remained Running.

## Task 4: Bind verified source records to accounting

The [C8 completion plan, Task 2](2026-12-09-c8-completion.md#task-2-build-and-test-the-verified-spysso-capture-to-accounting-bridge)
records the synthetic SPY/SSO implementation and dividend settlement fixes (C8 Option A pilot verified live).
The [B5 completion plan, Task 4](2026-12-09-b5-completion.md#task-4-generalize-capture-to-accounting-bridge--state-street-bil-parser)
records the two-cutoff (`09:00 ET` / `20:30 ET` + `price_decision_at` fallback) `SPY`/`BIL` bridge, `observed_per_share` preflight binding, and State Street `BIL` parser (`ec59fd90`). Authenticated Option A-B5 capture remains Waiting on owner approval.

- [x] **Done:** After Tasks 1–2 establish an actual provider schema, implement a source-specific typed adapter that resolves the pinned bar, action and coverage records at the stated cutoff and passes their identities to Task 3's owner. Preserve separately dated ex-date entitlement, payable cash and later classification evidence.
- [x] **Done:** Test incomplete intervals, a wrong instrument/date, missing payable date, duplicate action, adjusted price masquerading as raw, an eligible correction after a decision, and a corrupted future blob. Assert all required failures leave the journal and its retained head unchanged.
- [x] **Done:** Run the affected capture and accounting tests with the wrapper. Record the exact provider assumptions and independently review the bridge; do not claim provider completeness from synthetic tests.

## Task 5: Accounting acceptance

- [x] **Done:** For the exact shared code revision and verified offline inputs (`v25` C8 fixtures and `v26` B5 fixtures), independently reconcile precommitted full-path outputs and failures, including daily after-tax value versus separately settled terminal wealth. (Authenticated Option A-B5 real-input reconciliation remains Waiting on capture approval; `DTB3` proxy deferred.)
- [x] **Done:** Record the initial versioned blocked decision with the reviewed code revision, available input hashes, supported assumptions, tests, independent reviewer findings and named exclusions. A later acceptance requires a new decision after reconciliation. A blocked result leaves dependent comparisons unrun.

The [Task 5 v1 decision](../../../research/audits/b5-c8-accounting/evidence/2026-12-04-task-5-blocked-decision-v1.md) is **BLOCKED** for historical/real-input accounting acceptance. The separate
[C8 v25 decision](../../../research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md)
and [B5 v26 decision](../../../research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md)
accept the scoped SPY/SSO and SPY/BIL mechanics on pinned offline fixtures (`DTB3` deferred).

## Task 6: Allocation comparison

The [fixture report](../../../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md)
records the completed offline ladder, transition and stress checks. The
[proposal](../../../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md) sets out the prospective
SPY/SSO comparison. Verified historical execution opens are outside Option A.
Live capture verification, forward-driver readiness and owner registration approval remain open.

- [x] **Done:** Scaffold the SPY/SSO study and run the fresh-cash ladder and inherited-lot transition versus control on fictional prices. Document the costs, tax timing, fixed bands, execution assumptions and exposures relative to production 1.0x.
- [x] **Done:** Exercise the benchmark, funded taxes, opening lots and missing-input stops through the capped test runner. Pin the offline dates and raw JSON. The historical diagnostic remains blocked under Option A.
- [x] **Done:** Draft the timestamped prospective proposal with separate scoring and terminal accounting dates.
- [ ] **Waiting:** Verify the authorized Option A ledger and forward runner, complete independent review and obtain explicit registration approval. Complete the applicable one-run controls before scoring.


## Task 7: B5 comparison

- [x] **Done:** Freeze variance/lookback/calibration (`FrozenCalibrationPrefix`, 273 closes), fills, sale settlement, splits, costs (`5 bps + 5 bps`), tax (`0.37/0.20`, `v26`), and family count for the Option A-B5 `SPY`/`BIL` case (`DTB3` / ALFRED proxy explicitly deferred). Use the preselected `75/25 SPY/BIL` and `SPY buy-and-hold` comparators and define exposure mismatch (`descriptive_only` beyond `5 pp`) before scoring.
- [x] **Done:** Test lagged signals, prior-close quantities, causal pre-open freeze and gap shortfalls, next-open fills, reserve, split units, distributions (`observed_per_share` cross-year `ric` + `ric_in_year`), tax, weekend year-ends, and missing or late inputs through the `v26` accounting path (`135` B5 allocation tests + `712` targeted study tests).
- [ ] **Waiting:** Drafted the [B5 fixture report](../../../research/allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md) (`Case (h)` trailed `SPY` by `$147.18` pre-sale / `$84.64` settled, `descriptive_only = true`) and the [2027-09-30 proposal](../../../research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md). Authenticated Option A-B5 capture, opening-cash resolution (`$100,000` vs `$1,000`), Massive 273-close prefix verification, and prospective registration remain Waiting on owner approval.

## Task 8: Close evidence and follow-up

[C8 completion Task 5](2026-12-09-c8-completion.md#task-5-prospective-registration-package-repo-wide-gates-two-vendor-reviews--doc-reconciliation-task-8)
records the C8 SPY/SSO closeout, and
[B5 completion Task 7](2026-12-09-b5-completion.md#task-7-repo-wide-gates-tracking-doc-reconciliation--two-vendor-independent-review)
tracks the B5 closeout and two-vendor independent review.

On 2026-12-05 the owner authorized the local merge after a passing full test tier without the
two-vendor review, because cross-provider delegation was unavailable in this session. That
one-time exception does not establish real accounting acceptance or complete the research plan.

- [x] **Done:** Reconcile B5 figures to raw JSON artifacts, run study checks, `scripts/verify_pins.py --summary`, `candidate_contents.py --check`, and targeted/full tests, preserving `2027-09-30` scoring and `2028-06-30` terminal-settlement bounds.
- [ ] **Planned:** After Task 6, decide whether a separate A24 brief is justified without changing its historical NO-GO or automatically promoting B13. Record the decision and reasons.
- [x] **Done:** Obtained two independent vendor reviews (`codex/gpt-6.2-sol` and `claudeAgent/claude-sonnet-5-5`, including Fix Rounds 1–2) on `feat/b5-completion` and passed `scripts/run_tests.sh --full` (`6,298` core + `2,875` study tests at `a8bb2f6a`) before merge; reconciled roadmap, next steps, historical failures and owner decisions. No purchase, collection deployment, registration, push or merge is implied without explicit owner authorization.

Synthetic journal version 9 now supports explicit ordinary-fill and terminal-fill costs in the precommitted hand case, producing $136.20 terminal cash. Cost inputs are optional and caller-asserted; post-terminal receivables and independent review remain open.

Version 10 rejects costed executions whose gross or cash balance exceeds $10^15, or whose price or cash movement differs from the stated cost by more than $0.000000001. Version 9 preserves its original replay behavior and can lose costs to rounding; it is not comparison-ready. Independent review remains open.

Version 11 extends the execution-cost precision checks to annual and RIC tax-funding sales. Version 10 retains its earlier funding behavior and is not comparison-ready; independent review remains open.

Synthetic journal version 12 runs the precommitted same-year ordinary terminal-receivable case: a terminal sale seals trading, receipt and classification settle afterward, and modeled final cash is $105.20. RIC and cross-year post-terminal settlement, independent review and accounting acceptance remain open.

Synthetic journal v13 records an atomic provisional after-tax mark immediately after terminal sale. The precommitted example reports $110 gross, $2.40 modeled liability and $107.60 provisional value; later settlement yields $105.20 final cash. Independent review and accounting acceptance remain open.

Synthetic journal v14 records a fully settled terminal scoring mark atomically after sale, costs and tax payment; the precommitted case gives $136.20 with no remaining liability. Review and accounting acceptance remain open.

Version 15 preserves the terminal scoring mark across a read-only audit and reopen; earlier versions keep their recorded replay behavior. Independent review remains open.

Version 16 retains the original scoring-day mark separately through later receipt, classification and final settlement; the final cash result and later close mark remain separate. Independent review remains open.

Synthetic journal v17 runs the precommitted cross-year RIC terminal-sale case: the December 15 scoring mark remains $107.60 provisional, and January receipt and later classification lead to $105.20 final cash. Trading remains sealed. Independent review, verified inputs and accounting acceptance remain open.

The conservative-version guard now rejects legacy RIC settlement in v17 as intended. A v17 journal that previously recorded the unsupported bypass will fail replay; its bytes are not migrated. Versions 1–16 retain their prior guard behavior. Review remains open.

Synthetic journal v18 supports the precommitted two-distribution same-ex-date case with unique source-qualified asserted economic IDs and rejects duplicate IDs across revisions. The example yields $99.88 final cash. The source labels and completeness remain unverified; independent review and accounting acceptance remain open.

At exact code revision `2b91b824`, the targeted shared accounting suite passed 117 tests, the import-boundary/surface checks passed 12, the accounting study layout passed and all 28 evidence pins matched. The [verification record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md) lists scope and exclusions. At that revision a scoped whole-path audit and verified inputs remained open.

Synthetic journal v19 skips expected events strictly after a sealed terminal sale only when no lots remain; events on or before the sale still require registration. The precommitted zero-holding settlement case passes; independent review remains open.

Synthetic journal v20 runs an in-year RIC qualified dividend case using ex-date lot snapshots, a later issuer classification and an attested complete unhedged holding history. The precommitted result is $108.05 final cash; independent review and source verification remain open.

Synthetic journal v21 supports a provisional close for a paid late-year in-year RIC dividend, followed by separately dated qualification and an incremental prior-year tax payment. The precommitted case yields $108.05 final cash; review, wash handling and accounting acceptance remain open.

Synthetic v22 rejects qualified classification when a post-entitlement wash adjustment changes an entitled lot. V21 now also rejects ordinary classification after assessment and revision dates at or before a saved mark. Previously accepted v21 bypass journals fail closed on replay; bytes are not migrated. Independent review and authoritative wash treatment remain open.

Synthetic v23 runs the precommitted terminal-sale case with a paid-December RIC distribution classified next year. Its original $110 provisional scoring mark stays separate from $108.05 final cash; trading remains sealed. Independent review and accounting acceptance remain open.

At exact code revision `ae875717`, the targeted shared accounting suite passed 125 tests, import-boundary/surface checks passed 12, the accounting study layout passed and all 28 evidence pins matched. The [verification record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md) records exclusions. At that revision a scoped whole-path audit and verified inputs remained open.

Synthetic v24 composes successive January and in-year RIC classifications with earlier funded years and applies the effective revision date to saved-mark chronology. The precommitted case gives $323.70 final cash; independent whole-path review was pending at that revision; accounting acceptance remains open.

The selected v24 journal now runs the precommitted fictional January, pre-window replacement, day-30/day-31 wash, mixed-term, funding gain and shortfall, insolvency, costed terminal and delayed RIC scenarios through the durable public caller. Full-path independent audit and verified input gates remain open.

The selected-v24 [coverage matrix](../../../research/audits/b5-c8-accounting/evidence/2026-12-04-v24-coverage-matrix.md) maps the precommitted cases to durable public-path tests at `220b58be`. Targeted accounting checks passed 145 tests, import checks 12, study layout and 28 evidence pins; whole-path review was pending at that revision; verified inputs remain open.

The January and funding cases now assert tax-year allocation and dated event ordering, not only final balances. Independent whole-path re-review was pending at that revision.

Task 3 synthetic completion disposition: at `52a5ded8`, the lead reran the seven-path capped wrapper and observed 145 passing tests. The scoped independent whole-path re-review passed the requested synthetic coverage after the tax-year and event-order assertions were strengthened. [Verification and limitations](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md). Tasks 4–8 and real accounting acceptance remain blocked on their stated gates.
