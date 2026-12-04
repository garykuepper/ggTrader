# B5 and C8 Full Triage and Testing Implementation Plan

2026-12-03: The owner approved the [blocker-resolution design](../specs/2026-12-03-b5-c8-blocker-resolution-design.md); its [implementation plan](2026-12-03-b5-c8-blocker-resolution.md) awaits review. Registration and scoring remain blocked.


2026-12-03: The synthetic ETF coverage reader rejects duplicate event IDs in a claim and tests source-specific claim selection and blob integrity after ledger verification. Verified provider completeness and historical availability remain open; registration stays blocked.


2026-12-03 verification: The full local test tier passed at `7ea33415` using the worktree-local editable interpreter and the shared 4 GiB/no-swap runner. The study tier reported 2,621 passed; the core tier passed with documented skips and expected failures. This verifies tests, not real data coverage, accounting acceptance or a forward result.


2026-12-03 Task 2 test maintenance. The tax-lot study now loads shared fixtures and its spawned journal worker by importable module name in the full tier. The pinned v8 journal replay locates its evidence through the shared repository-root helper. The importlib study run passed 381 tests. Accounting acceptance and independent review remain open. Self-reviewed.

2026-12-03: Synthetic split sizing now checks action timing at the low-level entry point, and a split order requires matching confirmation at the open. These remain caller assertions; verified action sources and ledger integration are open.


2026-12-03: The synthetic signal-to-open path now requires an event timestamp as well as availability: the declared close and open must match their respective session events. This is caller-asserted fixture evidence; real source identity and coverage remain open.


2026-12-03: The synthetic B5 signal validates session ordering across the supplied calendar and return suffix, while ignoring future return values and availability times. Malformed or out-of-order session identities fail closed. Real calendar and source validation remain open.


2026-12-03: The synthetic B5 opening checker accepts its bounded exact cash result on a subsequent call; values outside its explicit cash bounds fail closed. Full ledger integration and registration remain open.


2026-12-03 Task 2 evidence layout: the supporting cases and byte-preserved journal artifacts now live in the audit evidence folder. The study card records provenance for the v7 through v9 artifacts. Task 2 remains open. [Audit evidence guide](../../../research/audits/b5-c8-accounting/README.md).

2026-12-03 source follow-up: The issuer documents a 1-for-2 BIL reverse split effective 2017-11-30. The saved A23 BIL close matches the post-split equivalent rather than the contemporaneous pre-split price, so it is not proven usable as an as-traded execution price. Complete point-in-time action and raw-price coverage remains unverified; registration stays blocked. See the ETF feasibility audit.


2026-12-03: Synthetic manifest v9 completed a fractional wash, a zero-tax December 31 close and a January 2 receipt. From November 1, 2024 through January 2, 2025, the $1 distribution resulted in $0.24 paid for 2024 and $0.86 cash. The pinned v8 journal still replays. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Fractional wash results](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-9-fractional-wash-journal-results).

2026-12-03: Synthetic manifest v8 ran a pre-window replacement wash, a tax-funded January sale, the January dividend receipt and terminal liquidation in one owned journal. From November 1, 2024 through December 31, 2025, it finished with $398.70 cash, $36.30 tax paid and zero basis. A funding shortfall preserved the prior journal and head. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Hand cases and results](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-8-journal-results).

2026-12-03: Synthetic manifest v7 used one owned journal for January RIC dividend settlement, the same-day sale and year-end liquidation of open short- and long-term lots. From November 1, 2024 through December 31, 2025, it finished with $326.10 cash, $31.50 in 2025 tax and zero basis. An insolvent close preserved the journal and its head; the solvent retry finished with $402.10 cash. Version 7 lacked wash and tax-funded sale coverage. Task 2 remains open pending source verification and independent review. Self-reviewed. [Synthetic cases and results](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-7-journal-results).

2026-12-03: The synthetic version 6 journal rejects a separate receipt-year close that would strand terminal liquidation. A focused test checks the tax adjustment and payment dates and order. Earlier version 6 journals that recorded the now-rejected close need the reader pinned to `45d6c8d7` for inspection; preserve their bytes. Accounting acceptance remains open.


2026-12-03 January journal check. Synthetic manifest v6 settled a $10 nonqualified RIC dividend on January 2 before the same-day owned sale. It revised 2024 tax to $2.40, assessed $12 for 2025, and closed the flat book with $145.60 cash and zero basis. The original January case lacked issuer evidence and its continuation remains unexecuted. Task 2 remains open pending verified sources, broader coverage and independent review. This check was self-reviewed. [Hand calculation and scope](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md).

2026-12-03: Earlier synthetic version 5 journals can fail replay under corrected rules because their known date predates declaration, a close assessment precedes the receipt cutoff, or floating-point allocation changes a saved snapshot. Preserve their bytes and audit them with the reader pinned to commit `95009ba1`; no migration or stable-format compatibility is claimed. A fixture created and read by the pre-fix reader verifies that an incompatible opening fails closed without changing its bytes; independent review remains open. Accounting acceptance remains blocked.


2026-12-03 qualified RIC review corrections: Version 5 now retains the receipt observation and issuer classification dates separately, dates the revision at the latest of those dates and the holding-window end, and requires manifest facts between declaration and ex-date. Its compound close rejects a December 31 assessment before the accepted receipt as-of date. Lot and entitlement shares must reconcile within 1e-12 absolute or relative tolerance; qualified and ordinary income share the same gross. Version 4 replay and its existing close guard are unchanged. Some version 5 journals written by the earlier prototype may fail replay if corrected arithmetic changes a recorded result; their bytes are not migrated. This is self-reviewed synthetic work; source verification, independent review and accounting acceptance remain open. No comparison is authorized.

2026-12-03: Synthetic manifest v5 records ex-date lot quantities and later partial sales, then applies separately dated issuer eligibility and lot-specific common-share holding periods after the 121-day window ends. The issuer fraction is not shareholder qualification. The path requires caller-attested complete, unhedged history and ordinary character; unknown character, unsupported history, refunds and prior amendments remain rejected. Trading is blocked from the earliest possible cash date through settlement. This is self-reviewed synthetic work, not accepted accounting; verified source completeness and independent review remain open. See the [hand cases and limits](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-qualified-ric-hand-cases.md).

2026-12-03: Additional RIC hand cases pinned acquisition and window-end boundaries and required explicit ordinary character and end-of-window risk evidence before testing.

2026-12-03: Synthetic qualified RIC holding-period and delayed-character hand cases were recorded before testing. Accounting acceptance remains open; no research comparison is authorized.

The legacy unbound-stop checks now use a synthetic journal generated by the pre-binding 59599859 reader and a separately recorded head, and verify byte preservation. Tampered-origin tests require the semantic origin error. The test corrections are self-reviewed; real caller pin durability, source verification and accounting acceptance remain open.

2026-12-03 independent-head implementation: the synthetic journal now requires a caller-retained head for creation, reads and transactions and returns the next head, including with a durable blocked outcome. Explicit uncertain retries accept only the matching immediate successor and re-sync the directory; bound receipt conflicts require the original caller ID. The caller must durably and independently retain and serialize the head and pending request. Versions 1, 2 and 4 keep their existing supported replay; version 3 remains rejected. Source authenticity, completeness, independent review and accounting acceptance remain open; this synthetic implementation is self-reviewed and is not authorized for comparisons.

Earlier dated entries describe the state at that time.

Earlier prerequisite: the journal rejects direct caller use of an internally generated bound conflict-stop ID; retries remain tied to the originating caller ID. At that point independent head verification and accounting acceptance remained open.

2026-12-03 Task 2 conflict-stop prerequisite: generated receipt-conflict stops now bind a versioned original caller ID, canonical command hash and predecessor, validated during replay. Unbound historical stops remain readable, but cannot establish a conflict retry; their bytes are not migrated. At that point the journal had no caller-held independent head; accounting acceptance and independent review remained open. This synthetic work is self-reviewed.


2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.


The synthetic RIC receipt comparison preserves exact integer input precision when applying the absolute tolerance, preventing a large integer mismatch from disappearing during float conversion. This correction is self-reviewed; independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement recheck: the synthetic journal uses manifest version 4, compares receipt amounts within an absolute $0.000000001 tolerance, and durably blocks canonical receipt conflicts with collision-safe transaction IDs. All version 3 journals fail closed pending independent evidence; their bytes are preserved. Versions 1 and 2 retain their existing limited behavior. This is self-reviewed synthetic work; source completeness, an independent external head, independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement review fixes: the synthetic journal rejects duplicate symbol/ex-date entitlements and any unpaid initial close; receipt evidence now requires a source-qualified identity and revision, matching observed amount and an as-of date covering payment and preceding evidence and fills. Conflicting receipt retries persist a replayable stop without repeating cash. Existing receipt commands without the new evidence cannot be replayed by this revised prototype; historical pinned evidence was not modified. Source completeness, independent external head, review and accounting acceptance remain open. Self-reviewed.


2026-12-03 Task 2: a study-local synthetic journal now records one nonqualified RIC entitlement from the owned ex-date lots, a January receipt with separately dated evidence, a prior-year tax revision and full payment, optionally with a costed owned-lot sale. Dated hand cases were committed first. Source completeness, external head verification, independent review and accounting acceptance remain open; this is not authorized for comparisons. Self-reviewed.


Earlier dated progress entries below describe the state at the time they were written.

2026-12-03 Task 2: dated synthetic journaled RIC hand figures were recorded before tests; integration and accounting acceptance remain open.


The synthetic journal accepts previously valid midnight-form opening dates when checking manifest overlap, without changing the stored opening or its hash. Command dates retain their stricter format. This compatibility fix is self-reviewed; source and accounting acceptance remain open.

2026-12-03 Task 2 manifest review fixes: opening replay rejects known events on or before the window start; ordinary dividend commands cannot use pinned event identities; conflicting registration facts persist a block even after a valid registration. Ex-date evidence availability, real source completeness, an independent external head, settlement and accounting acceptance remain unresolved. This is self-review; independent review remains open.

2026-12-03 Task 2: the synthetic journal now pins versioned known-event identities and an asserted earliest cash date, requires registration before ex-date actions, and persists a block on invalid registration or conflicting/early receipt. Settlement remains unsupported; there is no independent head pin or source-completeness proof. Integration and accounting acceptance remain open. Self-reviewed. See the [journal report](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2: synthetic dividend manifest guard cases were precommitted before execution; implementation and accounting acceptance remain open.


The synthetic journal refuses a symbolic-link lock path so another journal cannot replace the inode being locked. This is a self-reviewed local safeguard; independent head verification, RIC integration and accounting acceptance remain open.

2026-12-03 journal review fixes: reject journal names ending in `.lock`, duplicate JSON keys, non-integer versions and noncanonical command dates on apply and replay. The synthetic remaining share was verified by a subsequent sale of one share with $40 basis. Empty manifests only; an independent external head, source completeness and RIC support are not implemented. Accounting acceptance and independent reviews remain open. See the [journal report](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 partial journal core: a study-local synthetic journal replays an opening, interest, buys and sales with a stable lock, transaction retry IDs and synced atomic writes. It accepts only an empty synthetic event manifest; RIC timing, blocked-event persistence, receipt and full accounting remain unimplemented. This is self-reviewed, not accepted for comparisons. See the [slice report](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 integration attempt: the requested durable, single-writer RIC comparison path is **not implemented**. The [implementation contract](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-ric-integration-contract.md) maps the existing interfaces and a proposed journal, replay, chronology and atomic revision path. Accounting acceptance remains blocked; no new accounting result or independent review is claimed.


The isolated RIC revision prototype now requires explicit funding-sale proceeds and gain when a sale date is supplied; an explicitly zero gain remains valid. This self-reviewed correction does not integrate the model or establish accounting acceptance.

2026-12-03 Task 2: an isolated flat-rate synthetic RIC revision now stages an evidenced January receipt, prior-year ordinary-income assessment revision and full funding. The precommitted $10 receipt yields $2.40 tax and $7.60 cash; with a $5 later sale it yields $12.60 cash and a $2 next-year gain. This is not integrated into the comparison facade or accepted for comparison. Its single-rate model excludes loss history, refund, real source verification and durable replay; independent review remains open. The original January 2 $14.40/$145.60 example lacks the required RIC facts and was not executed. Self-reviewed.


2026-12-03 Task 2: prospective synthetic RIC recognition and assessment-revision cases are recorded before implementation; integration and accounting acceptance remain open.


Owner decision 2026-12-03: use 2027-09-30 as the proposed forward end for both B5 and the allocation comparison. Registration must still be separately approved and must pin a prospective start, end and timestamp after data and accounting gates pass; the date does not authorize scoring or extension.

2026-12-03 B5 triage specifies a proposed 273-close calibration anchor, whole-share next-open fills, monthly 75/25 comparators in separate cash cases, and a 5-basis-point proxy-transfer sensitivity. Five considered constructions are recorded. Task 4 remains open pending data coverage, execution feasibility, accounting acceptance and owner acceptance of the material assumptions. Separate registration remains blocked.

2026-12-03: The B5 synthetic bill-rate prototype now uses an evidenced Eastern release date from the following calendar midnight. Exact timestamps still require release strictly before the cutoff. Synthetic tests cover a holiday weekend, source revision identity, and same-day revisions whose order cannot be established. Task 4 remains open pending release evidence, source coverage, integration and accounting acceptance. Self-reviewed.

2026-12-03: B5 proxy review fixes isolate each day from later invalid or conflicting quotes, compare release instants in UTC and reject nonfinite accrual results, boolean numeric inputs and blank revision IDs. Source completeness and accounting acceptance remain unverified; Task 4 remains open. Self-reviewed.

2026-12-03: A study-local synthetic bill-rate calculation now covers midnight selection, elapsed-time accrual and year splits against precommitted examples. It does not establish source completeness or accepted accounting; Task 4 remains open and no scoring or registration is authorized. Self-reviewed.

B5 proxy review: the proposed factor is selected strictly before Eastern midnight and held for that calendar day; intraday transfers accrue by elapsed fraction. At that point a preliminary candidate ledger recorded the two historic rules and two selected cash cases. The later triage note records the proposed family size, execution timing and proxy friction. This clarification is self-reviewed.

Owner decision 2026-12-03: investigate BIL and a Treasury-bill rate proxy as separate B5 research cases, and show both studies’ drawdown and after-tax return trade-offs without a numerical pass bar. The proxy needs an explicit yield-to-return convention, availability timing and tax treatment. These choices do not approve registration, trades or an allocation change.

2026-12-03 ETF source follow-up: an OCC notice independently matches the issuer's 2025 SSO 2-for-1 split; Alpha Vantage documents as-traded daily bars but reserves full history for premium access. This single-event check does not establish completeness, historic availability or free diagnostic-window price coverage. SPY, SSO and provisional BIL remain blocked; see the [evidence and hashes](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#independent-event-and-raw-price-follow-up-2026-12-03). This follow-up is self-reviewed.

2026-12-03 RIC gate review: **Task 2 remains open; do not use this prototype for comparisons.** A caught failed registration can leave actions available, the stop is not persisted in the event chain, caller-supplied payment observations have no verified source or revision, and concurrent registration and staged actions can race. A durable, single-writer event store and replay contract and source-bound, point-in-time corporate-action coverage are acceptance blockers; an in-memory hash marker cannot establish either persistence or completeness. No fix or acceptance is claimed.

2026-12-03 RIC comparison gate: a caller can register a synthetic, unclassified year-end RIC/REIT entitlement on the comparison facade. The gate reports the separately asserted payment date and evidence date without booking cash or tax and blocks further economic actions, including annual close and funding. It has no release or persistence mechanism; callers can omit an entitlement, and input labels are not verified. No qualified or unqualified classification is accepted. This is self-reviewed, not accounting acceptance; verified complete inputs, issuer character, point-in-time recognition, atomic funding and independent review remain blockers. See [precommitted cases](../../../research/paper-system/tax-lots/2026-12-03-ric-comparison-gate-cases.md).

The precommitted synthetic checks now identify mixed-term sale lots, tie the pre-window wash adjustment to its purchase, verify funding event order, and retry terminal liquidation after insolvency. The January example tests rejection only; its full continuation remains unsupported. These assertion corrections are self-reviewed; accounting acceptance remains open.

The synthetic comparison facade also rejects splits that overflow an unmatched wash-sale quantity, even when no shares remain. The failed action rolls back. This focused correction is self-reviewed; accounting acceptance and verified inputs remain open.

2026-12-03 facade review corrections: the synthetic comparison facade rejects legacy funding dividend credits, closed-year wash adjustments even when tax and carry remain unchanged, and splits producing nonfinite staged holdings or wash quantities. Failed actions leave the ledger unchanged. Same-year wash identity and the terminal seal have stronger regression checks. The pinned historical books and results are unchanged. These checks are self-reviewed; accounting acceptance and independent review remain open.


2026-12-03 synthetic comparison boundary: a new study-local facade owns an attested same-year opening, stages economic actions, requires the annual close and full payment together, and rejects closed-year amendments. The separately committed hand cases matched, including $240 2024 tax, $120 of 2025 sale gains, $1,001.20 terminal cash and atomic insufficient-funding rollback. The historical APIs remain available for historical work; only the new facade is the proposed comparison interface. This is self-reviewed, not accounting acceptance: verified data, January RIC recognition, late classification, broader precommitted cases and independent reviews remain open. Private Python state is not a security boundary. No backtest or production activity occurred.


2026-12-03: Hand calculations for a narrower synthetic comparison boundary were recorded before execution; implementation and accounting acceptance remain open.


2026-12-03 review correction: A retried synthetic year-end assessment now rejects an existing close with the wrong date or followed by a same-day economic action. A cross-year wash replacement overflow test confirms rollback of the original assessment, lots, cash, events and action date. The 203 study-local checks passed. This is self-reviewed; accounting acceptance and the existing blockers remain open.

The study-local synthetic OpeningBook now requires correctly dated prior-year assessments before public economic actions, rejects actions after the same-day close, and rejects midyear or skipped closes. Funding still stages its specified actions and payment atomically; ordinary actions do not force callers to use that operation. The checks are self-reviewed, and accounting acceptance remains blocked by unverified input completeness and provenance, dividend tax treatment, precommitted calculations and independent review. No historical tax-lot code or results changed.


A review of the proposed unified accounting boundary found a test-contract conflict: existing study tests require same-day sales, dividends and splits after a year-end assessment, and another requires a midyear assessment. The requested boundary must reject those calls. Four focused cases passed with the current behavior; preserving those tests unchanged prevents a compatible fix to this public interface. No accounting code was changed; the direct-action bypass and accounting acceptance remain open. This finding is self-reviewed.

The synthetic receivable interface now requires each earlier modeled year to have an assessment dated December 31 before recording an entitlement or payment. A focused regression first failed because a 2025 entitlement was accepted without a 2024 close; after the guard, 84 targeted receivable, integrated accounting and funding checks passed. Rejected actions leave the ledger unchanged. This guard does not cover ordinary trades or prove that an assessment followed every same-day action. Source records, dividend qualification, January recognition, complete opening history, comprehensive chronology and independent review remain unresolved; accounting acceptance remains blocked. This is self-reviewed synthetic work.

The isolated synthetic RIC/REIT timeline requires a separate caller-asserted payment evidence availability date. Before that date, payment and recognition remain unknown, even for an eventual February payment; an unsupported payment fails when evidence becomes available. Cash is dated to payment and recognition becomes known on the evidence date. Missing payment evidence stays pending; the zero cash output then means no confirmed cash, not proof of nonpayment. An evidence date without payment or before payment is invalid. Other supplied facts are assumed available by the ex-date, and the evidence is not verified. The calculation is not integrated with the ledger; existing January guards and accounting acceptance blockers remain. This change is self-reviewed.

Task 2 synthetic RIC/REIT timeline: hand-calculated examples were committed before tests and execution. An isolated, synthetic calculation separates entitlement, confirmed recognition on December 31 and actual January cash payment. It accepts only unclassified distributions and caller-asserted evidence; it is not connected to the ledger. The existing January guards stay in place. Accounting acceptance, verified facts, classification, lot-level holding periods and amendments remain open. This work is self-reviewed, not independently reviewed. See [the examples](../../../research/paper-system/tax-lots/2026-12-03-synthetic-ric-dividend-timeline.md).

The synthetic accounting interface now rejects all January dividend payments, including direct and funding credits, until issuer, declaration, record-date and payment facts can establish the proper tax year. This conservative guard also rejects some valid January payments. Investor holding-period qualification and verified source provenance remain open; accounting acceptance remains blocked. This correction is self-reviewed.

The study-local receivable path now rejects every payment scheduled in January after the ex-date year, because issuer, declaration, record and actual payment facts are unavailable; this conservative guard also rejects cases that would not qualify for the IRS rule. Earlier January funding examples remain historical and do not establish correct tax-year treatment. Separating tax year from cash payment and supporting delayed, lot-level holding-period qualification remain accounting acceptance blockers. Caller character is an unverified synthetic assertion; direct dividend credits can bypass this guard. This change is self-reviewed.

The synthetic path rejects unknown source labels, rejects mixing legacy dividend credits with receivable-based credits across the book, and checks finite tax aggregates after each replayed assessment. A staged close regression verifies rollback of a new assessment, dividend receipt and sale. Source identity and raw prices remain caller assertions; accounting acceptance remains blocked. These corrections are self-reviewed.

The study-local synthetic close now handles a previously assessed year and dated outstanding receivables alongside funding sales and payment, atomically. In the precommitted example a $24 assessment, $1 dividend and $100 sale leave $77 cash, with $0.15 dividend tax in 2025. A later receivable remains unpaid; explicitly unknown sources and ambiguous same-day ordering fail closed. The source label remains a caller assertion, not verified provenance. Targeted tests passed; this is self-reviewed and does not establish accounting acceptance. Direct-action bypasses, verified data, and independent review remain open. No production or broker action occurred.

Review corrections require payment of a dividend due in the assessed year before year-end assessment; reject renames with outstanding receivables and nonfinite replay aggregates, reject duplicate symbol/ex-date entitlements and same-day split/dividend ordering, and reject nonfinite annual tax aggregates atomically. Opening history now requires an explicit attestation that no pre-window dividends remain unpaid. The synthetic funding close now stages caller-labeled receivable payments in date order with funding sales and the tax payment; later receivables remain unpaid, and ambiguous same-day ordering fails closed. Source and raw-price labels are caller assertions, not bound to verified records, and duplicate detection cannot establish source completeness or distinguish multiple legitimate distributions on one ex-date. Actual dated corporate-action and price provenance, pre-window receivable support, broader funding integration, direct-action bypasses and independent review remain blockers for accounting acceptance and allocation comparisons. These changes are self-reviewed; no strategy run or production action occurred.


> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fully triage B5 and C8, prepare reliable allocation and overlay comparisons, and execute defensible tests where their data and registration gates can be met.

**Architecture:** Two independent research lanes prepare B5 and an accounting/ETF-data foundation in parallel. The accounting and data acceptance records gate the 30% versus 15% SSO comparison; A24 follows only if it survives triage. Historical reconstructions and newly registered forward scoring are separate outputs.

**Tech stack:** Existing Python 3.12 research tools, `ggTrader`, Markdown, `scripts/study.py`, `scripts/run_tests.sh` and the research library.

**Spec:** [Approved design](../specs/2026-12-03-b5-c8-full-triage-testing-design.md).

## Global constraints

- Read the spec, `AGENTS.md`, `docs/next_steps.md`, roadmap, roster and backlog before work. Resolve current main against investigation commit `da673921`; preserve concurrent work.
- Paper trader and cron stay stopped. Send no orders to Alpaca paper or live; do not change production state or deploy.
- Preserve all historical verdicts, including A24 NO-GO. No new test changes an allocation or queues a rule automatically.
- Use point-in-time inputs; save raw provenance-bearing JSON. Pin both dates, identical-date SPY comparisons, costs, taxes, failed checks and halts. Label leverage above production 1.0x.
- Previously examined history is diagnostic. Call other history untouched only with documented evidence. Forward sessions count only if they begin after the committed registration timestamp; fix both dates before scoring.
- Use free data; consult `gg-library` under Trading and Mathematics-Statistics for relevant fundamentals and record locators and coverage gaps.
- Separate owner approval of this design from any approval required for a forward registration. Do not read or disclose private account data to delegates or commit it.
- Use `scripts/run_tests.sh`, never bare pytest. One heavy job at a time, shared lock and caps; never use the real `.env`. Targeted tests for builders; full tier before merge. Two independent vendors review before merge.
- Update the current plan, roadmap, phase plan, next steps and changelog together when a step, decision or result changes; respect checkboxes and status words. No merge or push is authorized by this plan.

## Review focus

- A first-January trade must not enter the previous year's tax calculation; test the year boundary in Task 2.
- Existing lots must preserve acquisition dates, basis and pre-window wash context; test mixed-term seeds in Task 2.
- Missing ETF distributions or a split must stop scoring rather than silently imply zero; test in Task 3.
- A fill price unavailable when quantities are chosen must not influence the order; test signal and sizing timestamps in Tasks 3 and 5.
- An exposure-matched benchmark chosen after seeing scored returns is descriptive only; verify freeze-time provenance in Tasks 5 and 7.

## Files and ownership

- Read: `research/audits/b5-c8-triage/2026-12-02-{b5,c8}-evidence.md`, `2026-12-02-b5-c8-investigation.md`, `research/TEMPLATE-brief.md`, `docs/phases/{fast-screen,fresh-test}.md`, and `research/programme/window-use-ledger.md`.
- Accounting candidate: `research/paper-system/tax-lots/code/tax_lots.py`; historical baseline: `src/ggTrader/lab/a23_rebalance.py` and `research/allocation/_lib/a23_backtest.py`. If cross-category shared domain code is needed, propose `src/ggTrader/lab/tax_lots.py`, with move record and parity checks; do not silently change historical `Book`.
- Create study homes using `scripts/study.py new` and the first matching placement rule in `research/README.md`: shared accounting reliability under `research/audits/`; ETF allocation and B5 studies under `research/allocation/`. Put each brief, driver, raw JSON and report in its own study home. Exact slugs are fixed by Tasks 2, 4 and 5.
- Coordinate shared writes to `docs/roadmap.md`, `docs/next_steps.md`, affected phase plans, `docs/changelog.md`, candidate pages and `research/WEB_RESEARCH_CANDIDATES.md` through the lead.

## Dependencies and parallelism

Task 1 establishes the shared base. Tasks 2, 3 and 4 may proceed in parallel with separate files and no simultaneous Git index/commit operations. Task 5 needs Tasks 2 and 3; Task 6 needs Tasks 3 and 4, plus accounting acceptance if its selected taxable simulation uses that engine. Task 7 needs Task 5 and a separate A24 triage decision. Task 8 consolidates all evidence. Serialize tests and heavy drivers with the prescribed wrappers and shared lock.

## Task 1: Pin evidence and establish tracking

**Files:** Create `research/audits/b5-c8-programme/README.md` as a documentary audit home; update the roadmap, next steps and this plan together.

- [x] Verify the investigation commit and all links against the current checkout; record the base SHA, concurrent changes and which prior results are diagnostic.
- [x] Map workstreams to existing roadmap and phase rules, including the separate milestone if the phase tables do not fit. Record the two lanes as running and define the checklist without changing a completed historical plan.
- [x] Review the current forward registration template and phase rules; identify any conflict before relying on the template. Count all jointly considered variants in each study's family size, including B5 inverse-volatility if considered. Do not revive retired gates.
- [x] Commit the audit index and synchronized tracking updates; verify relative links and run targeted phase-format tests via `scripts/run_tests.sh tests/test_phase_format.py tests/test_phase_checkboxes.py`.

**Done when:** The base, ownership, phase mapping and review obligations are recorded and both lanes can start independently.

## Task 2: Accept a specific accounting path

2026-12-03 Task 2. From November 1, 2024 through December 31, 2025, the separate synthetic ordinary January fixture matched the owned journal with $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. The original January case still lacks issuer and recognition evidence. Task 2 remains open. Self-reviewed. [Evidence record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v3.md).

2026-12-03 Task 2: Synthetic manifest v10 netted mixed-term terminal losses through the owned journal. From November 1, 2024 through December 31, 2025, it closed with $230.40 cash, $9.60 total tax paid and zero basis. A recent same-symbol purchase preserved the prior journal and head. The v10 funding and insolvency cases also passed. Task 2 remains open pending verified sources, durable caller state and independent review. Self-reviewed. [Evidence record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v2.md).

2026-12-03 Task 2: Prospective hand calculations cover a terminal netting case and rollback when the loss symbol has a purchase within 30 days. Accounting acceptance remains open. [Prospective cases](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-terminal-loss-hand-cases.md).

2026-12-03 Task 2: the versioned evidence record accepts arithmetic for the specified synthetic fixtures. Both v9 fractional journals replayed against fixed heads and matched a separate decimal calculation. The original January continuation remains unexecuted. Task 2 stays open pending broader supported cases, verified sources, durable caller state and two independent reviews. Self-reviewed. [Evidence record](../../../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v1.md).

2026-12-03: Five separately precommitted synthetic full-path checks passed through the comparison facade: mixed-term terminal $280.50; pre-window wash terminal $187.60; funding-sale terminal $202.60; insolvent terminal rollback; and January dividend rejection before the sale. The January continuation remains untested and unsupported. The accounting path is not accepted; verified inputs, dividend treatment, broader coverage and independent reviews remain open. See the [audit](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting.md).

**Files:** Audit home `research/audits/b5-c8-accounting/`; proposed shared implementation `src/ggTrader/lab/tax_lots.py` only if cross-category use is actually needed; its tests and `research/CODEMOVED.csv` if moved.

- [x] Scaffold the audit with `scripts/study.py new audits b5-c8-accounting --kind <kind> --placement 3` using `--help` to choose the supported kind. Map historical `Book` and `TaxLotBook` interfaces, lot ordering, wash rules, yearly event order, income netting, payments, terminal liquidation and known defects.
- [x] Write and hand-calculate synthetic cases for a first-January sale and dividend, mixed-term seeded lots, a 30-day pre-window replacement, a tax-funded sale with its own gain, insufficient cash, and lot-term terminal liquidation. State exact chronological inputs, expected taxes, cash and remaining basis before execution.
- [ ] Use only isolated synthetic inputs to compare each case with the candidate accounting path; record outputs and discrepancies. For any code changes, add focused failing tests first, implement the smallest fix, then rerun those tests through `scripts/run_tests.sh`.
- [x] If sharing code across categories, choose the `src/ggTrader/lab/` home, preserve the historical `Book` and its parity behavior, record old/new paths and hashes, and verify import boundaries and study pins. Do not import another study's private code.
- [x] Write a versioned acceptance record naming the exact code SHA, supported assumptions, test outputs and unresolved gaps. An unresolved material discrepancy blocks dependent comparisons. Commit the audit and matching tracking changes.

**2026-12-03 progress:** Six synthetic checks matched; the [acceptance record](../../../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting.md) blocks acceptance pending an opening-lot path, tax funding and handling partial liquidation on insolvency. The experimental whole-share fixture now compares sale accounting, wash handling and a tax payment against the pinned book; full-path parity remains unaccepted. Task 2 remains open; no code was shared or moved. The conditional sharing step is complete because sharing was not needed. The examples and comparison were completed, but the calculation record was not established before execution, and the initial red test failed at collection rather than demonstrating an accounting defect; both steps were open at that point. The later prospective facade calculations fulfill the documentation step. The original January continuation remains unexecuted, so the comparison step stays open.

**2026-12-03 further progress:** A study-local experimental wrapper makes terminal liquidation transactional: it commits a copied book only when all sales, assessments and payments succeed. Full sales select exact lot quantities, avoiding fractional rounding residuals while still rejecting genuinely unsold holdings. Synthetic solvent and insolvent cases pass. The original pinned implementation and evidence remain unchanged. This is not an accepted comparison path; opening history, explicit lot policy, chronological closing, funded sales, parity and independent review remain outstanding. Cross-category use still requires a compliant shared home and preservation of the pinned source and evidence.

**2026-12-03 opening-history prototype:** A study-local importer seeds synthetic homogeneous lots with adjusted basis, acquisition and purchase dates and replacement-use status, then replays dated fills through the pinned book. It requires at least 30 days of history and explicit completeness and no-older-pending-wash attestations. Synthetic mixed-term and both backward and forward same-symbol wash fixtures pass. These attestations cannot prove completeness; prior income, tax assessments and loss carries are not imported. This is not acceptance; tax funding, year close, integration and independent reviews remain open.

**2026-12-03 opening-history review fixes:** The prototype now retains shared purchase identity across slices, requires explicit same-day purchase order, rejects ambiguous tied slices and malformed symbols, pins tax rates and guards dated caller actions from backdating. A synthetic direct-replay comparison and boundary checks pass. This is self-reviewed, not accounting acceptance; completeness, year closing, funding, integration and independent review remain open.

**2026-12-03 opening-history recheck:** Ambiguous unused slices and transferred holding dates fail closed; canonical Yahoo tickers, a composition-based guarded interface and read-only tax parameters close the reported public-interface bypasses. Private Python state is not a security boundary, the pinned tax book’s terminal liquidation remains non-atomic; the experimental OpeningBook stages and rolls back failed actions, though its fractional-lot behavior still needs integration, and acceptance and independent review remain open.

**2026-12-03 synthetic close and funding:** A study-local synthetic close-and-fund operation now closes December 31 before dated, caller-sized funding sales and a specified payment, committing all or none. It records costs and source lot identity; January gains are assessed in their actual year. The finite sale limit fails closed. Targeted examples passed, but direct book actions can bypass the operation, terminal liquidation is not integrated, and accounting acceptance and independent review remain open. See the [policy and hand calculations](../../../research/paper-system/tax-lots/2026-12-03-synthetic-year-close-policy.md). This is self-reviewed; no acceptance decision or step completion is claimed.

**2026-12-03 review corrections:** Review corrections reject a funding window that skips the next year-end and an assessment dated before December 31, allow only a $0.0000000001 absolute cash-roundoff shortfall, and reject nonfinite aggregates atomically. The $500 sale at 7% costs funds $465 in the synthetic check. This is self-reviewed; independent review, integration and accounting acceptance remain open.

**2026-12-03 focused recheck:** Every prior modeled year from the opening-history date must have a December 31 assessment. Tiny cash adjustments now have dated ledger events so recorded cash reconciles; shortages above the tolerance fail without mutation. These synthetic checks are self-reviewed; direct-action bypass, terminal integration, independent review and accounting acceptance remain open.

**2026-12-03 replay review fixes:** Cross-year opening replay now assesses each December 31 after that day’s fills and before the next year. It requires an explicit attestation of no prior loss carries, unpaid tax or earlier taxable activity in the starting year, and no omitted taxable activity during replay; nonzero prior history is not supported. The same attestation is required before a later assessment of a same-year import. A cash-roundoff event records the exact target balance, avoiding a second floating-point addition. These are synthetic, self-reviewed fixes; independent review, complete history, terminal integration and accounting acceptance remain open.

**2026-12-03 residual review fixes:** The synthetic close now rejects an existing December 31 assessment followed by a same-day economic action, using event order for every modeled year. Each buy records a dated version 1 `buy_cash_balance` event referencing the original buy; its `cash` is the authoritative resulting balance for reconciliation, not another transaction. The pinned book and historical results are unchanged. These fixes are self-reviewed; direct-action bypass, complete history, terminal integration, independent review and accounting acceptance remain open.

**2026-12-03 further replay review fixes:** Replay now requires a separate explicit attestation that no cash movements other than the recorded fills occurred during the history window, including tax payments, transfers, fees and income. Same-year imports without attested prior tax history reject reads of tax balances and loss carries. A versioned carry adjustment records each changed assessed-year carry even when tax dollars do not change. Cash-roundoff reconciliation treats target_cash as the authoritative balance. These synthetic fixes are self-reviewed; independent review, complete history, terminal integration and accounting acceptance remain open.

**2026-12-03 integrated synthetic prototype:** `OpeningBook` now exposes the existing atomic year-close/funding operation and uses exact-lot atomic terminal liquidation under its chronology and prior-tax-history guards. Precommitted examples and 89 targeted checks pass; the insolvency example executed the zero-price X/Y sales before, rather than after, the close, as recorded in the audit. Direct ordinary actions can still bypass the close operation. This is self-reviewed, not independent review or complete-path acceptance; attested inputs remain unverified and unsupported prior tax history fails closed. Task 2 and its checkboxes remain open.

**2026-12-03 integrated review fixes:** Terminal liquidation seals the book; staged caller-supplied dividends can precede funding sales in the atomic close. Same-day dividend/sale order and other intervening actions are unsupported. The insolvency test now follows the precommitted close-before-loss-sales order. Inputs remain unverified, direct actions still bypass the close operation, and acceptance and independent re-review remain open. These fixes are self-reviewed.

**2026-12-03 dividend receivable prototype:** The study-local synthetic dividend path records an evidenced ex-date entitlement and values the unpaid receivable with raw prices; payable-date income uses the original shares even after sales. Unknown or late character, overdue payments, adjusted prices and terminal liquidation with an unpaid receivable fail closed. The model assumes character is known by ex-date and taxes income in the payment year. These are self-reviewed synthetic checks, not accounting acceptance; evidence completeness, direct-action bypasses, broader funding integration, and independent review remain open. No strategy run or production use occurred.

## Task 3: Prove ETF, distribution and cash data

**Files:** `research/audits/b5-c8-programme/` data feasibility record; any capture code and tests in a separately scoped approved study or shared package.

- [x] Inventory free sources for SPY, SSO and the selected bill/cash instrument, including raw prices, splits, distributions, tax character and availability timestamps. The existing forward collector excludes ETFs and lacks these actions and yields; do not assume coverage.
- [x] Specify a separate append-only, checksummed capture with a fixed instrument list, observed-at time, source identifiers and immutable raw records. Do not modify the live database. Document a compliant read-only research path and what happens when a required record is missing.
- [x] Add isolated fixture tests for missing distribution, split handling, adjusted-price double counting and data timestamp after decision time. Prove quantity is determined without a future fill price. Run only the corresponding targeted wrapper tests.
- [x] Record whether a capture path is feasible and demonstrably complete for each instrument. If not, stop registration and name the missing source or implementation. Any database load, live collector deployment or external action has its own authorization and backup gate. Commit the evidence and tracking update.

**2026-12-03 result and review fixes:** The dated inventory and append-only file capture contract are documented in the [Task 3 report](../../../.superpowers/sdd/2026-12-03-b5-c8-full-triage-testing/task-3-implementation-report.md). Targeted fixtures prove that coverage events resolve to source-qualified pinned records, overlapping claims compare effective dates, distribution amounts and tax character, and split ratios, and effective dates filter wider evidence to the requested interval. Revision selection respects the decision cutoff and rejects same-time conflicts; invalid publication digests cannot establish availability; whole-share sizing uses one dated raw-price reference; and recovery survives interruption after atomic recovery-file publication but before ledger truncation. Existing fixtures continue to cover explicit no-action intervals, external ledger pins, split-boundary returns, adjusted-basis guards and blob corruption. The targeted capture suite passes 32 synthetic tests. SPY, SSO and provisional BIL remain blocked for registration because complete source coverage and historical point-in-time availability are unproven; BIL is not a frozen cash choice. No live capture or data source was accessed.

**2026-12-03 source verification:** Checked the downloaded State Street and ProShares issuer files against the Task 3 source inventory. SHA-256 and row/date coverage are recorded in the [ETF data feasibility report](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03). SPY (136 rows, 1993-03-19–2026-09-18) and BIL (234 rows, 2007-07-02–2026-12-01) distribution records are accessible; the current ProShares split snapshot contains four 2:1 SSO events through 2025-11-20, and its NAV snapshot runs 2006-06-19–2026-12-02. These mutable issuer files do not establish complete histories or historical first-publication times. SPY and BIL split coverage is unresolved; BIL remains provisional. Registration remains blocked. Files were downloaded under `/tmp/b5c8-task3/`; no capture-contract input, database, broker, production state or backtest was touched.

**2026-12-03 capture-to-accounting assessment:** No verified bridge was added: pinned bytes and action identities do not prove source semantics, payable dates, ex-date tax character, completeness, raw price basis or decision-time availability of coverage. The synthetic accounting API still accepts caller assertions. The [assessment](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#capture-to-accounting-assessment-2026-12-03) records the exact gaps and required failure cases. Registration and accounting acceptance remain blocked; this assessment is self-reviewed.

**2026-12-03 action coverage cutoff.** The reader requires an explicit timezone-aware decision timestamp and verifies the full external pin before parsing eligible claims or resolving their action records. A later record can neither supply evidence nor create a conflict for an earlier decision, and a corrupt future blob still fails verification. All 43 targeted synthetic tests passed. Verified source completeness and historical timing remain open, and registration remains blocked. Self-reviewed.

**2026-12-03 action coverage provenance.** The version 1 synthetic action-coverage read records the requested dates and UTC decision cutoff, the selected source-qualified coverage claim for every instrument and stream, and its in-interval action records. Empty action lists retain the claim pin. All 45 targeted tests passed. Provider completeness, historical availability, ETF registration and accounting acceptance remain open. Self-reviewed.

## Task 4: Complete B5 triage and freeze a candidate rule

2026-12-03 Task 4: The synthetic B5 split fixture matched forward and reverse split cases with whole-share entitlements. It preserves total lot basis and computes share ceilings from the split-adjusted close before the opening price is known. Fractional entitlements, unknown or cash-in-lieu dispositions, and conflicting or late action evidence stop the fixture. Task 4 remains open for verified sources, fractional settlement policy, accounting integration and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Split hand cases and results](../../../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-split-hand-cases.md).

2026-12-03 Task 4: The synthetic B5 signal set the SPY/BIL share ceilings at the prior close. The next open reduced the BIL fill to preserve the cash reserve. At that stage, the test rejected missing or late inputs and all splits; a later fixture supports explicitly evidenced whole-share splits. Task 4 remains open for verified source coverage, settlement, accounting and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Hand case and results](../../../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md).

2026-12-03 Task 4: A study-local B5 fixture matched the proposed inverse-variance calculation on synthetic dated returns. It checked the 252-estimate minimum, expanding median, 100% cap and 20:00 Eastern availability. Task 4 remains open for verified inputs, execution, accounting integration and acceptance. Registration and scoring remain blocked. Self-reviewed. [Signal hand cases and results](../../../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-hand-cases.md).

2026-12-03 Task 4: Synthetic SPY/BIL checks matched the dated order sizing, next-open sales and buy priority, cash reserve, and canceled quantities. The dated weight and sale-proceeds eligibility were supplied as fixture inputs. A review correction makes the synthetic reserve and fill calculation exact within explicit decimal and share bounds. The reserve boundary and buy prices and fees now have direct regression checks. Task 4 remains open pending verified inputs, settlement policy, split handling, accounting integration and owner acceptance. Self-reviewed. [Opening hand cases and results](../../../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-opening-hand-cases.md).

The [rate-proxy research proposal](../../../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md) records source, conversion, calendar accrual, tax and synthetic checks. The study-local 5-basis-point transfer calculation passed the precommitted synthetic checks for initial, tax-funding and terminal transfers. Release-vintage coverage, source completeness, execution, integration and accounting acceptance remain open. Task 4 stays open. Self-reviewed.

**Files:** `research/allocation/b5-volatility-overlay/` and the B5 candidate detail page.

- [x] Use `scripts/study.py new` with the supported kind and placement row 7. Check whether any pre-2026-09-23 input backup exists without modifying it; otherwise label new inputs reconstruction and keep the original input and exact scored dates unknown.
- [x] Verify original paper claims and limitations using source locators; classify all examined windows as diagnostic and audit any proposed fresh history. Record the default inverse-variance rule and any other variants considered before deciding which one survives.
- [ ] Write a proposed brief fixing variance, lookback, calibration, cap, rebalance cadence, SPY/bill instrument, signal and fill, all costs, distribution and tax assumptions. Propose a static SPY/bill comparator using only information available before scoring, and specify the exposure measure and tolerance before any scoring; Task 6 reports realized mismatch if a valid run occurs. State the owner-facing risk/return trade-off and unresolved decisions.
- [x] Update the candidate's dated triage annotation and generated backlog only after evidence is reconciled. If a rule or input cannot be specified, retain a blocker with its smallest next action; do not register a test. Commit the study and tracking updates.

**2026-12-03 progress:** A [proposed B5 brief](../../../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md) and [triage evidence](../../../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay.md) document the two considered variants and a proposed 75/25 comparator. Registration and scoring remain blocked by input coverage, accounting acceptance and owner decisions; realized exposure mismatch cannot be measured without a run. The original rows and scored endpoints remain unknown. Task 4 stays open because the proposed execution and tax assumptions still require verification and acceptance. Realized mismatch is a Task 6 result if a valid run occurs, not a Task 4 prerequisite.

## Task 5: Compare 30% and 15% SSO

**Files:** `research/allocation/sso-allocation-review/` brief, driver, tests, raw JSON and dated report.

- [ ] Require accepted accounting (Task 2) and a usable, point-in-time data path (Task 3). Scaffold the study with placement row 7. Write two separately labeled scenarios: equal fresh starting amounts, and an illustrative existing 70/30 book transitioning to 85/15 with explicit lots and tax-funding sales; retain a no-transition arm. Include SPY on identical dates.
- [ ] Freeze the incumbent 22–38% SSO band and proposed 85/15 band of 7–23% as research assumptions, fill and sizing conventions, initial holdings, costs, distributions, tax rates and timing, lot policy and terminal treatment. Document the advisory-helper versus annual-review wording mismatch without changing policy. Get the owner's needed decisions before registering.
- [ ] Add tests for the 70/30-to-85/15 transition, tax-funded sale, no-transition control and identical-date benchmark alignment; use synthetic fixtures and targeted `scripts/run_tests.sh` only.
- [ ] Run a pinned historical reconstruction only after the brief and provenance are saved; preserve old results and label the observed period used, assumptions and leverage. Save JSON next to the report and report any failed check or halt.
- [ ] After a qualifying fast screen, coverage verification and any required owner approval, commit a registration with timestamp/time zone, family size, both dates and fixed decision criteria. Apply applicable one-run controls. If the data path is not available, record blocked; never score prior sessions as forward.
- [ ] At the 2027-09-30 checkpoint report completed evidence and explicitly mark a short or calm forward period inconclusive for long-run or severe-drawdown claims. Commit evidence and tracking together.

## Task 6: Test B5 if it survives

**Files:** `research/allocation/b5-volatility-overlay/` brief, driver, tests, raw JSON and report.

- [ ] Require Tasks 3 and 4 and any accounting acceptance required by the selected implementation. Fix the calibration, static comparator and acceptable exposure mismatch before scoring. Count every jointly considered variant, including any dropped variant, and update the window-use record.
- [ ] Add synthetic tests for the lagged signal and executable fill, first trade costs, common post-warm-up dates, bill income, distributions, tax treatment and missing-input stop. Run the targeted wrapper tests.
- [ ] Run a labeled historical diagnostic with pinned data, dates and JSON; record actual scoring endpoints, costs, tax assumptions and realized exposure mismatch. Do not claim it reproduces lost rows or is a fresh holdout.
- [ ] Complete the applicable fast screen and registration process only if data coverage, rule and owner decisions are sufficient; otherwise report blocked. Score only registered future sessions on fixed dates and report same-date results, failed checks and uncertainty.
- [ ] Update B5's triage disposition only when evidence warrants it and preserve historical status and reports; regenerate the backlog if machine-readable fields change. Commit results and tracking together.

## Task 7: Decide and, if justified, test A24

**Files:** `research/allocation/` study home selected with placement row 7; A24 candidate page.

- [ ] After Task 5, assess whether A24 merits a separate frozen brief; preserve its old NO-GO and state why a new test is or is not justified. Do not promote B13 implicitly.
- [ ] If it proceeds, freeze an investable static comparator using earlier calibration data, exposure definition, allowed mismatch, fill timing and all cost/tax assumptions before scoring. An ex-post exposure match is explanatory only. Decompose timing, financing, costs, tax and off-state effects; count nearby variants considered.
- [ ] Use diagnostic history honestly and follow the same data, accounting, fast-screen, approval and registration gates. Report inability to match or missing fresh evidence as unresolved. Commit any report and synchronized tracking updates.

## Task 8: Synthesize and verify

**Files:** `research/audits/b5-c8-programme/` final index, candidate pages, roadmap, next steps and changelog.

**2026-12-03 progress.** The [interim evidence note](../../../research/audits/b5-c8-programme/2026-12-03-interim-evidence.md) reconciles the synthetic checks, failed fixture cases, ETF data gaps and historical comparison figures. Task 8 remains open pending the dependent comparisons, their registration decisions and independent review.

- [ ] For B5, C8 and each attempted comparison, state decision, evidence, exact dates, return and drawdown versus SPY, taxes/costs, limits, failed checks and next action. Distinguish tested, blocked and inconclusive; do not claim an incomplete forward period is complete.
- [ ] Verify all reported figures against raw artifacts and all relative links; run `scripts/study.py check` and `scripts/verify_pins.py` for applicable studies, plus `python3 scripts/candidate_contents.py --check` and targeted checks through the wrapper.
- [ ] Obtain two independent vendor reviews before merge; lead reads each diff and reruns appropriate checks. Run `scripts/run_tests.sh --full` before any merge. Preserve the original reports and freeze.
- [ ] Read roadmap and next steps and reconcile all statuses and owner decisions in the same commit. Hand the owner the concrete trade-offs and outstanding choices; no automatic allocation change, deployment or broker order.
