# B5 and C8 Triage Investigation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to carry out this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish what is known, what is missing and the next decision for B5 and C8 so the owner can complete their triage.

**Approach:** Investigate B5 as a risk overlay and C8 as a research method in parallel after a short shared setup. Once both lanes return, reconcile the findings and write the shared report, tracking pages and candidate updates sequentially; do not run a new strategy backtest or change a historical verdict.

**Tools:** Existing Markdown records, Python and the project’s read-only research tools; the database is queried read-only only after inspecting its schema.

**Design:** [Candidate audit design](../specs/2026-12-02-candidate-audit-design.md), especially its separate priority and disposition decisions. The owner specifically selected B5 and C8 for this follow-up.

## Global constraints

- The paper trader and cron remain stopped. Use dry-run only during the freeze, leave production paper state untouched, send no orders to Alpaca paper and never place live orders.
- This is an investigation and triage recommendation. Do not register a rule, run a new strategy backtest, queue a test, deploy or alter existing verdicts. A later test needs a separately frozen brief.
- Keep risk reduction eligible as a purpose. Describe the return, risk, cost and tax trade-offs rather than requiring every overlay to increase return.
- Use free data. For any evidence involving trading fundamentals, consult `gg-library` under `Trading` and `Mathematics-Statistics`, read relevant passages and retain source locators. Use the `research` workflow if online research is needed.
- Preserve all existing unfavorable, inconclusive and failed results. For each cited numerical result state both evaluation dates, comparison, costs, taxes and failed checks or halts where established; label missing information unknown. Higher-than-1.0 leverage is not deployed performance.
- Treat previously examined data as used; only sessions beginning after registration can count toward forward scoring. This investigation itself registers nothing.
- Keep the completed Phase 1 plan untouched. Update this plan and the roadmap, next steps, changelog and affected candidate pages when the work actually starts, changes or finishes, as project instructions require. Coordinate with any concurrent documentation work.
- Use `scripts/run_tests.sh` for tests, never bare pytest. Heavy work uses the shared lock and capped wrappers. Do not read the real `.env` in tests.
- Before merge, obtain two independent reviews from different vendors. The lead checks each slice and every figure reaching a report; self-review is not independent.

## Parallel execution and ownership

1. The lead completes Task 1's short setup, then starts Tasks 2 and 3 together. Each investigator performs the source inventory and checklist for their own item; neither waits for the other item's findings.
2. Give B5 and C8 separate investigators and separate evidence files named below. They may read the same sources, but each writes only their own evidence file. They do not edit shared tracking documents, candidate pages, the generated backlog, or the Git index, and do not commit concurrently.
3. Once both investigations finish, the lead checks each slice and reconciles them in Task 4. The lead alone updates shared documents and candidate pages, regenerates the table if needed, and serializes staging, commits and required tracking updates. Record progress and milestone status in the same commit as the associated work, as required by project instructions.
4. Run test wrappers and heavy jobs serially across both lanes and all worktrees; respect the shared lock and never bypass it. Investigators can continue independent reading while a job runs. No investigator touches production paper state or sends orders.
5. Check `agent-quota` and `~/docs/MODEL_STRATEGY.md` when dispatching. Use Terra or Luna for substantive investigation, DeepSeek Flash for bounded mechanical checks where suitable, and Sol plus a reviewer from another vendor for independent review. Do not send private account records to delegates. Astra or Argon require the owner's approval for each use. Confirm the chosen models and providers are actually available; do not silently substitute.

## Review focus

- A previously seen B5 window must not be described as fresh or as evidence of after-tax outperformance.
- A close-based signal cannot also receive that same close unless information and fill timing actually permit it.
- Cash yield, distributions, trading costs and taxes are distinct inputs; missing one must not be silently treated as zero.
- C8 is a method, not a trading signal. Its readiness to support a future brief is distinct from B5’s readiness for a test.
- An illustrative tax-lot hand calculation cannot establish that the entire engine, all tax rules or past leveraged results are validated.

## Files and responsibilities

- Read `research/candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md` and its linked 2026-09-23 script and output for B5.
- Read `research/candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md`, `research/paper-system/tax-lots/code/tax_lots.py`, its tests, `research/allocation/_lib/a23_backtest.py`, and the A23/A24 static-leverage report and raw JSON for C8.
- Read `research/programme/window-use-ledger.md`, `research/RESEARCH_SNAPSHOT.md`, `research/VERDICT_REGISTER.md`, `research/TEMPLATE-brief.md`, `docs/next_steps.md` and `docs/roadmap.md` before assigning recommendations.
- Create `research/audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md` for evidence, coverage, unresolved questions and recommendations. This is a documentary investigation, not a scored study. Follow the repository’s placement rules if the scope changes.
- The B5 investigator owns `research/audits/b5-c8-triage/2026-12-02-b5-evidence.md`; the C8 investigator owns `research/audits/b5-c8-triage/2026-12-02-c8-evidence.md`. Each records sources, locators, calculations, limitations and its own checklist there. The lead links and reconciles both files in the combined investigation.
- Update the two candidate detail pages with dated follow-up annotations and regenerate `research/WEB_RESEARCH_CANDIDATES.md` if their audit fields change. Preserve the original sections, historical status and results unless the owner authorizes a status decision.

## Progress 2026-12-02

**Done 2026-12-02.** The B5 and C8 investigations ran in parallel after shared setup. After both returned, the lead reconciled and wrote the shared report, tracking pages and candidate updates sequentially. See the [combined report](../../../research/audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md) and separate B5/C8 evidence. Unknown source rows, close adjustment and exposure matching are explicitly preserved as unresolved. No test or rule was registered. Two independent vendor reviews remain a separate pre-merge gate; this commit does not merge or push.

## Task 1: Establish the evidence and decision checklist

- [x] Read the shared roadmap, next steps, verdict roster, backlog and window-use ledger. Confirm the two lane assignments and the evidence-file ownership above; create the audit directory and record work starting in this plan and required tracking docs. Do not change the finished Phase 1 plan.
- [x] Give each investigator the same evidence standard: inventory their linked sources, prior local studies, variants and windows; record evaluation dates, costs, taxes, evidence type, source locators and unknowns. Each checks relevant `gg-library` passages, compares dates with the window-use ledger, and maintains an item-specific checklist with verified, unresolved or not-applicable outcomes and reasons. Investigations ran in parallel; the write-up was completed sequentially. Unavailable/missing source evidence is recorded as unresolved, not inferred.

**Done when:** Shared setup is recorded and both investigators can start independently. Their inventories and completed checklists are deliverables of Tasks 2 and 3, respectively.

## Task 2: Resolve B5 triage questions

**Parallel lane:** Start with Task 3 after Task 1. Write only the B5 evidence file; include the inventory and checklist described in Task 1. Check the original B5 paper and its cited counter-evidence, distinguishing verified findings from inference.

- [x] Trace the existing B5 script and saved output: variance definition, 21-day lookback, 252-observation calibration requirement, one-day lag, exposure cap, rebalance behavior, transaction-cost calculation, cash assumption and both reported evaluation windows. Record when the first usable calibration observation could have been known; if it cannot be established from the artifacts, say so.
- [x] Verify whether the saved output’s SPY close is adjusted for splits and distributions, using loader/code provenance and, if needed, read-only schema and narrowly scoped data checks. Record data source, venue, interval, coverage and evidence; do not infer the adjustment basis from the column name. Saved artifacts do not pin the original rows, so adjustment/coverage remain unknown.
- [x] Identify a feasible free cash or Treasury-bill return series and its availability on each decision date. Document distributions, execution timing, turnover, spreads and taxable-lot assumptions needed to compare B5 with buy-and-hold SPY on identical dates. If an input cannot be established, name the blocker.
- [x] Evaluate whether the existing exploratory evidence justifies a future risk-overlay brief, what a fair same-dates taxable SPY and cash/bill comparison would require, and what data could support an actually fresh test. State the previously observed return and drawdown trade-off with exact dates and the explicit no-tax/zero-cash-yield caveats. Do not manufacture a proposed performance result.
- [x] Record a B5 recommendation: retain the current disposition, recommend a change with reasons, or identify the smallest remaining blocker. Include concrete next action, evidence and any owner choice. Do not queue the candidate.

**Done when:** A reader can tell what the old check measured, whether the necessary data and timing are supportable, which dates are spent, and what must happen before a defensible B5 test could be proposed.

## Task 3: Resolve C8 triage questions

**Parallel lane:** Start with Task 2 after Task 1. Write only the C8 evidence file; include the inventory and checklist described in Task 1. Verify source claims relevant to timing and leveraged-fund accounting, distinguishing verified findings from inference.

- [x] Map the existing tax-lot and leveraged-fund code and tests to C8’s proposed requirements: acquisition date and basis, lot selection and holding period, loss treatment, distributions, tax-payment timing, terminal liquidation, daily leverage reset and real versus synthetic data. Identify what is implemented, tested, assumed, absent or outside scope, with file and line references.
- [x] Construct one small, hand-calculated one-year example with purchases, a partial sale and a distribution, specifying lot selection, dates, assumed rates and expected cash, basis, realized gain and tax. Compare it with the existing engine only if it can be done with isolated synthetic inputs and no changes to production state. Record the inputs and arithmetic so another person can reproduce it. If execution would require modifying code or a new test harness, document that as a follow-up instead. Isolated TaxLotBook call matched; no production-state inputs or code changes.
- [x] Check the existing A23/A24 reports and raw files for real and synthetic instrument windows, benchmark definitions, cost/tax assumptions, funding sensitivities, distribution limitations and signal/fill timing. Preserve A24’s failure against the static comparison and the A23 financing sensitivity; label leverage above production’s 1.0x and do not treat prior results as newly validated.
- [x] Compare C8’s proposed benchmark ladder and synthetic-data assumptions with what is already implemented. Identify the minimum missing evidence or engineering work for a future A23, A24 or B13 brief, including wash-sale treatment as an explicitly uncertain sensitivity rather than a legal conclusion.
- [x] Record a C8 recommendation as a reusable method: what can already be specified in a brief, what must be checked before a rule uses the lot code, and the smallest named next action. Keep method disposition distinct from strategy test readiness.

**Done when:** The requirements-to-evidence map is complete, the hand calculation is reproducible or its execution blocker is explicit, and the proposed method’s remaining work is named without claiming a full tax-engine validation.

## Task 4: Reconcile and hand off

**Dependency:** Both parallel lanes have delivered their evidence files; the lead verifies them before making shared edits.

- [x] Write a short conclusion for each item: purpose, current evidence, known limitations, recommendation and exact next action. Identify any owner decision separately from work an investigator can do. If a source conflicts with a historical report, cite both and preserve the old report.
- [x] Update the B5 and C8 detail pages with dated follow-up annotations and regenerate the backlog table if the recommendation fields change. Verify that existing status/checkbox rules and prior results are preserved. Reconcile the investigation document, candidate pages, roadmap, next steps and changelog in the same commit when a tracked status changes.
- [x] Verify each figure in the investigation document against its source and check all new relative links. Run `.venv/bin/python scripts/candidate_contents.py --check` and the appropriate targeted checks through `scripts/run_tests.sh`; use `scripts/verify_pins.py` if evidence pins are added. Obtain the project’s two independent vendor reviews before any merge. No pins were added; review is explicitly a pre-merge gate and this task does not merge.
- [x] Read the roadmap and next steps once more, correct any stale facts, and commit the investigation and synchronized tracking updates. Present the two recommendations and outstanding decisions to the owner; nothing is automatically queued.

**Done when:** B5 and C8 each have an evidence-backed triage recommendation and next action, all unresolved facts are visible, and the documents and required checks agree.

### Review follow-up 2026-12-02

Historical B5 wording was restored, with corrections in the dated follow-up. The evidence notes now describe the two books’ loss and payment differences, library coverage and remaining source and data gaps. No result was rerun or rescored; the milestone remains Done.
