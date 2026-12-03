# B5 and C8: full triage and testing design

## Purpose and decisions

Complete triage of the two high-priority audit entries, B5 and C8, and produce defensible tests for strategies that survive triage. Support the owner's scheduled 2027-09-30 allocation review with a same-date comparison of 70/30 SPY/SSO, 85/15 SPY/SSO and SPY. Show the trade-off between modeled after-tax growth and drawdown, the largest peak-to-trough loss. Whether the owner's real allocation is funded remains unverified. No result changes that allocation automatically.

B5 is a volatility-based SPY and cash/bill overlay. C8 is an accounting and simulation method, not a trading signal. Apply C8 to the allocation comparison first; consider A24's changing exposure second, using a static portfolio selected in advance to represent comparable exposure. B13 is not automatically promoted: its rule needs separate definition and triage.

## Approaches and chosen sequence

Two approaches were considered: (1) prepare B5 in parallel with a shared accounting foundation and the allocation comparison, then evaluate A24; (2) complete the allocation comparison before starting B5. The owner chose the first. The shared accounting work gates comparisons that depend on it; B5's independent source, data and rule preparation need not wait for it. Serialize heavy jobs through the shared runner lock and integrate shared documents through one lead.

## Scope and safeguards

- Preserve historical reports, unfavorable results, A24's historical NO-GO, and the unresolved exposure-matched comparison. Do not treat historical leverage above production's 1.0x as deployed performance.
- Keep the production paper trader and cron stopped; use dry-run only, send no paper or live broker orders and do not alter production state. No deployment or change to the owner's allocation follows from this work.
- Apply the project's research, data, accounting, documentation, study and test rules in AGENTS.md. Consult the research library for relevant trading and statistical fundamentals, retaining locators. All new cited results have pinned start and end dates, identical-date comparators, explicit costs and tax treatment, saved provenance-bearing raw JSON, failed checks and halts.
- The 2026-12-02 investigation lives on an unmerged branch. Planning and local research may use its pinned `da673921` commit after reconciling current main and concurrent work. Complete applicable reviews and full pre-merge checks before any merge. This design does not authorize a push or merge.

## Workstream 1: accounting and allocation comparison

1. Identify which accounting engine each proposed comparison will use. Trace the historical A23 engine separately from the newer TaxLotBook. Use reproducible hand-worked examples to check year-end transaction ordering, tax payments funded by sales, lot selection and holding periods, distributions, loss and wash assumptions, cash sufficiency and terminal liquidation. Investigate discrepancies before relying on an engine; report what remains unverified. Record a versioned acceptance decision for the specific accounting path before using it in a comparison; use a repository-compliant shared home if code must be shared across studies. The previous single-lot example does not validate either complete engine.
2. Specify and freeze both fixed allocations, rebalance rules, fees, spreads, financing, distributions, tax rates, tax-payment timing, starting capital, terminal treatment and the SPY comparator. State the 1.15x and 1.30x approximate market exposures and distinguish them from production's 1.0x. Check availability and point-in-time timing of each input. The existing 70/30 advisory band is 22–38% SSO; specify the 85/15 band before testing. Treat 85/15 as a research arm, and separately resolve the mismatch between the advisory helper and the annual-review note without changing policy. A fresh-money comparison does not measure taxes from selling an existing position; include separately labeled existing-position scenarios with explicit starting lots; use illustrative lots unless the owner separately supplies or authorizes use of actual data. Do not assume the account is funded. Any rule or model change gets a new dated brief.
3. Replay examined historical windows only for diagnosis and illustration, with exact inputs, dates and limitations. Preserve the old A23 results; quantify the impact of accounting corrections only with a reproducible new run, labeled as a reconstruction. Historical exposure to those windows prevents calling them untouched tests.
4. Prepare a forward comparison only after its rules, comparators, scoring dates and decision criteria are fixed and registered, with coverage checked first. Obtain any owner approval required by the applicable registration process, independently of design approval. Commit the brief with both dates and registration time including time zone. The first scoring session must begin after the recorded registration time. Fix the end date in advance; identify the 2027-09-30 review as a decision checkpoint, not an automatic extension or guarantee of sufficient observations. At the review checkpoint present completed evidence, including if scoring ends later. Report inconclusive findings if the window or market conditions do not answer the question.

## Workstream 2: B5 in parallel

1. Attempt to recover the original input rows and adjustment provenance and determine the actual scored dates. If unavailable, state that explicitly; a newly pinned data set is a reconstruction, not the lost original. Document the already-used windows.
2. Triage data availability, tradability, credible source claims and risk purpose. If feasible, specify holdings, variance definition, lookback, calibration, cap, rebalance schedule, cash/bill instrument, point-in-time yield availability, signal and executable fill times, and treatment of distributions, taxes, spreads and turnover.
3. Compare B5 on identical dates with SPY and a fixed SPY/bill mix chosen using information available before scoring. Charge opening and subsequent trades consistently. Keep the historical, untaxed zero-cash-yield output as exploratory history, not an after-tax or matched-date result.
4. Freeze a research brief before scoring and separately identify historical development, genuinely untouched history if demonstrably available, and post-registration forward data. Do not call an unknown window fresh. If a valid input or executable rule is unavailable, retain a blocker and specify the smallest next action rather than forcing a test.

## Data and execution gate

Before registration, identify and verify a compliant read-only data path: the forward collector stores raw bars, and the standard research bar loader does not itself provide a forward-collector source. Pin dated distributions, splits and tax character, and reconcile raw versus adjusted prices to prevent double-counting. Define missing-data stop conditions. Specify decision time, execution time and how quantities are determined without using an unknown fill price. Real SSO prices already incorporate fund costs; label any extra financing drag as a sensitivity.

For B5 and A24, freeze exposure definition, calibration window, static benchmark weights and acceptable mismatch before scoring; report realized mismatch. Keep warm-up separate from common scoring dates. A24’s previously suggested 2007–2012 window is diagnostic, and other history is fresh only with documented evidence.

## A24 follow-up

After the allocation baseline and accounting foundation are available, decide whether A24 has sufficient independent rationale to proceed. If it does, freeze the timing rule and an investable static comparator selected before scoring to represent similar exposure, and compare both with SPY on identical dates after costs and taxes. An exposure match calculated from the later scoring period is explanatory only. Preserve the historical NO-GO; a new study has its own dated evidence and cannot rewrite it.

## Decisions to settle before briefs are registered

The owner chose both a fresh-money comparison and separately labeled existing-position lot scenarios. Short forward holding periods and terminal liquidation can limit what a fresh-money comparison says about long-term tax drag. The owner will choose what reduction in drawdown is meaningful and what return sacrifice is acceptable, separately for B5 and the allocation comparison, or explicitly choose to review the trade-off without a numerical pass bar. The owner will also choose the forward scoring end date and assumptions that materially change the decision after investigators present feasible choices. Registration requires a concrete rule and fixed dates; it is not implied by approving this design.

## Deliverables and completion

Produce dated evidence records for accounting, B5 triage and the allocation comparison; frozen briefs for any surviving rules; provenance-pinned raw outputs and plain-language reports for tests actually run; and an explicit blocked or inconclusive outcome where a defensible test cannot yet be run. Report return, drawdown and other chosen measures alongside SPY, costs, taxes, leverage, dates and failed checks. Update candidate records, the generated backlog when applicable, roadmap, phase plans, next steps and changelog together as facts change. Independent reviews from two vendors are required before merge. The owner receives the decision-ready trade-offs and unanswered questions; no candidate is automatically queued or deployed.
