# Candidate backlog audit design

Date: 2026-12-02. Status: Draft for owner review.

## Purpose and scope

Review every candidate in the backlog, including previously resolved and untriaged entries, to identify what deserves another look given current data and testing methods. Inventory the actual entries at the start; 67 is the earlier count, not an assumption to silently enforce. Record an evidence-based recommendation for each. This audit does not authorize a backtest, registration, production change or orders.

## Approach

The owner chose one priority-grouped table in the existing backlog, supported by detail on each candidate page. Alternatives were separate tables by research batch, which make cross-batch priorities harder to see, and a separate audit report, which would create another list to reconcile. Preserve the existing candidate cards and original verdicts; the audit adds a dated recommendation rather than rewriting history.

## Audit procedure

### 1. Inventory

List every candidate ID and its linked detail page from the backlog. Record the count and resolve duplicate IDs or missing links before assigning audit results. Reconcile this inventory again at completion; account for candidates added during the audit.

### 2. Examine each candidate

1. Identify the idea as a trading strategy, risk overlay or method; state its intended purpose and links to related ideas. Methods are not automatically rejected for lacking a trading rule.
2. Inspect the original claim and local evidence, including linked studies and the verdict register where relevant. Record related variants, prior tests and their dates, limitations and known flaws. A status label is not evidence that an idea was or was not tested.
3. Determine whether new data, knowledge or a material flaw changes the recommended next action. A flaw or newly available data does not automatically invalidate an old verdict or justify a retest. Preserve unfavorable and inconclusive results, failed checks and halts faithfully.
4. Assess test and eventual use feasibility: data coverage, point-in-time availability, identifiers and applicable missing stocks, realistic execution, costs, taxes and relevant instrument constraints. Check known data limitations rather than assuming a loaded dataset is usable. Apply dead-stock requirements where applicable, especially stock selection. Risk overlays remain eligible even if their purpose is drawdown reduction rather than increased return; identify the after-tax return trade-off against SPY over identical dates.
5. Identify previously used windows and related attempts, including the source paper's sample where known. Distinguish exploratory screens on used dates from fresh held-out or prospectively registered tests. Only trading sessions beginning after registration count toward forward scoring. A lack of untouched history does not by itself forbid an exploratory screen.
6. Record unanswered questions, rule details needed before a test, and a concrete next action. Verify bounded uncertainties using documentation and read-only data checks; propose larger data builds and backtests as separate follow-up work.

This step is complete for a candidate when its dated detail record answers each question with linked evidence or an explicit unknown, and states a priority, rationale, disposition and next action. Name the missing fact and how to resolve it for each unknown.

Cite evidence and distinguish verified facts, inference and unknowns. Historical comparisons must include both evaluation dates, costs, taxes and relevant failed gates or halts where available; do not invent missing figures. Do not impose an unsupported fixed tax hurdle or require paid data. The owner’s production freeze and free-data research policy remain in force.

## Priority and disposition

Assign high, medium or low priority with a short evidence-based reason, considering relevance, evidence, potential portfolio value, feasibility, effort and what further work could teach us. Priority means worth pursuing, not readiness: a high-priority idea may be blocked. Unknown evidence remains visible rather than becoming an automatic failure.

Separately recommend a disposition: candidate for a test; needs investigation; blocked by a named constraint; retain the existing conclusion; or method to apply elsewhere. A candidate for a test is not queued or registered. Existing status stays visible and unchanged until an authorized decision; no historical report or verdict is deleted or rescored. Record a concrete action even for a retained conclusion. Parked areas and owner decisions remain subject to existing project instructions.

### 3. Publish the audit view

Replace the generated “Candidates at a glance” list in `research/WEB_RESEARCH_CANDIDATES.md` with one table containing every candidate, ordered in contiguous High, Medium, Low and, while work remains, Not yet reviewed groups. Each row has the linked candidate name and ID, current status, type, audit priority, recommended disposition and next action. Keep wording concise; a detail page holds the dated evidence, rationale, unknowns, overlap and source links. Methods link to applicable candidates where known. The priority is an audit recommendation, not a changed existing status.

Adapt `scripts/candidate_contents.py` and its checks so the table is generated from a single documented source of audit fields, with no duplicate candidate rows and no invented audit results for unaudited entries. Preserve existing candidate links, status/checkbox rules and counts; handle new candidates as Not yet reviewed. Specify and test a deterministic ordering within each group and safe Markdown cell rendering. Verify consistency between table and detail records and preserve existing content outside the generated section. This step is complete when regeneration is reproducible and every inventoried candidate appears exactly once with fields matching its detail record, or as Not yet reviewed.

The audit concludes with counts, changes recommended for prior conclusions, a grouped view of candidates ready for consideration and worthwhile blockers, and unresolved questions. No candidate becomes queued solely by audit recommendation.

## Milestone alignment

The current Phase 1 plan says triage ends when no card is untriaged. This design changes that completion rule: the audit is done when every inventoried card has an evidence-backed recommendation, a next action and any unresolved facts recorded, without requiring existing status changes. Update the milestone outline and status consistently with the roadmap and next steps when carrying out the approved work. Owner decisions to reopen or queue remain separate.

### 4. Close the audit

- Reconcile the inventory against the finished table and detail records: each candidate appears exactly once and meets the candidate completion criterion above. An unresolved fact can remain, but its candidate still needs a recommendation and next action.
- Check a representative sample against its linked source and verify figures reaching the report; obtain the independent reviews required by project rules before merge.
- Update the Phase 1 triage milestone, roadmap, next steps and changelog as required when work starts or its status changes, coordinating with concurrent documentation edits. Run the project’s applicable generator checks and targeted tests through `scripts/run_tests.sh`.
- Respect the production freeze; do not alter paper state or send broker orders.
