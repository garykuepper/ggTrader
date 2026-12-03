# Candidate Backlog Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Review every candidate and present evidence-backed priorities and next actions in one generated backlog table.

**Architecture:** Candidate detail pages hold dated audit records and are the source for audit fields; existing backlog cards remain the source for current status. Extend the existing generator to combine them, then audit every candidate and reconcile the resulting inventory. This is a new plan, separate from the completed Phase 1 plan.

**Tech Stack:** Python, Markdown, existing candidate generator and project test wrapper.

**Spec:** [Candidate audit design](../specs/2026-12-02-candidate-audit-design.md).

## Global Constraints

- Follow `AGENTS.md`; keep paper trading and its cron stopped, paper state untouched and send no broker orders.
- Audit only: no backtests, test registration, live orders or production changes. Use bounded read-only data checks; propose larger work separately.
- Preserve original statuses and verdicts, including weak, inconclusive and failed results; a recommendation does not queue or reopen a candidate.
- Use free data; apply point-in-time, dead-stock, cost, tax, benchmark and date requirements as relevant. Clearly label unknowns.
- Coordinate roadmap and next-steps edits with concurrent work; do not amend the finished Phase 1 plan.
- Run tests only through `scripts/run_tests.sh`; observe its shared heavy-job lock and memory limits. Two independent reviews from different vendors are required before merge.

## Review Focus

- A new candidate without an audit record appears exactly once as Not yet reviewed.
- Duplicate IDs, missing detail links and malformed or duplicate audit records fail with a useful error.
- Markdown pipes and line breaks in fields cannot corrupt the table.
- Existing status changes update the generated row without changing the audit record.
- A blocked high-priority candidate and a low-priority testable candidate sort by priority, not readiness.

## Files and responsibilities

- `research/WEB_RESEARCH_CANDIDATES.md`: existing cards and generated table.
- `research/candidates/*.md`: one dated audit record per candidate, with evidence links and the machine-readable fields below.
- `scripts/candidate_contents.py`: validation and deterministic generation.
- `tests/test_candidate_contents.py`: generator and integration checks; retain applicable existing coverage.
- `research/audits/candidate-backlog/`: inventory and final audit report; use the study scaffold and placement rules if the repository requires a study for this audit.
- `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md` and this plan: record actual progress according to project rules, without editing the finished Phase 1 plan.

## Task 1: Inventory and audit record contract

- [x] Read next steps, roadmap, verdict roster, candidate backlog, window-use ledger and linked data limitations; inspect the generator and its tests.
- [x] Regenerate the roster using the available `research-snapshot` skill, including its required checks and review. The 2026-11-20 full regeneration is outside the skill's seven-day incremental heuristic; verify the mode against current source changes.
- [x] Enumerate candidate IDs and full-entry links from the actual backlog. Save an inventory with current status and detail path under `research/audits/candidate-backlog/`; report the observed count. Resolve or explicitly report duplicate IDs and broken links before auditing.
- [x] Define one dated `## Candidate audit` section in each reviewed detail page. Its machine-readable lines are `- Type: strategy|overlay|method`, `- Priority: high|medium|low`, `- Disposition: candidate for a test|needs investigation|blocked|retain existing conclusion|method to apply elsewhere`, and `- Next action: <single-line text>`. Below those lines, record the six design questions, evidence links, priority rationale and unknowns. A blocked disposition names the obstacle in the next action and evidence. Existing detail content stays intact.
- [x] Record the actual inventory count and starting state in the audit's own plan and relevant tracking docs, coordinating with concurrent edits. Commit only this task's files.

**Task 1 result, 2026-12-02.** The backlog held 67 numbered candidates: 15 `resolved`, 1
`resolved, infeasible`, 47 `untriaged`, 2 `infeasible, checked`, 1 `built, blocked on live data`
and 1 `parked`. No ID repeats, all 67 `Full entry` links resolve to the file the heading names,
all 67 detail pages are linked exactly once, no orphan detail page exists and no candidate had an
audit record. The list is [the inventory](../../../research/audits/candidate-backlog/2026-12-02-inventory.md)
and the record format is
[the template](../../../research/audits/candidate-backlog/TEMPLATE-candidate-audit-section.md).
The 26 unnumbered hypotheses across five parked sections are outside the count and get no record, as the
[audit README](../../../research/audits/candidate-backlog/README.md) sets out. The folder takes no
`study.toml` or `code/run.py` because nothing here computes a return; the only script it changes is
shared tooling with its tests under `tests/`. The full research roster and both research prompts were regenerated on 2026-12-02 after the source, registry and commit surveys. Sol and Neon reviewed the refresh; actual deployed settings remain unverified.
Nothing is queued, no card status changed and no backtest ran.

## Task 2: Generate the priority table

**Files:** Modify `scripts/candidate_contents.py`, `tests/test_candidate_contents.py`, and the generated section of `research/WEB_RESEARCH_CANDIDATES.md`.

**Interface:** Extend the existing `parse` and generation flow. Add `read_audit_record(path: Path) -> dict[str, str] | None`, returning `None` when the section is absent and raising `ValueError` naming the page for malformed or repeated sections/fields. Fields use Task 1's exact names and values; detail prose is not parsed as fields.

- [x] Add tests asserting all five Review Focus cases, valid links and status counts, reproducible `--write`, and `--check` failure for stale output. Adapt existing list-specific assertions to the table without weakening card or link validation. Use temporary candidate files for malformed and unaudited cases.
- [x] Run `scripts/run_tests.sh tests/test_candidate_contents.py`; confirm the new behavior tests fail for the missing table or parser.
- [x] Implement parsing and one Markdown table with columns Candidate, Current status, Type, Priority, Audit disposition and Next action. Sort by high, medium, low, then unaudited; within each group sort by candidate ID deterministically. Use `—` for unavailable audit fields and `Not yet reviewed` for priority. Escape table delimiters and reject multiline field values. Preserve content outside the generated section and existing status/checkbox validation.
- [x] Run `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_candidate_rewrite_check.py` and `.venv/bin/python scripts/candidate_contents.py --check`; require all to pass. Run `--write` twice on a temporary copy and verify identical output.
- [x] Commit generator, tests and generated table together, with required tracking updates.

## Task 3: Audit every candidate

**Files:** Each inventoried `research/candidates/*.md`, generated backlog table, inventory and audit report.

- [x] Audit every candidate in seven batches against the six design questions. Record sources, prior variants, used dates and unknowns in each detail page; preserve original statuses and verdicts.
- [x] Check bounded data questions through documentation and read-only checks; record remaining coverage and timing gaps.
- [x] Assign priority independently from disposition, including methods and risk overlays. Record historical failures, halts, dates and cost/tax limitations where known.
- [x] Regenerate the table and reconcile the inventory after each batch. Sol sampled the evidence and checked report figures; Neon independently reviewed the whole candidate audit. Fixes were checked and self-review was not counted as independent.
- [x] Reconcile all 67 candidates: each has one dated record with evidence or explicit unknowns, a priority rationale, disposition and next action. No entry remains Not yet reviewed.

## Task 4: Validate and hand off

- [x] Create the final audit report with counts by priority and disposition, proposed changes to prior conclusions, candidates for consideration, worthwhile blockers and unresolved questions. Link supporting detail records and distinguish all recommendations from owner decisions.
- [x] Verify every figure in the report against its source, including dates and limitations; review a representative sample of candidate records against linked evidence. Reconcile inventory, detail records and generated table, each candidate exactly once.
- [x] Run `.venv/bin/python scripts/candidate_contents.py --check`, `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_candidate_rewrite_check.py`, and `.venv/bin/python scripts/verify_pins.py` when evidence pins are created. Address failures before reporting completion.
- [x] Obtain two independent reviews from different vendors before any merge; disclose self-review separately. Update this plan, roadmap, next steps, changelog and other affected pages together to reflect the actual outcome, preserving the finished Phase 1 plan. Read roadmap and next steps once before ending the session.
- [x] Commit the completed report and tracking updates. Ask the owner which recommendations to act on; leave production frozen.

**Completed 2026-12-02.** The audit recommends 2 high, 23 medium and 42 low priorities. Its dispositions are 25 needs investigation, 23 blocked, 13 retain the existing conclusion and 6 methods to apply elsewhere; no candidate is marked ready for a test. Sol and Neon independently reviewed the work, with the lead also self-reviewing. Final targeted checks passed 133 tests; Ruff, formatting, the dependency lock, generator check and 28 evidence pins passed. The full suite remains required before a merge. No backtest or broker order was made.
