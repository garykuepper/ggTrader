# Candidate backlog audit

**Status:** under way. The inventory, record contract and Task 2 (generated priority table) are done; Task 1 remains open for the full roster refresh. Task 3
(audit every candidate) has 67 of 67 draft records. Evidence review and Task 4 (validation and
handoff) are under way; the full roster regeneration remains outstanding.
**Opened:** 2026-12-02. **Scope:** every candidate in
[research/WEB_RESEARCH_CANDIDATES.md](../../WEB_RESEARCH_CANDIDATES.md). **Plan:**
[Candidate backlog audit plan](../../../docs/superpowers/plans/2026-12-02-candidate-backlog-audit.md).
**Design:** [Candidate backlog audit design](../../../docs/superpowers/specs/2026-12-02-candidate-audit-design.md).

The audit gives each candidate a dated, evidence-backed priority, a recommended disposition and a
concrete next action. It changes no card status, queues nothing, registers nothing, runs no
backtest and touches no paper state. The production freeze stays as it is.

## Why this folder

A document under `research/` goes to the first matching row of the placement table in
[research/README.md](../../README.md). This work mainly checks the reliability of existing evidence
across studies and re-reads the backlog against it, which is row 3, so it lives in `audits/`.

It takes no `study.toml` and no `code/run.py`, because nothing here computes a return. The one
script it changes, `scripts/candidate_contents.py`, is shared tooling with its tests in
`tests/test_candidate_contents.py`, not study code. That follows the folder `research/README.md`
already keeps for document-only investigations, such as
[comprehensive-review](../comprehensive-review/) and
[event-timing](../event-timing/).

## Starting state, 2026-12-02

The backlog held **67 numbered candidates**, each with one card and one detail page. The
generator's own summary line reads: `67 candidates: 16 resolved, 47 untriaged, 2 infeasible,
1 built, 1 parked.` Read by card label, that is 15 `resolved`, 1 `resolved, infeasible`,
47 `untriaged`, 2 `infeasible, checked`, 1 `built, blocked on live data` and 1 `parked`.

The full list, with each card's status, its detail page and a column for the audit record, is in
[the inventory](2026-12-02-inventory.md). At the start no candidate had an audit record; the generated table now reflects the records
completed in Task 3.

## What was read to set this up

- [Next steps](../../../docs/next_steps.md) and the [roadmap](../../../docs/roadmap.md): no phase
  is running, the paper trader and its schedule stay stopped, and the audit changes no milestone.
- The verdict roster, [research snapshot](../../RESEARCH_SNAPSHOT.md), for what has already been
  tried and how it is described.
- The [candidate backlog](../../WEB_RESEARCH_CANDIDATES.md) itself, its cards and its linked detail
  pages, which are the evidence the audit cites.
- The [window-use ledger](../../programme/window-use-ledger.md), which records which dates earlier
  studies already read. Most of the free history is spent, so a fresh test for a new rule mostly
  means prices collected after the rule is registered.
- The data limitations in [check-the-data](../../../docs/phases/check-the-data.md): combined
  prices with dead stocks are loaded, recent prices, delisting payouts and corporate actions remain
  open gaps.
- `scripts/candidate_contents.py` and `tests/test_candidate_contents.py`, which Task 2 extends.

## The audit record contract

One dated section per reviewed detail page, in the form defined by
[TEMPLATE-candidate-audit-section.md](TEMPLATE-candidate-audit-section.md). The heading carries the
date, the four machine-readable fields are read by the generator, and the six design questions sit
below them as prose. Existing detail content stays intact and no historical verdict is rewritten.

## Limitations recorded here rather than fixed

- **The roster was not regenerated.** The `research-snapshot` skill is available in the repository,
  and by its own rule a full regeneration is due (the last full run was 2026-11-20). It was not run
  here: a full regeneration rewrites three living documents and needs its own verification and
  review, and the plan for that work is separate from this audit. The roster is read as it stands,
  last fully regenerated 2026-11-20; a focused 2026-12-02 context update is in progress, so it may lag later
  reports. Task 3 cites the underlying reports, not the roster, wherever it can.
- **The parked hypothesis lists are outside the count.** Five parked sections hold 26 unnumbered hypotheses with no card, no identifier and no detail page. They are deliberately
  kept out of the backlog's contents list and are marked not research priorities. They are not part
  of the 67 and get no audit record; the audit notes the omission rather than inventing IDs for
  them.
- **No backtests and no paid data.** Every check the audit makes is read-only and bounded. Larger
  data builds or backtests are proposed separately.

## Files

The [draft audit report](2026-12-02-candidate-audit.md) summarizes the recommendations and remains under review.

| File | What it holds |
|---|---|
| [2026-12-02-inventory.md](2026-12-02-inventory.md) | The 67 candidates as found, with status, detail page and audit-record column |
| [TEMPLATE-candidate-audit-section.md](TEMPLATE-candidate-audit-section.md) | The dated audit section that Task 3 writes into each detail page |

Task 4 adds the final report to this folder.
