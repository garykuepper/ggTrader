# 6. Form 144 vs. Form 4 "reporting inversion" (insider non-execution) — low priority

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#6-form-144-vs-form-4-reporting-inversion-insider-non-execution--low-priority).

## Details

- Mechanism: Match Form 144 sale notices to Form 4 executions. A Form 144 notice that expires unexecuted after its 90-day window removes a potential source of selling and is the signal to buy.
- Sources: Neupane (arXiv 2602.17890, February 2026). The preprint was verified as real and posted. It has a single author, no peer review and no independent replication.
- Result as recorded: Downgraded on direct verification of
the paper's own results table: the reported post-non-execution price
reaction is statistically significant but at mean magnitude 0.00%,
real in a statistical sense, economically worthless, almost certainly
smaller than realistic trading costs. The mechanism/rationale is sound but
currently unsupported by a tradeable effect size.
- Data requirements: Free EDGAR Form 144 and Form 4 records.
- Next: Revisit only if a replication with a larger or different sample finds an economically meaningful effect. The current evidence does not warrant research time.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: needs investigation
- Next action: Check for an independent replication reporting a tradeable effect before building an event dataset.

**Priority rationale.** The rounded reported effect offers weak economic motivation and independent replication is absent.

**1. What it is and what it is for.** Buy when a planned insider sale appears unexecuted after a notice's 90-day period; links to #1 Form 4 infrastructure. [Detail](form-144-vs-form-4-reporting-inversion-insider-non-execution.md#details) records the source's rounded mean reaction 0.00%, statistically significant but with economic magnitude uncertain below displayed precision; no local return study. Costs and taxes could overwhelm it, but their exact effect is unmeasured.

**2. Original claim and local evidence.** The single-author preprint reports a statistically significant but rounded mean post-non-execution price reaction of 0.00%; the economic magnitude is below the displayed precision. No local return test or independent replication was identified in the reviewed sources. Costs and taxes could erase a small effect, but their impact is unmeasured. [Detail](form-144-vs-form-4-reporting-inversion-insider-non-execution.md#details); [paper §5.1](https://arxiv.org/html/2602.17890).

**3. What has changed.** No independent replication located in record; retain low priority without declaring no possible effect. **4. Test and use feasibility.** SEC filings are public, but notice/execution matching, cancellations, partial sales, timing, identity, dead stocks, execution costs and taxes need verification. **5. Windows and prior attempts.** [Neupane paper §§4 and 5.1](https://arxiv.org/html/2602.17890) describes LSEG/WRDS records from January 2003 to November 2025 in §4 and reports in §5.1 +1 to +5 day cumulative abnormal return as 0.00% rounded; its prose references Table 4 while the visible table labeling needs reconciliation. Equivalence to raw EDGAR is unverified. No local return test is recorded. New scoring starts after registration. **6. Open questions.** Verify event definition, availability and precision of paper estimate, and look for independent replication before a test proposal.

**Evidence.**

- [Detail](form-144-vs-form-4-reporting-inversion-insider-non-execution.md#details)
- [Neupane paper §5.1](https://arxiv.org/html/2602.17890)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
