# C2. QuantEvolve-style automated strategy discovery

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c2-quantevolve-style-automated-strategy-discovery).

## Details

- Prior draft: item 25, Tier 4, "High" confidence on citation.
- The backlog reclassified the entry as a research method. The authors did not present the work as a trading strategy.
- Mechanism: The evolutionary search applies constraints and uses multiple agents to propose and refine candidate rules across data for multiple assets. The aim is rules a reader can interpret. The rules must pass walk-forward and deflated-Sharpe checks.
- Terms: Evolutionary search refines candidate rules over successive rounds. Walk-forward validation tests on later periods. Sharpe is return relative to volatility. Deflated Sharpe adjusts the assessment for the number of trials.
- Sources: Yun, Lee & Jeon, *"QuantEvolve,"* arXiv:2510.18569 (2025), verified, Qraft Technologies, accepted at an ACM ICAIF-affiliated workshop.
- Why it matters here: The hypothesis-generation framework is research infrastructure for proposing trading rules. The framework does not itself specify trades.
- Cap the search budget, reserve a final test set and keep it unchanged, record every attempted rule, and report results adjusted for the number of tests if the project uses the framework.
- Data requirements: Broad data across assets and a strict process for checking the rules.
- How it differs from what's already been tried: The framework searches for rules and does not specify a single hand-built signal.
- Evidence status: Peer-reviewed-quality (workshop-accepted).
- Rule correspondence: No corresponding trading rule. The entry describes a research method.
- Implementation class: Research infrastructure.
- Validation stage: Literature only.

## Original status

Status: untriaged; lowest build priority given the effort to stand up
an evolutionary search pipeline; a method to keep in mind, not a queued
candidate.

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: needs investigation
- Next action: Review the source and estimate a capped, logged search protocol before any infrastructure is proposed.

**Priority rationale.** Low priority reflects effort and lack of a specific rule, not a negative performance verdict.

**1. What it is and what it is for.** Method: automated rule discovery, not a trading rule; could support C1 and other candidates but does not validate them.

**2. Original claim and local evidence.** Fact: local card cites Yun, Lee and Jeon, arXiv 2510.18569 (2025), an ACM ICAIF-affiliated workshop; no local result. [quantevolve-style-automated-strategy-discovery.md](quantevolve-style-automated-strategy-discovery.md), Details. No independent determination of paper results or peer-review strength made here.

**3. What has changed.** Inference: a large adaptive search increases data reuse and operational burden; no current evidence warrants building it ahead of a specific hypothesis.

**4. Test and use feasibility.** Feasibility: cost and compute budget, data availability, leakage controls, execution, taxes, identifier and dead-stock requirements depend on generated rules. Require immutable attempt logs, bounded search, point-in-time data and held-out comparisons.

**5. Windows and prior attempts.** Paper sample dates and local windows affected unknown; read source and applicable study records. Reused history is exploratory; do not call it untouched. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: source evaluation design, search budget, scoring, independence of final set and ability to reproduce findings. Resolve from paper and concrete design. Low priority reflects effort and lack of a specific rule, not a negative performance verdict.

**Evidence.** The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
