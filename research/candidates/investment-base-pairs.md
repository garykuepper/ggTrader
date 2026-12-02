# C1. Investment Base Pairs

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c1-investment-base-pairs).

## Details

- Prior draft: Item 5, Tier 1, "High" confidence. The proposal changed little.
  - An ETF adaptation would be a new application. It is not a replication of the original study.
- Mechanism: Break signals that compare assets into portfolios of asset pairs. Keep only pairs with strong explanatory power for their own assets and for other assets.
- Sources: Christian Goulding & Campbell Harvey, "Investment Base Pairs," SSRN 5193565 (2025), verified.
- Why it matters here: The paper challenges portfolio-construction methods that group assets by rank or weight them linearly. The claim concerns methodology and does not rely on a fragile anomaly.
- Data requirements: The academic search covered 1,710 pairs and relied heavily on futures and forwards.
  - An ETF adaptation differs substantially from the original study. It needs its own selection within training samples, an untouched test sample and controls for the number of tests.
- How it differs from what's already been tried: The proposal tests how to construct a portfolio across assets. It does not add another momentum signal or another stock ranking.
- Evidence status: The source is peer-reviewed and rated highly.
- Rule correspondence: Direct for the futures study. The ETF adaptation is a separate application and has no test of its own.
- Implementation class: Professional for the full model. Retail for an approximate ETF version.
- Validation stage: Literature only.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: needs investigation
- Next action: Inspect the source sample, portfolio and selection rules and identify a feasible ETF adaptation before designing a test.

**Priority rationale.** Low priority reflects the instrument mismatch and high selection burden.

**1. What it is and what it is for.** Method: portfolio construction from cross-asset signals; applies to an existing sleeve, not independent alpha. Related C3 allocation and C2 search are distinct methods.

**2. Original claim and local evidence.** Fact: the card attributes the paper to Goulding and Harvey (2025), and reports 1,710 tested pairs, mostly futures and forwards; no ggTrader result is stated. ETF adaptation is not a replication. Citation: [investment-base-pairs.md](investment-base-pairs.md), Details. The claimed peer-review status has not been independently established here.

**3. What has changed.** Inference: high selection burden and instrument mismatch leave the proposal exploratory; no new evidence overturns any verdict.

**4. Test and use feasibility.** Feasibility unknown: eligible ETFs, full histories, closure/survivorship handling, transaction cost, taxes and paper instrument availability. Specify point-in-time choices and delisted funds, lag execution and compare against same-date SPY and simple allocation; check data documentation and instruments.

**5. Windows and prior attempts.** Source sample dates and windows already examined locally are unknown; obtain paper and inspect applicable study records before declaring any period held out. No local result was established. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: exact pair scoring, selection, constraints, search count and feasible sample. Read paper and define a bounded training-only selection and untouched final test first. Priority is low because ambitious futures research has no established ETF replication.

**Evidence.** The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
