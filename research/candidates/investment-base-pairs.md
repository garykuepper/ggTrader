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
